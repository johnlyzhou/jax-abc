import einops
import jax
import ml_collections
import optax
from flax import nnx
from jax import numpy as jnp

from networks.dino import ConditionalDinoVisionBackbone, DinoVisionBackbone
from networks.dit import AttentionPoolBlock, DiffusionTransformer
from networks.embeddings import TimestepEmbedder
from utils.math import masked_mse
from utils.nnx_utils import PathRegex

PRETRAINED_DINO = PathRegex(r"networks/img_backbone/dinov3_model/(?!cond_proj/|readout_tokens$).*")


class DiTPolicy(nnx.Module):
    """Minimal ABC-DiT in JAX."""

    def __init__(self, seed: int, config: ml_collections.ConfigDict):
        init_rng, train_rng, sample_rng = jax.random.split(jax.random.PRNGKey(seed), 3)
        rngs = nnx.Rngs(params=init_rng, training=train_rng, sampling=sample_rng)
        self.rngs = rngs
        self.config = config

        self.camera_keys = list(config.camera_keys)
        self.chunk_length = config.chunk_length
        self.action_dim = config.action_dim

        H = config.hidden_size
        state_embedder_def = nnx.Linear(config.state_dim, H, rngs=rngs)
        time_embedder_def = TimestepEmbedder(H, rngs=rngs)
        task_to_hidden_def = nnx.Linear(config.task_embed_dim, H, rngs=rngs)
        cond_proj_def = nnx.Sequential(
            nnx.Linear(3 * H, H, rngs=rngs),
            nnx.silu,
            nnx.Linear(H, H, rngs=rngs),
            nnx.LayerNorm(H, epsilon=1e-5, rngs=rngs),
        )

        # Image processing.
        self.use_readouts = config.vision_backbone == "conditional_dinov3"
        if config.vision_backbone == "clip":
            raise NotImplementedError
        else:
            backbone_cls = ConditionalDinoVisionBackbone if self.use_readouts else DinoVisionBackbone

        backbone_kwargs = {}
        if self.use_readouts:
            backbone_kwargs = dict(
                cond_embed_dim=config.task_embed_dim if config.get("dino_language_conditioning", True) else None,
                num_readout_tokens=config.dino_num_readout_tokens,
                num_cameras=len(self.camera_keys),
            )
        img_backbone_def = backbone_cls(
            embed_dim=config.vit_embed_dim,
            depth=config.vit_depth,
            num_heads=config.vit_num_heads,
            rngs=rngs,
            remat_policy=config.get("dino_remat_policy"),
            **backbone_kwargs,
        )
        img_backbone_def.set_bfloat16(config.dino_dtype == "bf16")

        vision_tokens_proj_def = nnx.Linear(config.vit_embed_dim, H, rngs=rngs)
        vision_camera_embed_def = nnx.Embed(num_embeddings=len(self.camera_keys), features=H, rngs=rngs)

        # DiT backbone.
        dit_def = DiffusionTransformer(
            self.action_dim,
            self.chunk_length,
            H,
            config.depth,
            config.num_heads,
            rngs=rngs,
            mlp_ratio=config.mlp_ratio,
            remat_policy=config.get("dit_remat_policy"),
            scan_unroll=config.get("dit_scan_unroll", True),
        )

        self.networks = nnx.Dict(
            state_embedder=state_embedder_def,
            time_embedder=time_embedder_def,
            task_to_hidden=task_to_hidden_def,
            cond_proj=cond_proj_def,
            img_backbone=img_backbone_def,
            vision_tokens_proj=vision_tokens_proj_def,
            vision_camera_embed=vision_camera_embed_def,
            dit=dit_def,
        )

        # Standard ABC DiT pools final normalized DINO CLS + patch tokens using learned per-camera queries.
        if not self.use_readouts:
            attn_pool_queries_def = nnx.Dict(
                {
                    camera: nnx.Param(
                        0.02
                        * jax.random.normal(rngs.params(), (1, config.vision_pool_num_queries, config.vit_embed_dim))
                    )
                    for camera in self.camera_keys
                }
            )
            attn_pool_def = nnx.Dict(
                {
                    camera: AttentionPoolBlock(
                        config.vit_embed_dim,
                        config.vision_pool_num_heads,
                        rngs=rngs,
                        mlp_ratio=config.vision_pool_mlp_ratio,
                    )
                    for camera in self.camera_keys
                }
            )

            self.networks["attn_pool_queries"] = attn_pool_queries_def
            self.networks["attn_pool"] = attn_pool_def

    def configure_filter(self):
        """Select policy parameters, optionally freezing pretrained DINO weights."""
        trainable = nnx.All(nnx.Param, PathRegex(r"networks/.*"))
        if not self.config.get("freeze_dino", False):
            return trainable
        return nnx.All(trainable, nnx.Not(PRETRAINED_DINO))

    def _readout_metrics(self, readout_grads: jax.Array) -> dict[str, jax.Array]:
        """Measure pre-update parameter RMS and gradient L2 norm for each camera's readouts.

        Args:
            readout_grads: Gradients before clipping, of shape (num_cameras, num_readout_tokens, vit_embed_dim).

        Returns:
            Scalar float32 metrics keyed by readout_param_rms/camera and readout_grad_norm/camera.
        """
        readouts = self.networks["img_backbone"].dinov3_model.readout_tokens.value.astype(jnp.float32)
        readout_grads = readout_grads.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(jnp.square(readouts), axis=(1, 2)))
        grad_norms = jnp.sqrt(jnp.sum(jnp.square(readout_grads), axis=(1, 2)))
        metrics = {}
        for index, camera in enumerate(self.camera_keys):
            metrics[f"readout_param_rms/{camera}"] = rms[index]
            metrics[f"readout_grad_norm/{camera}"] = grad_norms[index]
        return metrics

    def gradient_metrics(self, grads: nnx.State) -> dict[str, jax.Array]:
        """Combine readout parameter metrics and policy-loss gradient norms before clipping."""
        log_dino_grad_norms = self.config.get("log_dino_grad_norms", True)
        if not self.use_readouts and (not log_dino_grad_norms or self.config.freeze_dino):
            return {}
        backbone = grads["networks"]["img_backbone"]["dinov3_model"]
        metrics = self._readout_metrics(backbone["readout_tokens"].value) if self.use_readouts else {}
        if not log_dino_grad_norms:
            return metrics
        metrics["dino_grad_norm/total"] = optax.global_norm(jax.tree.map(lambda g: g.astype(jnp.float32), backbone))
        if not self.config.freeze_dino:
            # Reduce parameter dimensions only, then combine all leaves in each block.
            squared_norms = jnp.zeros((self.config.vit_depth,), dtype=jnp.float32)
            for grad in jax.tree.leaves(backbone["blocks"]):
                squared_norms += jnp.sum(jnp.square(grad.astype(jnp.float32)), axis=tuple(range(1, grad.ndim)))
            norms = jnp.sqrt(squared_norms)
            metrics.update({f"dino_grad_norm/block_{i:02d}": norms[i] for i in range(self.config.vit_depth)})
        return metrics

    def configure_optimizers(self):
        """Configure AdamW with warmup, global clipping, and separate pretrained/scratch learning rates."""
        config = self.config

        def learning_rate(step):
            # Linear warmup.
            return config.learning_rate * jnp.minimum((step + 1) / max(config.lr_warmup_steps, 1), 1.0)

        no_decay = PathRegex(config.weight_decay_mask)

        def param_path(path):
            """Match dictionary paths and ignore the VariableState value attribute."""
            return tuple(key.key for key in path if isinstance(key, jax.tree_util.DictKey))

        def decay_mask(params):
            return jax.tree.map_with_path(lambda path, _: not no_decay(param_path(path), None), params)

        def adamw(lr_scale):
            return optax.adamw(
                learning_rate=lambda step: lr_scale * learning_rate(step),
                b1=config.adam_beta1,
                b2=config.adam_beta2,
                eps=config.adam_epsilon,
                weight_decay=config.weight_decay,
                mask=decay_mask,
            )

        def param_labels(params):
            return jax.tree.map_with_path(
                lambda path, _: "pretrained" if PRETRAINED_DINO(param_path(path), None) else "scratch", params
            )

        # Clip over all parameters together, before splitting into optimizer groups.
        return optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.multi_transform(
                {"scratch": adamw(1.0), "pretrained": adamw(config.vision_lr_scale)},
                param_labels,
            ),
        )

    def pool_vision_tokens(self, vision_tokens):
        """Pool visual features from (Nc, B, Np, D) to (Nc, B, Q, D)."""
        pooled_tokens = []
        for idx, camera in enumerate(self.camera_keys):
            tokens = vision_tokens[idx]  # Ordering must be the same as self.camera_keys.
            queries = self.networks["attn_pool_queries"][camera].value
            queries = einops.repeat(queries, "1 q d -> b q d", b=tokens.shape[0])
            pooled_tokens.append(self.networks["attn_pool"][camera](tokens, queries))

        return jnp.stack(pooled_tokens, axis=0)

    def project_vision_tokens(self, vision_tokens):
        """Project per-camera features, add camera embeddings, and flatten to (B, Nc * Q, H)."""
        Nc = len(self.camera_keys)
        token_stack = einops.rearrange(vision_tokens, "nc b q d -> b nc q d")
        vision_tokens = self.networks["vision_tokens_proj"](token_stack)
        cam_embed = self.networks["vision_camera_embed"](jnp.arange(Nc))
        vision_tokens = vision_tokens + cam_embed[None, :, None, :]
        return einops.rearrange(vision_tokens, "b nc k d -> b (nc k) d")

    def build_vision_tokens(self, images: dict[str, jax.Array], task_vec_clip: jax.Array | None = None) -> jax.Array:
        """Encode images as a sequence of vision tokens.

        Args:
            images: dict mapping camera names to ImageNet-normalized images of shape (B, 224, 224, 3).
            task_vec_clip: Task embeddings of shape (B, task_embed_dim) used when 'dino_language_conditioning' is True.

        Returns:
            Vision tokens of shape (B, num_cameras * queries, hidden_size).
        """
        if not self.config.get("dino_language_conditioning", True):
            task_vec_clip = None
        elif self.use_readouts and task_vec_clip is None:
            raise ValueError("Conditional DINO requires 'task_vec_clip'.")

        B = images[self.camera_keys[0]].shape[0]
        num_cameras = len(self.camera_keys)
        if B * num_cameras <= 32:
            # Fuse small inference batches for better GPU utilization.
            all_images = jnp.concatenate([images[cam] for cam in self.camera_keys])
            if self.use_readouts:
                # Match concatenated images: all examples from camera 0, then camera 1, etc.
                all_tasks = (
                    jnp.concatenate([task_vec_clip] * num_cameras, axis=0) if task_vec_clip is not None else None
                )
                camera_ids = jnp.repeat(jnp.arange(num_cameras), B)
                all_tokens = self.networks["img_backbone"](all_images, all_tasks, camera_ids)
            else:
                all_tokens = self.networks["img_backbone"](all_images)
            all_tokens = einops.rearrange(all_tokens, "(nc b) p d -> nc b p d", nc=num_cameras)
        else:
            # Process image batches sequentially (per-camera).
            all_tokens = jnp.stack(
                [
                    self.networks["img_backbone"](images[cam], task_vec_clip, idx)
                    if self.use_readouts
                    else self.networks["img_backbone"](images[cam])
                    for idx, cam in enumerate(self.camera_keys)
                ]
            )

        if not self.use_readouts:
            all_tokens = self.pool_vision_tokens(all_tokens)
        return self.project_vision_tokens(all_tokens)

    def compute_cond(self, state, task_vec_clip, t_cond):
        """Embed state, task, and diffusion time separately, then concatenate and embed jointly."""
        state_vec = self.networks["state_embedder"](state)
        task_vec_h = self.networks["task_to_hidden"](task_vec_clip)
        time_vec = self.networks["time_embedder"](t_cond)
        cond_list = [state_vec, task_vec_h, time_vec]

        # If per-position diffusion time, broadcast other conditions along time axis.
        if time_vec.ndim == 3:
            T = time_vec.shape[1]
            cond_list = [einops.repeat(c, "b h -> b t h", t=T) if c.ndim == 2 else c for c in cond_list]

        conds = jnp.concatenate(cond_list, axis=-1)
        return self.networks["cond_proj"](conds)

    def predict_velocity(self, x_t, c, vision_tokens, prefix_mask=None):
        return self.networks["dit"](x_t, c, vision_tokens, prefix_mask=prefix_mask)

    def __call__(
        self,
        batch: dict,
        noise: jax.Array | None = None,
        t: jax.Array | None = None,
        *,
        validation: bool = False,
    ):
        """Compute flow loss and action MSE at validation.

        Args:
            batch: Training batch dictionary.
                state: proprioceptive state of shape (B, state_dim).
                images: dict mapping camera names to images of shape (B, H, W, C).
                actions: actions of shape (B, T, action_dim).
                task_vec_clip: language instruction embedding of shape (B, task_embed_dim).
                state_is_masked: optional boolean mask of shape (B,), turns off prefix conditioning for those examples.
            noise: Base noise of shape (B, T, action_dim), sampled from standard Gaussian if None.
            t: Diffusion timesteps of shape (B, 1, 1), sampled from a uniform distribution [0, 1] if None.
            validation: Disable prefixes and log generation MSE.
        """
        max_action_prefix = self.config.max_action_prefix
        p_prefix_cond = self.config.p_prefix_cond
        prefix_noise_scale = self.config.prefix_noise_scale

        state = batch["state"]
        actions = batch["actions"]
        B, T, action_dim = actions.shape

        if noise is None:
            noise = jax.random.normal(self.rngs.training(), actions.shape)

        if t is None:
            t = jax.random.uniform(self.rngs.training(), (B, 1, 1))

        # Sample action prefix mask and set diffusion time to 0 for prefix actions.
        if not validation and max_action_prefix > 0 and p_prefix_cond > 0.0:
            apply_prefix = jax.random.uniform(self.rngs.training(), (B,)) < p_prefix_cond
            if "state_is_masked" in batch:
                apply_prefix = apply_prefix & ~batch["state_is_masked"]

            prefix_len = jax.random.randint(self.rngs.training(), (B,), 0, max_action_prefix)
            prefix_len = jnp.where(apply_prefix, prefix_len, 0)
            prefix_mask = jnp.arange(T)[None, :] < prefix_len[:, None]
            prefix_mask = prefix_mask[..., None]  # (B, T, 1)
            t_per_position = jnp.where(prefix_mask, 0, t)
        else:
            prefix_mask = None
            t_per_position = t

        x_t = (1 - t_per_position) * actions + t_per_position * noise
        if prefix_noise_scale > 0.0 and prefix_mask is not None:
            x_t += prefix_noise_scale * jax.random.normal(self.rngs.training(), actions.shape) * prefix_mask

        # Assemble conditioning inputs.
        vision_tokens = self.build_vision_tokens(batch["images"], batch["task_vec_clip"])
        t_cond = t_per_position.squeeze(-1) if prefix_mask is not None else t[:, 0, 0]  # (B, T) or (B,)
        c = self.compute_cond(state, batch["task_vec_clip"], t_cond)

        pred_vel = self.predict_velocity(x_t, c, vision_tokens)
        vel = noise - actions

        if prefix_mask is not None:
            loss = masked_mse(pred_vel, vel, ~prefix_mask)
        else:
            loss = jnp.mean((pred_vel - vel) ** 2)

        info = {
            "loss": loss,
            "prefix_frac": jnp.mean(prefix_mask) if prefix_mask is not None else 0.0,
        }

        if validation:
            sampled_actions = self.sample_actions(batch, num_steps=self.config.num_diffusion_steps)
            info["mse"] = jnp.mean((sampled_actions - actions) ** 2)
        else:
            # Log gradient weight for gradient accumulation.
            info["grad_weight"] = jnp.sum(~prefix_mask) if prefix_mask is not None else actions.size // action_dim

        return loss, info

    def sample_actions(
        self,
        batch: dict,
        num_steps: int = 10,
        noise: jax.Array | None = None,
    ):
        B = batch["state"].shape[0]
        if noise is None:
            noise = jax.random.normal(self.rngs.sampling(), (B, self.chunk_length, self.action_dim))

        vision_tokens = self.build_vision_tokens(batch["images"], batch["task_vec_clip"])
        dt = -1.0 / num_steps

        def scan_fn(x_t: jax.Array, i: jax.Array):
            t = jnp.full((B,), i / num_steps)
            c = self.compute_cond(batch["state"], batch["task_vec_clip"], t)
            vels = self.predict_velocity(x_t, c, vision_tokens)
            x_t = x_t + vels * dt
            return x_t, None

        actions, _ = jax.lax.scan(scan_fn, init=noise, xs=jnp.arange(num_steps, 0, -1))
        return actions

    def sample_actions_rtc(
        self,
        batch: dict,
        action_prefix: jax.Array,
        prefix_length: int,
        num_steps: int = 10,
        noise: jax.Array | None = None,
    ):
        B = batch["state"].shape[0]
        if noise is None:
            noise = jax.random.normal(self.rngs.sampling(), (B, self.chunk_length, self.action_dim))

        prefix_pos = jnp.arange(self.chunk_length) < prefix_length
        prefix_t_mask = einops.repeat(prefix_pos, "t -> b t", b=B)
        prefix_mask = prefix_t_mask[..., None]

        noise_or_prefix = jnp.where(prefix_mask, action_prefix, noise)

        vision_tokens = self.build_vision_tokens(batch["images"], batch["task_vec_clip"])
        dt = -1.0 / num_steps

        def scan_fn(x_t: jax.Array, i: jax.Array):
            t = jnp.full((B,), i / num_steps)
            # Compute conds for both noisy actions and clean prefixes.
            t_pair = jnp.stack([jnp.zeros_like(t), t], axis=1)
            c_pair = self.compute_cond(batch["state"], batch["task_vec_clip"], t_pair)

            vels = self.predict_velocity(x_t, c_pair, vision_tokens, prefix_mask=prefix_t_mask)
            x_t = x_t + vels * dt
            x_t = jnp.where(prefix_mask, action_prefix, x_t)
            return x_t, None

        actions, _ = jax.lax.scan(scan_fn, init=noise_or_prefix, xs=jnp.arange(num_steps, 0, -1))
        return actions


def get_config():
    """Return ABC-DiT architecture, loss, and optimizer defaults."""
    config = ml_collections.ConfigDict(
        dict(
            # Architecture.
            hidden_size=1536,
            depth=32,
            num_heads=24,
            mlp_ratio=4.0,
            dit_remat_policy="dots_with_no_batch_dims_saveable",  # JAX checkpoint policy for scanned DiT blocks.
            dit_scan_unroll=True,  # Avoid per-layer copies from the stacked-parameter scan.
            state_dim=14,
            action_dim=14,
            chunk_length=30,
            camera_keys=("top", "left", "right"),
            task_embed_dim=512,
            # Visual encoder.
            vision_backbone="dinov3",  # Visual backbone ("clip", "dinov3", or "conditional_dinov3").
            freeze_dino=False,  # Freeze pretrained DINO components.
            dino_language_conditioning=True,  # Condition DINO readouts on the language embedding.
            dino_num_readout_tokens=12,  # Number of readout tokens for conditional DINO.
            dino_dtype="bf16",  # Backbone computation dtype ("bf16" or "fp32").
            dino_remat_policy="nothing_saveable",  # Checkpoint policy for scanned DINO blocks.
            vit_embed_dim=768,
            vit_depth=12,
            vit_num_heads=12,
            vision_pool_num_queries=12,
            vision_pool_num_heads=8,
            vision_pool_mlp_ratio=4,
            # Optimizer.
            learning_rate=1e-4,
            lr_warmup_steps=1000,
            weight_decay=0.01,
            weight_decay_mask=r".*/(bias|scale|gamma)",  # Standard weight decay masking.
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            max_grad_norm=10.0,
            vision_lr_scale=0.1,  # Learning rate multiplier for pretrained vision backbone weights.
            log_dino_grad_norms=True,  # Per-block policy-loss gradients, before clipping/optimizer scaling.
            # Action sampling for validation.
            num_diffusion_steps=10,
            # RTC-style prefix conditioning.
            max_action_prefix=8,  # Exclusive upper bound on prefix lengths.
            p_prefix_cond=1.0,  # Probability of prefix conditioning for examples with unmasked state.
            prefix_noise_scale=0.0,  # Standard deviation of noise added to prefix actions.
        )
    )
    return config
