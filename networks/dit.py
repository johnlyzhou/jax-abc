from functools import partial

import einops
import jax
import jax.numpy as jnp
from flax import nnx

from networks.clip import CLIP_VISION_OUTPUT_DIM
from networks.configs import DiTConfig
from networks.dino import DinoVisionBackbone
from networks.embeddings import TimestepEmbedder, get_1d_sincos_pos_embed
from utils.math import masked_mse
from utils.train_state import Constant

NonAffineLayerNorm = partial(nnx.LayerNorm, use_bias=False, use_scale=False)


def modulate(x, shift, scale):
    """Apply AdaLN-style scale and shift to a pre-normalized input, broadcast along the time axis if necessary."""
    if shift.ndim == 2:
        shift = shift[:, None]
        scale = scale[:, None]
    return x * (1 + scale) + shift


def gate_residual(gate, residual):
    """Apply gating to residual branch, broadcast along the time axis if necessary."""
    if gate.ndim == 2:
        gate = gate[:, None]
    return gate * residual


class DiTAttention(nnx.Module):
    """Self-attention over action tokens."""

    def __init__(self, dim: int, num_heads: int, rngs: nnx.Rngs):
        self.num_heads = num_heads
        self.qkv = nnx.Linear(dim, dim * 3, rngs=rngs)
        self.proj = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, x):
        q, k, v = einops.rearrange(self.qkv(x), "b t (qkv h d) -> qkv b t h d", qkv=3, h=self.num_heads)
        x = nnx.dot_product_attention(q, k, v)
        x = einops.rearrange(x, "b t h d -> b t (h d)")
        return self.proj(x)


class DiTBlock(nnx.Module):
    """DiT block with AdaLN-Zero and vision cross-attention (9-way modulation)."""

    def __init__(self, hidden_size: int, num_heads: int, rngs: nnx.Rngs, mlp_ratio: float = 4.0):
        self.ln_1 = NonAffineLayerNorm(hidden_size, rngs=rngs)
        self.attn = DiTAttention(hidden_size, num_heads, rngs=rngs)
        self.ln_2 = NonAffineLayerNorm(hidden_size, rngs=rngs)
        mlp_hidden_dim = int(mlp_ratio * hidden_size)
        self.mlp = nnx.Sequential(
            nnx.Linear(hidden_size, mlp_hidden_dim, rngs=rngs),
            nnx.gelu,
            nnx.Linear(mlp_hidden_dim, hidden_size, rngs=rngs),
        )
        self.norm_xattn = NonAffineLayerNorm(hidden_size, rngs=rngs)
        self.norm_xattn_kv = NonAffineLayerNorm(hidden_size, rngs=rngs)
        self.xattn = nnx.MultiHeadAttention(num_heads, hidden_size, rngs=rngs, decode=False)
        self.adaln_modulation = nnx.Sequential(
            nnx.silu,
            nnx.Linear(hidden_size, 9 * hidden_size, rngs=rngs),
        )

    def __call__(self, x, c, vision_tokens, prefix_mask=None):
        """Update action tokens using adaptive normalization and vision cross-attention.

        Args:
            x: Action tokens of shape (B, T, H).
            c: Conditioning tensor of shape (B, H) or (B, T, H); or (B, 2, H) if prefix_mask is not None.
            vision_tokens: Visual tokens of shape (B, V, H), where V is the number of visual tokens across cameras.
            prefix_mask: Optional boolean mask of shape (B, T), which selects from (B, 2, H) at each position of T.

        Returns:
            Updated action tokens of shape (B, T, H).
        """
        modulation = self.adaln_modulation(c)  # More efficient to project first before expanding per-position.
        if prefix_mask is not None:
            modulation = jnp.where(prefix_mask[..., None], modulation[:, :1], modulation[:, 1:])

        (shift_msa, scale_msa, gate_msa, shift_xattn, scale_xattn, gate_xattn, shift_mlp, scale_mlp, gate_mlp) = (
            jnp.split(modulation, 9, axis=-1)
        )

        x = x + gate_residual(gate_msa, self.attn(modulate(self.ln_1(x), shift_msa, scale_msa)))

        x_normed = modulate(self.norm_xattn(x), shift_xattn, scale_xattn)
        kv = self.norm_xattn_kv(vision_tokens)
        xattn_out = self.xattn(x_normed, kv)
        x = x + gate_residual(gate_xattn, xattn_out)

        x = x + gate_residual(gate_mlp, self.mlp(modulate(self.ln_2(x), shift_mlp, scale_mlp)))
        return x


class FinalLayer(nnx.Module):
    """Action chunk velocity output head."""

    def __init__(self, hidden_size: int, action_dim: int, rngs: nnx.Rngs):
        self.ln_final = NonAffineLayerNorm(hidden_size, rngs=rngs)
        self.linear = nnx.Linear(hidden_size, action_dim, rngs=rngs)
        self.adaln_modulation = nnx.Sequential(
            nnx.silu,
            nnx.Linear(hidden_size, 2 * hidden_size, rngs=rngs),
        )

    def __call__(self, x, c, prefix_mask=None):
        modulation = self.adaln_modulation(c)  # More efficient to project first before expanding per-position.
        if prefix_mask is not None:
            modulation = jnp.where(prefix_mask[..., None], modulation[:, :1], modulation[:, 1:])

        shift, scale = jnp.split(modulation, 2, axis=-1)
        return self.linear(modulate(self.ln_final(x), shift, scale))


class AttentionPoolBlock(nnx.Module):
    """Learnable queries cross-attend to ViT tokens (per camera)."""

    def __init__(self, embed_dim: int, num_heads: int, rngs: nnx.Rngs, mlp_ratio: float = 4.0):
        self.ln_1 = nnx.LayerNorm(embed_dim, epsilon=1e-5, rngs=rngs)
        self.attention = nnx.MultiHeadAttention(num_heads=num_heads, in_features=embed_dim, rngs=rngs, decode=False)
        self.ln_2 = nnx.LayerNorm(embed_dim, epsilon=1e-5, rngs=rngs)

        mlp_hidden_dim = int(mlp_ratio * embed_dim)
        self.mlp = nnx.Sequential(
            nnx.Linear(embed_dim, mlp_hidden_dim, rngs=rngs),
            partial(nnx.gelu, approximate=False),
            nnx.Linear(mlp_hidden_dim, embed_dim, rngs=rngs),
        )

    def __call__(self, x, queries):
        x_kv = self.ln_1(x)
        x_q = self.ln_1(queries)
        out = self.attention(inputs_q=x_q, inputs_k=x_kv)
        return self.mlp(self.ln_2(out)) + out


class DiffusionTransformer(nnx.Module):
    """DiT module with stacked block parameters + scan over leading axis."""

    def __init__(
        self,
        action_dim: int,
        chunk_length: int,
        hidden_size: int,
        depth: int,
        num_heads: int,
        rngs: nnx.Rngs,
        mlp_ratio: float = 4.0,
    ):
        self.depth = depth
        self.action_embedder = nnx.Linear(action_dim, hidden_size, rngs=rngs)
        pos_embed = get_1d_sincos_pos_embed(hidden_size, chunk_length)
        self.pos_embed = Constant(jnp.asarray(pos_embed, dtype=jnp.float32)[None, ...])

        @nnx.split_rngs(splits=depth)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_stacked_blocks(init_rngs: nnx.Rngs):
            return DiTBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                rngs=init_rngs,
                mlp_ratio=mlp_ratio,
            )

        self.blocks = create_stacked_blocks(rngs)
        self.final_layer = FinalLayer(hidden_size, action_dim, rngs=rngs)

    def __call__(self, x, c, vision_tokens, prefix_mask=None):
        x_embed = self.action_embedder(x) + self.pos_embed.value[:, : x.shape[1]]

        graphdef, state = nnx.split(self.blocks)

        def scan_fn(x, block_state):
            block = nnx.merge(graphdef, block_state)
            return block(x, c, vision_tokens, prefix_mask), None

        x_out, _ = jax.lax.scan(scan_fn, x_embed, state, length=self.depth)
        return self.final_layer(x_out, c, prefix_mask)


class DiTPolicy(nnx.Module):
    """Minimal ABC-DiT in JAX."""

    def __init__(self, seed: int, config: DiTConfig):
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
        img_global_dim = CLIP_VISION_OUTPUT_DIM if config.vision_backbone == "clip" else config.vit_embed_dim
        img_proj_def = nnx.Linear(img_global_dim, H, rngs=rngs)

        if config.vision_backbone == "clip":
            raise NotImplementedError
        else:
            img_backbone_def = DinoVisionBackbone(config, rngs=rngs)

        attn_pool_queries_def = nnx.Dict(
            {
                camera: nnx.Param(
                    0.02 * jax.random.normal(rngs.params(), (1, config.vision_pool_num_queries, config.vit_embed_dim))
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
        )

        self.networks = nnx.Dict(
            state_embedder=state_embedder_def,
            time_embedder=time_embedder_def,
            task_to_hidden=task_to_hidden_def,
            cond_proj=cond_proj_def,
            img_proj=img_proj_def,
            img_backbone=img_backbone_def,
            attn_pool_queries=attn_pool_queries_def,
            attn_pool=attn_pool_def,
            vision_tokens_proj=vision_tokens_proj_def,
            vision_camera_embed=vision_camera_embed_def,
            dit=dit_def,
        )

    def pool_vision_tokens(self, vision_tokens):
        """Pool vision tokens from (Nc, B, Np, D) to (B, Nc * Q, H), where Np is num_patches and Q is num_queries."""
        pooled_tokens = []
        for idx, camera in enumerate(self.camera_keys):
            tokens = vision_tokens[idx]  # Ordering must be the same as self.camera_keys.
            queries = self.networks["attn_pool_queries"][camera].value
            queries = einops.repeat(queries, "1 q d -> b q d", b=tokens.shape[0])
            pooled_tokens.append(self.networks["attn_pool"][camera](tokens, queries))

        Nc = len(self.camera_keys)
        token_stack = jnp.stack(pooled_tokens, axis=1)
        vision_tokens = self.networks["vision_tokens_proj"](token_stack)
        cam_embed = self.networks["vision_camera_embed"](jnp.arange(Nc))
        vision_tokens = vision_tokens + cam_embed[None, :, None, :]
        return einops.rearrange(vision_tokens, "b nc k d -> b (nc k) d")

    def build_vision_tokens(self, images):
        """Encode images as a sequence of vision tokens.

        Args:
            images: dict mapping camera names to ImageNet-normalized images of shape (B, 224, 224, 3).

        Returns: vision tokens of shape (B, num_cameras * queries, hidden_size).
        """
        B = images[self.camera_keys[0]].shape[0]
        num_cameras = len(self.camera_keys)
        if B * num_cameras <= 32:
            # Fuse small inference batches for better GPU utilization. TODO: should tune for our hardware.
            all_images = jnp.concatenate([images[cam] for cam in self.camera_keys])
            all_tokens = self.networks["img_backbone"](all_images)
            all_tokens = einops.rearrange(all_tokens, "(nc b) p d -> nc b p d", nc=num_cameras)
        else:
            # Process image batches sequentially (per-camera).
            all_tokens = jnp.stack([self.networks["img_backbone"](images[cam]) for cam in self.camera_keys])

        return self.pool_vision_tokens(all_tokens)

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
        max_action_prefix: int = 0,
        p_prefix_cond: float = 1.0,
        prefix_noise_scale: float = 0.0,
    ):
        """Compute flow-matching training loss with optional action prefix conditioning.

        Args:
            batch: Training batch dictionary.
                state: proprioceptive state of shape (B, state_dim).
                images: dict mapping camera names to images of shape (B, H, W, C).
                actions: actions of shape (B, T, action_dim).
                task_vec_clip: language instruction embedding of shape (B, task_embed_dim).
                state_is_masked: optional boolean mask of shape (B,), turns off prefix conditioning for those examples.
            noise: Base noise of shape (B, T, action_dim), sampled from standard Gaussian if None.
            t: Diffusion timesteps of shape (B, 1, 1), sampled from a uniform distribution [0, 1] if None.
            max_action_prefix: Upper bound (exclusive) on sampled prefix lengths; 0 turns off prefix conditioning.
            p_prefix_cond: Probability of applying prefix conditioning to an unmasked example.
            prefix_noise_scale: Standard deviation of Gaussian noise added to prefix actions.
        """
        state = batch["state"]
        actions = batch["actions"]
        B, T, action_dim = actions.shape

        if noise is None:
            noise = jax.random.normal(self.rngs.training(), actions.shape)

        if t is None:
            t = jax.random.uniform(self.rngs.training(), (B, 1, 1))

        # Sample action prefix mask and set diffusion time to 0 for prefix actions.
        if max_action_prefix > 0 and p_prefix_cond > 0.0:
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
        vision_tokens = self.build_vision_tokens(batch["images"])
        t_cond = t_per_position.squeeze(-1) if prefix_mask is not None else t[:, 0, 0]  # (B, T) or (B,)
        c = self.compute_cond(state, batch["task_vec_clip"], t_cond)

        pred_vel = self.predict_velocity(x_t, c, vision_tokens)
        vel = noise - actions

        if prefix_mask is not None:
            loss = masked_mse(pred_vel, vel, ~prefix_mask)
        else:
            loss = jnp.mean((pred_vel - vel) ** 2)

        return loss, {
            "loss": loss,
            "prefix_frac": jnp.mean(prefix_mask) if prefix_mask is not None else 0.0,
        }

    def sample_actions(
        self,
        batch: dict,
        num_steps: int = 10,
        noise: jax.Array | None = None,
    ):
        B = batch["state"].shape[0]
        if noise is None:
            noise = jax.random.normal(self.rngs.sampling(), (B, self.chunk_length, self.action_dim))

        vision_tokens = self.build_vision_tokens(batch["images"])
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

        vision_tokens = self.build_vision_tokens(batch["images"])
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
