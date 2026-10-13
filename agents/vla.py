import einops
import jax
import jax.numpy as jnp
import ml_collections
import optax
from flax import nnx

from networks.gemma.config import GemmaConfig
from networks.vla import DiffusionActionHead, GemmaVLABackbone, ObsAttentionPool
from utils.math import masked_mse
from utils.nnx_utils import PathRegex

PRETRAINED_BACKBONE = PathRegex(r"networks/backbone/gemma_model/.*")
TOKEN_EMBEDDING = PathRegex(r"networks/backbone/gemma_model/text_token_embedder/.*")
SIGLIP = PathRegex(r"networks/backbone/gemma_model/siglip_vision_model/.*")


class VLAPolicy(nnx.Module):
    """Minimal ABC-VLA in JAX."""

    def __init__(self, seed: int, config: ml_collections.ConfigDict, gemma_model_config: GemmaConfig | None = None):
        """Initialize the Gemma backbone, observation pool, and diffusion action head."""
        init_rng, train_rng, sample_rng = jax.random.split(jax.random.PRNGKey(seed), 3)
        rngs = nnx.Rngs(params=init_rng, training=train_rng, sampling=sample_rng)
        self.rngs = rngs
        self.config = config

        self.camera_keys = list(config["camera_keys"])
        self.chunk_length = config["dit"]["chunk_length"]
        self.action_dim = config["dit"]["action_dim"]

        dit_config = config["dit"]
        backbone_def = GemmaVLABackbone(
            config["backbone"],
            state_dim=dit_config["state_dim"],
            num_images=len(self.camera_keys),
            rngs=rngs,
            model_config=gemma_model_config,
            parameter_dtype=jnp.dtype(config["backbone"]["dtype"]),
        )
        attention_pool_def = ObsAttentionPool(
            vla_hidden_size=backbone_def.model_config.hidden_size,
            diffusion_hidden_size=dit_config["hidden_size"],
            num_pool_tokens=dit_config["num_pool_tokens"],
            num_heads=dit_config["pool_num_heads"],
            rngs=rngs,
            qk_norm=dit_config["pool_qk_norm"],
        )
        diffusion_action_head_def = DiffusionActionHead(
            action_dim=self.action_dim,
            chunk_length=self.chunk_length,
            vla_cond_dim=dit_config["num_pool_tokens"] * dit_config["hidden_size"],
            rngs=rngs,
            hidden_size=dit_config["hidden_size"],
            depth=dit_config["depth"],
            num_heads=dit_config["num_heads"],
            mlp_ratio=dit_config["mlp_ratio"],
            state_dim=dit_config["state_dim"] if dit_config["direct_state_conditioning"] else 0,
            remat_policy=dit_config.get("remat_policy", "nothing_saveable"),
            scan_unroll=dit_config.get("scan_unroll", True),
        )
        self.networks = nnx.Dict(
            backbone=backbone_def,
            attention_pool=attention_pool_def,
            diffusion_action_head=diffusion_action_head_def,
        )

    def configure_filter(self):
        """Select trainable parameters, excluding unused layers and configured frozen backbone components."""
        config = self.config["backbone"]
        feature_layer = self.networks["backbone"].feature_layer

        def unused_decoder_layers(path, value):
            return path[:5] == ("networks", "backbone", "gemma_model", "model", "layers") and path[5] > feature_layer

        excluded = [
            PathRegex(r"networks/backbone/gemma_model/model/norm/.*"),
            unused_decoder_layers,
        ]
        if not config["proprio_token"]:
            excluded.append(PathRegex(r"networks/backbone/state_proj_mlp/.*"))
        if not config["train_backbone"]:
            excluded.append(PRETRAINED_BACKBONE)
        else:
            if not config["train_token_embedding"]:
                excluded.append(TOKEN_EMBEDDING)
            if not config["train_siglip"]:
                excluded.append(SIGLIP)

        return nnx.All(nnx.Param, PathRegex(r"networks/.*"), nnx.Not(nnx.Any(*excluded)))

    def configure_optimizers(self):
        """Configure AdamW with linear warmup, global clipping, and a separate backbone learning rate."""
        config = self.config

        def learning_rate(step):
            return config["learning_rate"] * jnp.minimum((step + 1) / max(config["lr_warmup_steps"], 1), 1.0)

        no_decay = PathRegex(config["weight_decay_mask"]) if config["weight_decay_mask"] is not None else None

        def param_path(path):
            return tuple(key.key for key in path if isinstance(key, jax.tree_util.DictKey))

        def decay_mask(params):
            return jax.tree.map_with_path(lambda path, _: not no_decay(param_path(path), None), params)

        def adamw(lr_scale):
            return optax.adamw(
                learning_rate=lambda step: lr_scale * learning_rate(step),
                b1=config["adam_beta1"],
                b2=config["adam_beta2"],
                eps=config["adam_epsilon"],
                weight_decay=config["weight_decay"],
                mask=decay_mask if no_decay is not None else None,
            )

        def param_labels(params):
            return jax.tree.map_with_path(
                lambda path, _: "backbone" if PRETRAINED_BACKBONE(param_path(path), None) else "scratch", params
            )

        # Clip all gradients together before applying the learning-rate groups.
        return optax.chain(
            optax.clip_by_global_norm(config["max_grad_norm"]),
            optax.multi_transform(
                {"scratch": adamw(1.0), "backbone": adamw(config["backbone_lr_scale"])}, param_labels
            ),
        )

    def encode_condition(self, batch):
        """Encode pretokenized, array-only observations into flattened float32 conditioning."""
        if "prompts" in batch or "prompt_token_ids" not in batch or "prompt_lengths" not in batch:
            raise ValueError("Tokenize prompts outside the policy before calling or applying JIT.")
        if isinstance(batch["images"], dict):
            batch = dict(batch, images=jnp.stack([batch["images"][camera] for camera in self.camera_keys], axis=1))
        hidden, padding = self.networks["backbone"](batch)
        return self.networks["attention_pool"](hidden.astype(jnp.float32), padding)

    @staticmethod
    def _flatten_diffusion_draws(array, batch_size: int, draws: int):
        """Helper to flatten batch and diffusion-draw axes while leaving None or already flattened arrays."""
        if array is None or array.shape[0] == batch_size * draws:
            return array
        return einops.rearrange(array, "b dr ... -> (b dr) ...", b=batch_size, dr=draws)

    def __call__(
        self,
        batch: dict,
        noise: jax.Array | None = None,
        t: jax.Array | None = None,
        *,
        prefix_lengths: jax.Array | None = None,
        num_diffusion_draws: int | None = None,
        validation: bool = False,
    ):
        """Compute rectified-flow loss, excluding clean action-prefix positions.

        Args:
            batch: Pretokenized, array-only observations with actions of shape (B, T, action_dim).
            noise: Optional Gaussian noise of shape (B * draws, T, action_dim) or (B, draws, T, action_dim).
            t: Optional diffusion times, one per draw. Singleton trailing dimensions are accepted.
            prefix_lengths: Optional prefix lengths, one per draw.
            num_diffusion_draws: Independent draws per observation. Defaults to the configured count.
            validation: Disable prefixes and report sampled action MSE.
        """
        # Encode observations once for all diffusion draws.
        condition = self.encode_condition(batch)
        actions = batch["actions"].astype(jnp.float32)
        state = batch["state"].astype(jnp.float32) if self.config["dit"]["direct_state_conditioning"] else None
        batch_size, length, action_dim = actions.shape
        state_is_masked = batch.get("state_is_masked")

        # Reuse each observation's conditioning across independent diffusion draws.
        dr = self.config["num_diffusion_draws"] if num_diffusion_draws is None else num_diffusion_draws
        if dr > 1:
            noise = self._flatten_diffusion_draws(noise, batch_size, dr)
            t = self._flatten_diffusion_draws(t, batch_size, dr)
            prefix_lengths = self._flatten_diffusion_draws(prefix_lengths, batch_size, dr)
            condition = einops.repeat(condition, "b h -> (b dr) h", dr=dr)
            actions = einops.repeat(actions, "b t a -> (b dr) t a", dr=dr)
            state = einops.repeat(state, "b s -> (b dr) s", dr=dr) if state is not None else None
            state_is_masked = (
                einops.repeat(state_is_masked, "b -> (b dr)", dr=dr) if state_is_masked is not None else None
            )
        count = batch_size * dr
        if noise is None:
            noise = jax.random.normal(self.rngs.training(), actions.shape)
        if t is None:
            t = jax.random.uniform(self.rngs.training(), (count,))
        t = t.reshape(count, 1, 1)

        # Set time for action prefixes to zero during training.
        max_prefix = self.config["max_action_prefix"]
        prefix_probability = self.config["p_prefix_cond"]
        prefix_mask = None
        if not validation and (prefix_lengths is not None or (max_prefix > 0 and prefix_probability > 0)):
            if prefix_lengths is None:
                apply = jax.random.uniform(self.rngs.training(), (count,)) < prefix_probability
                if state_is_masked is not None:
                    apply &= ~state_is_masked
                sampled = jax.random.randint(self.rngs.training(), (count,), 0, max_prefix)
                prefix_lengths = jnp.where(apply, sampled, 0)
            prefix_mask = (jnp.arange(length)[None, :] < prefix_lengths[:, None])[..., None]
            t_per_position = jnp.where(prefix_mask, 0.0, t)
        else:
            t_per_position = t

        # Interpolate actions toward noise and optionally perturb the prefix.
        x_t = (1 - t_per_position) * actions + t_per_position * noise
        if prefix_mask is not None and self.config["prefix_noise_scale"] > 0:
            x_t += (
                self.config["prefix_noise_scale"] * jax.random.normal(self.rngs.training(), actions.shape) * prefix_mask
            )
        # Predict flow velocity and exclude prefix positions from the loss.
        t_cond = t_per_position[..., 0] if prefix_mask is not None else t[:, 0, 0]
        velocity = self.networks["diffusion_action_head"](x_t, t_cond, condition, state)
        target = noise - actions
        loss = (
            masked_mse(velocity, target, ~prefix_mask)
            if prefix_mask is not None
            else jnp.mean((velocity - target) ** 2)
        )
        info = {"loss": loss, "prefix_frac": jnp.mean(prefix_mask) if prefix_mask is not None else 0.0}

        # Sample once per observation for validation, or report the training loss weight.
        if validation:
            sampling_condition = condition[::dr]
            sampling_state = state[::dr] if state is not None else None
            sampled_actions = self.compute_flow_actions(
                sampling_condition, sampling_state, self.config["num_diffusion_steps"]
            )
            info["mse"] = jnp.mean((sampled_actions - batch["actions"]) ** 2)
        else:
            info["grad_weight"] = jnp.sum(~prefix_mask) if prefix_mask is not None else actions.size // action_dim
        return loss, info

    def compute_flow_actions(
        self,
        condition: jax.Array,
        state: jax.Array | None,
        num_steps: int,
        noise: jax.Array | None = None,
        action_prefix: jax.Array | None = None,
        prefix_length: int | jax.Array | None = None,
    ):
        """Integrate flow velocities into actions using cached conditioning and an optional fixed prefix."""
        batch_size = condition.shape[0]
        if noise is None:
            noise = jax.random.normal(self.rngs.sampling(), (batch_size, self.chunk_length, self.action_dim))

        prefix_mask = None
        if action_prefix is not None:
            assert prefix_length is not None, "prefix_length is required with action_prefix"
            prefix_mask = (jnp.arange(self.chunk_length)[None, :] < jnp.asarray(prefix_length)[..., None])[..., None]
            noise = jnp.where(prefix_mask, action_prefix, noise)
        dt = -1.0 / num_steps

        def scan_fn(x_t, i):
            t = jnp.full((batch_size,), 1.0 + i * dt)
            if prefix_mask is not None:
                t = jnp.where(prefix_mask[..., 0], 0.0, t[:, None])
            velocity = self.networks["diffusion_action_head"](x_t, t, condition, state)
            x_t = x_t + dt * velocity
            if prefix_mask is not None:
                x_t = jnp.where(prefix_mask, action_prefix, x_t)
            return x_t, None

        actions, _ = jax.lax.scan(scan_fn, noise, jnp.arange(num_steps))
        return actions

    def sample_actions(
        self,
        batch: dict,
        num_steps: int = 10,
        noise: jax.Array | None = None,
        *,
        action_prefix: jax.Array | None = None,
        prefix_length: int | jax.Array | None = None,
    ):
        """Sample actions with reverse-time Euler integration and an optional fixed prefix.

        Args:
            batch: Pretokenized, array-only observations.
            num_steps: Number of Euler integration steps. Defaults to 10.
            noise: Optional initial Gaussian noise of shape (B, chunk_length, action_dim).
            action_prefix: Optional actions of shape (B, chunk_length, action_dim), held fixed at diffusion time zero.
            prefix_length: Number of fixed prefix positions, as a scalar or array of shape (B,).
                Required when action_prefix is provided.

        Returns:
            Actions of shape (B, chunk_length, action_dim).
        """
        condition = self.encode_condition(batch)
        state = batch["state"].astype(jnp.float32) if self.config["dit"]["direct_state_conditioning"] else None
        return self.compute_flow_actions(condition, state, num_steps, noise, action_prefix, prefix_length)


def get_config():
    """Return VLA architecture, optimizer, flow-loss, and sampling defaults."""
    return ml_collections.ConfigDict(
        {
            "camera_keys": ("top", "left", "right"),
            "learning_rate": 1e-4,
            "lr_warmup_steps": 1000,
            "weight_decay": 0.01,
            "weight_decay_mask": None,  # Optional regex matching parameters excluded from weight decay.
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "adam_epsilon": 1e-8,
            "max_grad_norm": 10.0,
            "backbone_lr_scale": 1.0,  # Learning-rate multiplier for Gemma/SigLIP parameters.
            "max_action_prefix": 8,  # Exclusive upper bound on sampled prefix lengths.
            "p_prefix_cond": 1.0,
            "prefix_noise_scale": 0.0,
            "num_diffusion_draws": 1,
            "num_diffusion_steps": 10,
            "backbone": {
                "image_size": 224,
                "fixed_seq_len": 256,
                "feature_layer": -1,
                "proprio_token": True,
                "dtype": "float32",
                # Optional matrix compute dtype; parameters retain their configured dtype.
                "autocast_dtype": "bfloat16",
                "train_backbone": True,
                "train_siglip": True,
                "train_token_embedding": False,
                "gemma_remat_policy": "dots_with_no_batch_dims_saveable",  # Checkpoint policy for decoder layers.
                "siglip_remat_policy": "nothing_saveable",  # Checkpoint policy for scanned vision blocks.
            },
            "dit": {
                "hidden_size": 512,
                "depth": 8,
                "num_heads": 8,
                "mlp_ratio": 4.0,
                "state_dim": 14,
                "action_dim": 14,
                "chunk_length": 30,
                "num_pool_tokens": 8,
                "pool_num_heads": 8,
                "pool_qk_norm": True,
                "direct_state_conditioning": True,
                "remat_policy": "dots_with_no_batch_dims_saveable",  # Checkpoint policy for scanned action blocks.
                "scan_unroll": True,
            },
        }
    )
