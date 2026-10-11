import math
from functools import partial

import einops
import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import initializers as init

from networks.common import GELU, AdaLN, gate_residual
from networks.embeddings import TimestepEmbedder, get_1d_sincos_pos_embed
from utils.nnx_utils import Constant

STATE_TOKEN_TAG = "<state>"
ACTION_START_TAG = "<action_start>"

LayerNorm = partial(nnx.LayerNorm, epsilon=1e-5)


class DiTBlock(nnx.Module):
    """DiT block with AdaLN-Zero (6-way modulation)."""

    def __init__(self, hidden_size: int, num_heads: int, rngs: nnx.Rngs, mlp_ratio: float = 4.0):
        self.ln_1 = AdaLN(hidden_size, rngs=rngs)
        # Match Xavier initialization over the reference's packed QKV matrix.
        self.attn = nnx.MultiHeadAttention(
            num_heads,
            hidden_size,
            rngs=rngs,
            kernel_init=init.variance_scaling(0.5, "fan_in", "uniform"),
            out_kernel_init=init.xavier_uniform(),
            decode=False,
        )
        self.ln_2 = AdaLN(hidden_size, rngs=rngs)
        mlp_hidden_dim = int(mlp_ratio * hidden_size)
        self.mlp = nnx.Sequential(
            nnx.Linear(hidden_size, mlp_hidden_dim, rngs=rngs, kernel_init=init.xavier_uniform()),
            GELU(approximate=True),
            nnx.Linear(mlp_hidden_dim, hidden_size, rngs=rngs, kernel_init=init.xavier_uniform()),
        )
        self.adaln_modulation = nnx.Sequential(
            nnx.silu,
            nnx.Linear(hidden_size, 6 * hidden_size, rngs=rngs, kernel_init=init.zeros_init()),
        )

    def __call__(self, x, c):
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = jnp.split(
            self.adaln_modulation(c), 6, axis=-1
        )
        x = x + gate_residual(gate_msa, self.attn(self.ln_1(x, shift_msa, scale_msa)))
        x = x + gate_residual(gate_mlp, self.mlp(self.ln_2(x, shift_mlp, scale_mlp)))
        return x


class FinalLayer(nnx.Module):
    """Action chunk velocity output head."""

    def __init__(self, hidden_size: int, action_dim: int, rngs: nnx.Rngs):
        self.ln_final = AdaLN(hidden_size, rngs=rngs)
        self.linear = nnx.Linear(hidden_size, action_dim, rngs=rngs, kernel_init=init.zeros_init())
        self.adaln_modulation = nnx.Sequential(
            nnx.silu,
            nnx.Linear(hidden_size, 2 * hidden_size, rngs=rngs, kernel_init=init.zeros_init()),
        )

    def __call__(self, x, c):
        shift, scale = jnp.split(self.adaln_modulation(c), 2, axis=-1)
        return self.linear(self.ln_final(x, shift, scale))


class DiffusionActionHead(nnx.Module):
    """AdaLN-Zero DiT action head with optional direct state conditioning."""

    def __init__(
        self,
        action_dim: int,
        chunk_length: int,
        vla_cond_dim: int,
        rngs: nnx.Rngs,
        hidden_size: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        state_dim: int = 0,
        remat_policy: str | None = "nothing_saveable",
        scan_unroll: bool = True,
    ):
        self.use_vla_cond = vla_cond_dim > 0
        self.depth = depth
        self.remat_policy = remat_policy
        self.scan_unroll = scan_unroll

        # Embeddings for diffusion timestep and proprioceptive state.
        self.time_embedder = TimestepEmbedder(hidden_size, rngs=rngs, kernel_init=init.normal(stddev=0.02))
        cond_input_dim = hidden_size + vla_cond_dim
        if state_dim > 0:
            self.state_embedder = nnx.Linear(state_dim, hidden_size, rngs=rngs, kernel_init=init.xavier_uniform())
            cond_input_dim += hidden_size
        else:
            self.state_embedder = None

        self.cond_proj = nnx.Sequential(
            nnx.Linear(
                cond_input_dim,
                hidden_size,
                rngs=rngs,
                kernel_init=init.normal(stddev=1 / math.sqrt(cond_input_dim)),
            ),
            nnx.silu,
            nnx.Linear(
                hidden_size,
                hidden_size,
                rngs=rngs,
                kernel_init=init.normal(stddev=1 / math.sqrt(hidden_size)),
            ),
            LayerNorm(hidden_size, rngs=rngs),
        )

        # Action embedding and fixed additive positional embeddings per chunk position.
        self.action_embedder = nnx.Linear(action_dim, hidden_size, rngs=rngs, kernel_init=init.xavier_uniform())
        self.pos_embed = Constant(
            jnp.asarray(get_1d_sincos_pos_embed(hidden_size, chunk_length), dtype=jnp.float32)[None]
        )

        # Diffusion Transformer blocks.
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

    def build_condition(self, vla_cond, timestep, state):
        """Combine VLM inputs, robot state, and embedded time into global or per-position conditioning."""
        cond_list = [vla_cond] if self.use_vla_cond else []
        if self.state_embedder is not None and state is not None:
            cond_list.append(self.state_embedder(state))

        if timestep.ndim == 3:
            cond_list = [
                einops.repeat(cond, "b h -> b t h", t=timestep.shape[1]) if cond.ndim == 2 else cond
                for cond in cond_list
            ]
        return self.cond_proj(jnp.concatenate([*cond_list, timestep], axis=-1))

    def __call__(self, x_t, t, vla_cond, state=None):
        """Predict action velocities from noisy actions and VLM conditioning, where T is the action chunk length.

        Args:
            x_t: Noisy actions of shape (B, T, action_dim), with T <= chunk_length.
            t: Diffusion timesteps of shape (B,) or (B, T) for per-position conditioning.
            vla_cond: Flattened pooled VLM features of shape (B, vla_cond_dim).
            state: Robot state of shape (B, state_dim), required when direct state conditioning is enabled.

        Returns:
            Predicted action velocities of shape (B, T, action_dim).
        """
        time_embed = self.time_embedder(t)
        c = self.build_condition(vla_cond, time_embed, state)
        z_t = self.action_embedder(x_t) + self.pos_embed.value[:, : x_t.shape[1]]

        graphdef, state = nnx.split(self.blocks)

        def scan_fn(x, block_state):
            block = nnx.merge(graphdef, block_state)
            return block(x, c), None

        if self.remat_policy is not None:
            policy = getattr(jax.checkpoint_policies, self.remat_policy)
            scan_fn = jax.checkpoint(scan_fn, policy=policy, prevent_cse=False)

        x_out, _ = jax.lax.scan(scan_fn, z_t, state, length=self.depth, unroll=self.scan_unroll)
        return self.final_layer(x_out, c)


class ObsAttentionPool(nnx.Module):
    """Pool a VLM token sequence into a fixed-size AdaLN conditioning vector for the diffusion action head."""

    def __init__(
        self,
        vla_hidden_size: int,
        diffusion_hidden_size: int,
        num_pool_tokens: int,
        num_heads: int,
        rngs: nnx.Rngs,
        qk_norm: bool = True,
    ):
        self.qk_norm = qk_norm
        self.num_heads = num_heads

        self.obs_input_norm = LayerNorm(vla_hidden_size, rngs=rngs)
        self.obs_proj = nnx.Linear(vla_hidden_size, diffusion_hidden_size, rngs=rngs, kernel_init=init.xavier_uniform())
        self.pool_query = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (1, num_pool_tokens, diffusion_hidden_size))
        )
        # Match Xavier initialization over PyTorch's packed (3H, H) QKV matrix.
        self.pool_attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=diffusion_hidden_size,
            rngs=rngs,
            kernel_init=init.variance_scaling(0.5, "fan_in", "uniform"),
            out_kernel_init=init.variance_scaling(1 / 3, "fan_in", "uniform"),
            bias_init=init.zeros_init(),
        )
        self.pool_norm = LayerNorm(diffusion_hidden_size, rngs=rngs)

        if qk_norm:
            head_dim = diffusion_hidden_size // num_heads
            self.q_norm = LayerNorm(head_dim, rngs=rngs, use_bias=False, use_scale=False)
            self.k_norm = LayerNorm(head_dim, rngs=rngs, use_bias=False, use_scale=False)

    def __call__(self, obs_seq, key_padding_mask=None):
        """Pool tokens of shape (B, T, D) to (B, num_pool_tokens * H)."""
        B = obs_seq.shape[0]
        obs_proj = self.obs_proj(self.obs_input_norm(obs_seq))
        query = einops.repeat(self.pool_query.value, "1 np h -> b np h", b=B)
        mask = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]

        if self.qk_norm:
            # NNX MHA projections already return with the head dimensions, no need for extra reshaping.
            q = self.q_norm(self.pool_attn.query(query))
            k = self.k_norm(self.pool_attn.key(obs_proj))
            v = self.pool_attn.value(obs_proj)

            pooled = nnx.dot_product_attention(q, k, v, mask=mask)
            pooled = self.pool_attn.out(pooled)
        else:
            pooled = self.pool_attn(query, obs_proj, mask=mask, decode=False)

        return einops.rearrange(self.pool_norm(pooled), "b np h -> b (np h)")
