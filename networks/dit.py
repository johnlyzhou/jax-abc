from functools import partial

import einops
import jax
import jax.numpy as jnp
from flax import nnx

from networks.activations import GELU
from networks.embeddings import get_1d_sincos_pos_embed
from utils.nnx_utils import Constant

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
            GELU(approximate=True),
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
            GELU(approximate=False),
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
        remat_policy: str | None = "nothing_saveable",
        scan_unroll: bool = True,
    ):
        self.depth = depth
        self.remat_policy = remat_policy
        self.scan_unroll = scan_unroll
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
        """Predict action velocities from noisy actions and conditioning, where T is the action chunk length.

        Args:
            x: Noisy actions of shape (B, T, action_dim), with T <= chunk_length.
            c: Conditioning of shape (B, H), (B, T, H) for per-position conditioning, or (B, 2, H) when 'prefix_mask'
                is passed in, where index 0 corresponds to prefix positions and 1 to standard positions.
            vision_tokens: Projected visual features of shape (B, V, H), where V is the number of visual tokens.
            prefix_mask: Optional boolean array of shape (B, T), selecting between c[:, 0] and c[:, 1]. Note that this
                selects conditioning and is *not* an attention mask.

        Returns:
            Predicted action velocities of shape (B, T, action_dim).
        """
        x_embed = self.action_embedder(x) + self.pos_embed.value[:, : x.shape[1]]

        graphdef, state = nnx.split(self.blocks)

        def scan_fn(x, block_state):
            block = nnx.merge(graphdef, block_state)
            return block(x, c, vision_tokens, prefix_mask), None

        if self.remat_policy is not None:
            policy = getattr(jax.checkpoint_policies, self.remat_policy)
            scan_fn = jax.checkpoint(scan_fn, policy=policy, prevent_cse=False)

        x_out, _ = jax.lax.scan(scan_fn, x_embed, state, length=self.depth, unroll=self.scan_unroll)
        return self.final_layer(x_out, c, prefix_mask)
