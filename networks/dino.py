from functools import partial
from typing import Tuple

import einops
import jax
import jax.numpy as jnp
from flax import nnx

from networks.activations import GELU
from utils.nnx_utils import Constant

kernel_init = nnx.initializers.truncated_normal(stddev=0.02, lower=-100.0, upper=100.0)
bias_init = nnx.initializers.zeros

# Common defaults for Dino/PyTorch.
Linear = partial(nnx.Linear, kernel_init=kernel_init, bias_init=bias_init)
LayerNorm = partial(nnx.LayerNorm, epsilon=1e-5)


class DinoPatchEmbed(nnx.Module):
    def __init__(self, rngs: nnx.Rngs, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        # NNX Conv initialization differs from torch, but we will load pretrained weights anyway.
        self.proj = nnx.Conv(
            in_chans,
            embed_dim,
            kernel_size=(patch_size, patch_size),
            strides=(patch_size, patch_size),
            padding="VALID",
            rngs=rngs,
        )

    def __call__(self, x):
        """Returns the flattened patches along with the height and width of the original patch grid."""
        x = self.proj(x)
        return einops.rearrange(x, "b h w d -> b (h w) d"), x.shape[1], x.shape[2]


class LayerScale(nnx.Module):
    def __init__(self, dim: int, init_values: float = 1e-5):
        self.gamma = nnx.Param(init_values * jnp.ones(dim))

    def __call__(self, x):
        return x * self.gamma


class DinoMLP(nnx.Module):
    def __init__(self, dim: int, hidden: int, rngs: nnx.Rngs):
        self.fc1 = Linear(dim, hidden, rngs=rngs)
        self.act = GELU(approximate=False)
        self.fc2 = Linear(hidden, dim, rngs=rngs)

    def __call__(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LinearKMaskedBias(nnx.Module):
    """Linear layer for QKV where third of the bias corresponding to K is zeroed."""

    def __init__(self, in_features: int, out_features: int, rngs: nnx.Rngs):
        assert out_features % 3 == 0
        qkv_dim = out_features // 3
        self.dtype = jnp.float32  # Allows us to recursively set computation dtype.

        self.kernel = nnx.Param(kernel_init(rngs.params(), (in_features, out_features)))
        self.bias = nnx.Param(bias_init(rngs.params(), (out_features,)))
        bias_mask = jnp.concatenate([jnp.ones(qkv_dim), jnp.zeros(qkv_dim), jnp.ones(qkv_dim)], axis=0)
        self.bias_mask = Constant(bias_mask)

    def __call__(self, x):
        x = x.astype(self.dtype)
        kernel = self.kernel.value.astype(self.dtype)
        bias = self.bias.value.astype(self.dtype)
        bias_mask = self.bias_mask.value.astype(self.dtype)
        return x @ kernel + bias * bias_mask


class DinoRoPE(nnx.Module):
    """RoPE over 2D grid of patches with base = 100 and separate coordinate normalization."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        rngs: nnx.Rngs,
        base: float = 100.0,
        rescale_coords: float = 2.0,
        deterministic: bool = False,
    ):
        self.rngs = rngs
        self.deterministic = deterministic  # Used to determine train vs. eval mode.
        self.d_head = embed_dim // num_heads
        self.rescale_coords = rescale_coords
        periods = base ** (2 * jnp.arange(self.d_head // 4, dtype=jnp.float32) / (self.d_head // 2))
        self.periods = Constant(periods)

    def __call__(self, H, W):
        coords_h = jnp.arange(0.5, H, dtype=jnp.float32) / H
        coords_w = jnp.arange(0.5, W, dtype=jnp.float32) / W
        coords = jnp.stack(jnp.meshgrid(coords_h, coords_w, indexing="ij"), axis=-1)
        coords = einops.rearrange(coords, "h w c -> (h w) c", c=2)
        coords = 2.0 * coords - 1.0

        # During training, optionally rescale coordinates by a random multiplier as a form of augmentation.
        if not self.deterministic and self.rescale_coords is not None:
            r = jnp.log(self.rescale_coords)
            rescale = jnp.exp(jax.random.uniform(self.rngs.training(), (1,), minval=-r, maxval=r))
            coords *= rescale

        angles = 2 * jnp.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = einops.repeat(angles, "p c f -> p (r c f)", r=2)
        return jnp.sin(angles), jnp.cos(angles)


def rope_rotate_half(x):
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


class DinoAttention(nnx.Module):
    def __init__(self, dim: int, num_heads: int, rngs: nnx.Rngs):
        self.num_heads = num_heads
        self.qkv = LinearKMaskedBias(dim, dim * 3, rngs=rngs)
        self.proj = Linear(dim, dim, rngs=rngs)

    def apply_rope(self, x, sin, cos):
        """Apply RoPE to patch tokens, performing computation in FP32 before returning to input dtype."""
        input_dtype = x.dtype
        n_prefix = x.shape[1] - sin.shape[0]
        prefix = x[:, :n_prefix]
        patches = x[:, n_prefix:].astype(jnp.float32)

        sin = sin[None, :, None, :]
        cos = cos[None, :, None, :]
        patches = cos * patches + sin * rope_rotate_half(patches)
        return jnp.concatenate([prefix, patches.astype(input_dtype)], axis=1)

    def __call__(self, x, rope: Tuple[jax.Array, jax.Array] | None = None, mask: jax.Array | None = None):
        q, k, v = einops.rearrange(self.qkv(x), "b n (qkv nh hd) -> qkv b n nh hd", nh=self.num_heads, qkv=3)

        if rope is not None:
            sin, cos = rope
            q = self.apply_rope(q, sin, cos)
            k = self.apply_rope(k, sin, cos)

        if q.dtype == jnp.bfloat16:
            # JAX cuDNN implementation requires even sequence lengths.
            length = q.shape[1]
            padding = ((0, 0), (0, length % 2), (0, 0), (0, 0))
            lengths = jnp.full((q.shape[0],), length, dtype=jnp.int32)
            if mask is not None:
                mask = jnp.pad(mask, ((0, 0), (0, 0), (0, length % 2), (0, length % 2)))
            out = jax.nn.dot_product_attention(
                jnp.pad(q, padding),
                jnp.pad(k, padding),
                jnp.pad(v, padding),
                mask=mask,
                query_seq_lengths=lengths,
                key_value_seq_lengths=lengths,
                implementation="cudnn",
            )[:, :length]
        else:
            out = jax.nn.dot_product_attention(q, k, v, mask=mask, implementation="xla")
        return self.proj(einops.rearrange(out, "b n nh hd -> b n (nh hd)"))


class DinoBlock(nnx.Module):
    def __init__(self, dim: int, num_heads: int, rngs: nnx.Rngs, ffn_ratio: float = 4.0):
        self.norm1 = LayerNorm(dim, rngs=rngs)
        self.attn = DinoAttention(dim, num_heads, rngs=rngs)
        self.ls1 = LayerScale(dim)
        self.norm2 = LayerNorm(dim, rngs=rngs)
        self.mlp = DinoMLP(dim, int(dim * ffn_ratio), rngs=rngs)
        self.ls2 = LayerScale(dim)

    def __call__(self, x, rope: Tuple[jax.Array, jax.Array] | None = None, mask: jax.Array | None = None):
        x = x + self.ls1(self.attn(self.norm1(x), rope=rope, mask=mask))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoVisionTransformer(nnx.Module):
    N_STORAGE_TOKENS = 4

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        rngs: nnx.Rngs,
        remat_policy: str | None = None,
    ):
        self.depth = depth
        self.remat_policy = remat_policy
        token_init = nnx.initializers.normal(stddev=0.02)

        self.cls_token = nnx.Param(token_init(rngs.params(), (1, 1, embed_dim)))
        self.storage_tokens = nnx.Param(token_init(rngs.params(), (1, self.N_STORAGE_TOKENS, embed_dim)))
        # Unused mask token for DINO patch-prediction pretraining objective, included for compatibility.
        self.mask_token = nnx.Param(nnx.initializers.zeros(rngs.params(), (1, embed_dim)))

        self.patch_embed = DinoPatchEmbed(embed_dim=embed_dim, rngs=rngs)
        self.rope_embed = DinoRoPE(embed_dim=embed_dim, num_heads=num_heads, rngs=rngs)

        # Initialize stacked Dino blocks.
        @nnx.split_rngs(splits=depth)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_stacked_blocks(init_rngs: nnx.Rngs):
            return DinoBlock(embed_dim, num_heads, rngs=init_rngs)

        self.blocks = create_stacked_blocks(rngs)
        self.norm = LayerNorm(embed_dim, rngs=rngs)

    def _embed_image_tokens(self, images):
        """Assemble the original DINO sequence and patch RoPE."""
        patches, H, W = self.patch_embed(images)
        B = patches.shape[0]
        x = jnp.concatenate(
            [
                einops.repeat(self.cls_token.value, "1 1 d -> b 1 d", b=B),
                einops.repeat(self.storage_tokens.value, "1 n d -> b n d", b=B),
                patches,
            ],
            axis=1,
        )
        return x, self.rope_embed(H, W)

    def forward_blocks(self, x, rope, mask=None):
        """Scan over stacked Transformer blocks and perform final normalization."""
        graphdef, state = nnx.split(self.blocks)

        def scan_fn(x, block_state):
            block = nnx.merge(graphdef, block_state)
            return block(x, rope, mask=mask), None

        if self.remat_policy is not None:
            policy = getattr(jax.checkpoint_policies, self.remat_policy)
            scan_fn = jax.checkpoint(scan_fn, policy=policy, prevent_cse=False)
        x, _ = jax.lax.scan(scan_fn, x, state, length=self.depth)
        return self.norm(x)

    def encode_image_tokens(self, images):
        """Return normalized CLS + patch features, dropping storage tokens."""
        x, rope = self._embed_image_tokens(images)
        x = self.forward_blocks(x, rope)
        return jnp.concatenate([x[:, :1], x[:, 1 + self.N_STORAGE_TOKENS :]], axis=1)


class ConditionalDinoVisionTransformer(DinoVisionTransformer):
    """DINO with readouts and optional one-way conditioning; cond_embed_dim=None omits the projection."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        rngs: nnx.Rngs,
        cond_embed_dim: int | None = None,
        num_readout_tokens: int = 12,
        remat_policy: str | None = None,
        num_cameras: int = 1,
    ):
        super().__init__(embed_dim, depth, num_heads, rngs, remat_policy=remat_policy)
        self.num_readout_tokens = num_readout_tokens
        self.num_cameras = num_cameras
        self.cond_embed_dim = cond_embed_dim
        self.cond_proj = Linear(cond_embed_dim, embed_dim, rngs=rngs) if cond_embed_dim is not None else None
        token_init = nnx.initializers.normal(stddev=0.02)
        self.readout_tokens = nnx.Param(token_init(rngs.params(), (num_cameras, num_readout_tokens, embed_dim)))

    def encode_tokens(
        self,
        images: jax.Array,
        cond_tokens: jax.Array | None = None,
        camera_ids: int | jax.Array | None = None,
    ) -> jax.Array:
        """Return normalized [CLS, readouts, patches] with optional conditioning.

        Token order is [CLS, storage, conditioning, readout tokens, patches]. Conditioning and readout tokens
        attend to all other tokens and evolve jointly, whereas image tokens attend only to other image tokens.

        Args:
            images: Images of shape (B, H, W, 3).
            cond_tokens: Conditioning of shape (B, D) or (B, T, D), or None to omit conditioning tokens.
            camera_ids: Scalar camera index or indices of shape (B,). Defaults to camera 0 for a single camera.

        Returns:
            Tokens of shape (B, 1 + num_readout_tokens + num_patches, embed_dim).
        """
        if camera_ids is None and self.num_cameras != 1:
            raise ValueError("camera_ids is required for multi-camera readouts")
        camera_ids = 0 if camera_ids is None else camera_ids
        camera_ids = jnp.broadcast_to(jnp.asarray(camera_ids, dtype=jnp.int32), (images.shape[0],))

        visual, rope = self._embed_image_tokens(images)
        if cond_tokens is None:
            cond_tokens = visual[:, :0]
        elif cond_tokens.ndim == 2:
            cond_tokens = self.cond_proj(cond_tokens[:, None, :])
        else:
            cond_tokens = self.cond_proj(cond_tokens)

        cond_start = 1 + self.N_STORAGE_TOKENS
        readout_start = cond_start + cond_tokens.shape[1]
        patch_start = readout_start + self.num_readout_tokens
        x = jnp.concatenate(
            [
                visual[:, :cond_start],
                cond_tokens,
                self.readout_tokens.value[camera_ids],
                visual[:, cond_start:],
            ],
            axis=1,
        )
        positions = jnp.arange(x.shape[1])
        is_cond = (positions >= cond_start) & (positions < patch_start)
        # Visual tokens cannot attend to conditioning or readouts.
        mask = (is_cond[:, None] | ~is_cond[None, :])[None, None, :, :]
        x = self.forward_blocks(x, rope, mask=mask)
        # Drop storage and conditioning tokens.
        return jnp.concatenate([x[:, :1], x[:, readout_start:]], axis=1)

    def encode_readout_tokens(
        self,
        images: jax.Array,
        conditioning_tokens: jax.Array | None = None,
        camera_ids: int | jax.Array | None = None,
    ) -> jax.Array:
        """Return features of shape (B, num_readout_tokens, embed_dim), optionally conditioned on tokens."""
        return self.encode_tokens(images, conditioning_tokens, camera_ids)[:, 1 : 1 + self.num_readout_tokens]


class DinoVisionBackbone(nnx.Module):
    """Wrapper around DinoVisionTransformer with an optional bf16-cast forward path."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        rngs: nnx.Rngs,
        remat_policy: str | None = None,
    ):
        self.dinov3_model = DinoVisionTransformer(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            rngs=rngs,
            remat_policy=remat_policy,
        )
        self.bfloat16 = False

    def set_bfloat16(self, enabled: bool):
        self.bfloat16 = bool(enabled)
        dtype = jnp.bfloat16 if self.bfloat16 else jnp.float32
        self.dinov3_model.set_attributes(nnx.Any(nnx.Linear, nnx.Conv, LinearKMaskedBias), dtype=dtype)

    def __call__(self, images):
        """Return CLS + patch features, optionally computed in bf16."""
        tokens = self.dinov3_model.encode_image_tokens(images)
        return tokens.astype(jnp.float32) if self.bfloat16 else tokens


class ConditionalDinoVisionBackbone(DinoVisionBackbone):
    """Readout-only bottleneck returning [B, num_readout_tokens, embed_dim] features."""

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        rngs: nnx.Rngs,
        *,
        cond_embed_dim: int | None = None,
        num_readout_tokens: int = 12,
        remat_policy: str | None = None,
        num_cameras: int = 1,
    ):
        self.dinov3_model = ConditionalDinoVisionTransformer(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            rngs=rngs,
            cond_embed_dim=cond_embed_dim,
            num_readout_tokens=num_readout_tokens,
            num_cameras=num_cameras,
            remat_policy=remat_policy,
        )
        self.bfloat16 = False

    def __call__(
        self,
        images: jax.Array,
        conditioning_tokens: jax.Array | None = None,
        camera_ids: int | jax.Array | None = None,
    ) -> jax.Array:
        """Return readout features with optional conditioning of shape (B, D) or (B, T, D)."""
        tokens = self.dinov3_model.encode_readout_tokens(images, conditioning_tokens, camera_ids)
        return tokens.astype(jnp.float32) if self.bfloat16 else tokens
