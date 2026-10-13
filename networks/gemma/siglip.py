"""An NNX version of the SigLIP vision encoder that maintains Linen naming conventions for checkpoint compatibility."""

from collections.abc import Sequence

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from networks.gemma.config import SigLIPVisionModelConfig


def posemb_sincos_2d(h, w, width, temperature=10_000.0, dtype=jnp.float32):
    """Follows the MoCo v3 logic."""
    y, x = jnp.mgrid[:h, :w]

    assert width % 4 == 0, "Width must be mult of 4 for sincos posemb"
    omega = jnp.arange(width // 4) / (width // 4 - 1)
    omega = 1.0 / (temperature**omega)
    y = jnp.einsum("m,d->md", y.flatten(), omega)
    x = jnp.einsum("m,d->md", x.flatten(), omega)
    pe = jnp.concatenate([jnp.sin(x), jnp.cos(x), jnp.sin(y), jnp.cos(y)], axis=1)
    return jnp.asarray(pe, dtype)[None, :, :]


class MlpBlock(nnx.Module):
    """Transformer MLP / feed-forward block."""

    inits = {
        "kernel_init": nnx.initializers.xavier_uniform(),
        "bias_init": nnx.initializers.normal(stddev=1e-6),
    }

    def __init__(
        self,
        in_dim: int,
        rngs: nnx.Rngs,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        dtype_mm: str = "float32",
    ):
        hidden_dim = mlp_dim or in_dim * 4
        self.Dense_0 = nnx.Linear(in_dim, hidden_dim, rngs=rngs, dtype=dtype_mm, **self.inits)
        self.Dropout_0 = nnx.Dropout(dropout, rngs=rngs)
        self.Dense_1 = nnx.Linear(hidden_dim, in_dim, rngs=rngs, dtype=dtype_mm, **self.inits)

    def __call__(self, x):
        """Applies Transformer MlpBlock module."""
        x = self.Dense_0(x)
        x = nnx.gelu(x)
        x = self.Dropout_0(x)
        x = self.Dense_1(x)
        return x


class Encoder1DBlock(nnx.Module):
    def __init__(
        self,
        in_dim: int,
        rngs: nnx.Rngs,
        mlp_dim: int | None = None,
        num_heads: int = 12,
        dropout: float = 0.0,
        dtype_mm: str = "float32",
        layer_norm_eps: float = 1e-6,
    ):
        assert in_dim % num_heads == 0
        self.LayerNorm_0 = nnx.LayerNorm(num_features=in_dim, rngs=rngs, dtype=dtype_mm, epsilon=layer_norm_eps)
        self.MultiHeadDotProductAttention_0 = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=in_dim,
            rngs=rngs,
            kernel_init=nnx.initializers.xavier_uniform(),
            dtype=dtype_mm,
            decode=False,
        )
        self.Dropout_0 = nnx.Dropout(dropout, rngs=rngs)
        self.LayerNorm_1 = nnx.LayerNorm(num_features=in_dim, rngs=rngs, dtype=dtype_mm, epsilon=layer_norm_eps)
        self.MlpBlock_0 = MlpBlock(
            in_dim=in_dim,
            rngs=rngs,
            mlp_dim=mlp_dim,
            dropout=dropout,
            dtype_mm=dtype_mm,
        )
        self.Dropout_1 = nnx.Dropout(dropout, rngs=rngs)

    def __call__(self, x):
        out = {}
        y = self.LayerNorm_0(x)
        y = out["sa"] = self.MultiHeadDotProductAttention_0(y, y)
        y = self.Dropout_0(y)
        x = out["+sa"] = x + y

        y = self.LayerNorm_1(x)
        y = out["mlp"] = self.MlpBlock_0(y)
        y = self.Dropout_1(y)
        x = out["+mlp"] = x + y
        return x, out


class Encoder(nnx.Module):
    def __init__(
        self,
        in_dim: int,
        depth: int,
        rngs: nnx.Rngs,
        mlp_dim: int | None = None,
        num_heads: int = 12,
        dropout: float = 0.0,
        scan: bool = False,
        remat_policy: str | None = "nothing_saveable",
        dtype_mm: str = "float32",
        layer_norm_eps: float = 1e-6,
    ):
        self.scan = scan
        self.depth = depth
        self.remat_policy = remat_policy

        if scan:

            @nnx.split_rngs(splits=depth)
            @nnx.vmap(in_axes=(0,), out_axes=0)
            def create_stacked_block(rngs: nnx.Rngs):
                return Encoder1DBlock(
                    in_dim=in_dim,
                    rngs=rngs,
                    dtype_mm=dtype_mm,
                    mlp_dim=mlp_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    layer_norm_eps=layer_norm_eps,
                )

            self.encoderblock = create_stacked_block(rngs=rngs)
        else:
            for lyr in range(depth):
                block_cur = Encoder1DBlock(
                    in_dim=in_dim,
                    rngs=rngs,
                    dtype_mm=dtype_mm,
                    layer_norm_eps=layer_norm_eps,
                    mlp_dim=mlp_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                setattr(self, f"encoderblock_{lyr}", block_cur)

        self.encoder_norm = nnx.LayerNorm(num_features=in_dim, rngs=rngs, dtype=dtype_mm, epsilon=layer_norm_eps)

    def __call__(self, x):
        out = {}
        if self.scan:
            graphdef, params, rng_state, other = nnx.split(self.encoderblock, nnx.Param, nnx.RngState, ...)

            def scan_fn(carry, block_state):
                """Take a per-block slice of the stacked block weights, reconstruct the block, carry out the
                computation, and then re-split to pass along any mutated non-Param states. RngState is
                broadcast (not stacked) since vmap doesn't lift Dropout's scalar count/key."""
                x, rng_state = carry
                param_slice, other_slice = block_state
                block = nnx.merge(graphdef, param_slice, rng_state, other_slice)
                x, block_out = block(x)
                _, new_rng_state, new_other_slice = nnx.state(block, nnx.Param, nnx.RngState, ...)
                return (x, new_rng_state), (block_out, new_other_slice)

            if self.remat_policy is not None:
                policy = getattr(jax.checkpoint_policies, self.remat_policy)
                scan_fn = jax.checkpoint(scan_fn, policy=policy, prevent_cse=False)

            init_carry = (x, rng_state)
            (x, rng_state), (scan_out, other_state) = jax.lax.scan(
                scan_fn, init_carry, (params, other), length=self.depth
            )
            nnx.update(self.encoderblock, rng_state, other_state)

            for layer in range(self.depth):
                out[f"block{layer:02d}"] = jax.tree.map(lambda o, layer=layer: o[layer], scan_out)
        else:
            for layer in range(self.depth):
                block_cur = getattr(self, f"encoderblock_{layer}")
                x, out[f"block{layer:02d}"] = block_cur(x)
            out["pre_ln"] = x

        return self.encoder_norm(x), out


class MAPHead(nnx.Module):
    def __init__(
        self,
        in_dim: int,
        rngs: nnx.Rngs,
        mlp_dim: int | None = None,
        num_heads: int = 12,
        dtype_mm: str = "float32",
    ):
        self.probe = nnx.Param(nnx.initializers.xavier_uniform()(rngs.params(), (1, 1, in_dim)))
        self.MultiHeadDotProductAttention_0 = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=in_dim,
            rngs=rngs,
            dtype=dtype_mm,
            kernel_init=nnx.initializers.xavier_uniform(),
            decode=False,
        )
        self.LayerNorm_0 = nnx.LayerNorm(num_features=in_dim, dtype=dtype_mm, rngs=rngs)
        self.MlpBlock_0 = MlpBlock(
            in_dim=in_dim,
            mlp_dim=mlp_dim,
            rngs=rngs,
            dtype_mm=dtype_mm,
        )

    def __call__(self, x):
        n, _, d = x.shape
        probe = jnp.broadcast_to(self.probe.value, (n, 1, d))
        x = self.MultiHeadDotProductAttention_0(probe, x)
        y = self.LayerNorm_0(x)
        x = x + self.MlpBlock_0(y)
        return x[:, 0]


class _Module(nnx.Module):
    def __init__(
        self,
        in_shape: tuple[int, int, int],
        rngs: nnx.Rngs,
        num_classes: int | None = None,
        patch_size: Sequence[int] = (16, 16),
        width: int = 768,
        depth: int = 12,
        mlp_dim: int | None = None,
        num_heads: int = 12,
        posemb: str = "learn",
        rep_size: int | bool = False,
        dropout: float = 0.0,
        pool_type: str = "gap",  # ('gap', 'map', 'tok')
        head_zeroinit: bool = True,
        scan: bool = False,
        remat_policy: str | None = "nothing_saveable",
        dtype_mm: str = "float32",
        embedding_use_bias: bool = True,
        layer_norm_eps: float = 1e-6,
    ):
        h, w, c = in_shape
        h_patches = h // patch_size[0]
        w_patches = w // patch_size[1]
        self.width = width
        self.dtype_mm = dtype_mm
        self.posemb = posemb
        self.pool_type = pool_type
        self.num_classes = num_classes

        self.embedding = nnx.Conv(
            in_features=c,
            out_features=width,
            kernel_size=patch_size,
            strides=patch_size,
            padding="VALID",
            dtype=jnp.float32,
            use_bias=embedding_use_bias,
            rngs=rngs,
        )

        if posemb == "learn":
            self.pos_embedding = nnx.Param(
                nnx.initializers.normal(stddev=1 / np.sqrt(width))(
                    rngs.params(),
                    (1, h_patches * w_patches, width),
                    dtype=jnp.float32,
                )
            )
        elif posemb == "sincos2d":
            pass
        else:
            raise ValueError(f"Unknown posemb: {posemb}.")

        if pool_type == "tok":
            self.cls = nnx.Param(nnx.initializers.zeros(rngs.params(), (1, 1, width)))

        self.Dropout_0 = nnx.Dropout(dropout, rngs=rngs)
        self.Transformer = Encoder(
            in_dim=width,
            depth=depth,
            rngs=rngs,
            mlp_dim=mlp_dim,
            num_heads=num_heads,
            dropout=dropout,
            scan=scan,
            remat_policy=remat_policy,
            dtype_mm=dtype_mm,
            layer_norm_eps=layer_norm_eps,
        )

        if pool_type == "map":
            self.MAPHead_0 = MAPHead(
                in_dim=width,
                rngs=rngs,
                mlp_dim=mlp_dim,
                num_heads=num_heads,
                dtype_mm=dtype_mm,
            )

        self.rep_size = rep_size
        if rep_size:
            rep_dim = width if rep_size is True else rep_size
            self.pre_logits = nnx.Linear(in_features=width, out_features=rep_dim, dtype=dtype_mm, rngs=rngs)
            head_in_dim = rep_dim
        else:
            head_in_dim = width

        if num_classes:
            kw = {"kernel_init": nnx.initializers.zeros} if head_zeroinit else {}
            self.head = nnx.Linear(in_features=head_in_dim, out_features=num_classes, dtype=dtype_mm, rngs=rngs, **kw)

    def __call__(self, image):
        out = {}

        image = jnp.asarray(image, jnp.float32)
        x = out["stem"] = self.embedding(image)
        n, h, w, c = x.shape
        x = jnp.reshape(x, (n, h * w, c))

        # Add posemb before adding extra token.
        if self.posemb == "learn":
            posemb = self.pos_embedding.value
        else:
            posemb = posemb_sincos_2d(h, w, self.width, dtype=jnp.float32)
        x = out["with_posemb"] = x + posemb

        if self.pool_type == "tok":
            x = jnp.concatenate([jnp.tile(self.cls.value, [n, 1, 1]), x], axis=1)

        n, _, c = x.shape
        x = self.Dropout_0(x)

        x = x.astype(self.dtype_mm)

        x, out["encoder"] = self.Transformer(x)
        encoded = out["encoded"] = x

        if self.pool_type == "map":
            x = out["head_input"] = self.MAPHead_0(x)
        elif self.pool_type == "gap":
            x = out["head_input"] = jnp.mean(x, axis=1)
        elif self.pool_type == "0":
            x = out["head_input"] = x[:, 0]
        elif self.pool_type == "tok":
            x = out["head_input"] = x[:, 0]
            encoded = encoded[:, 1:]
        elif self.pool_type == "none":
            pass
        else:
            raise ValueError(f"Unknown pool_type: {self.pool_type}.")

        x_2d = jnp.reshape(encoded, (n, h, w, -1))

        if self.rep_size:
            x_2d = nnx.tanh(self.pre_logits(x_2d))
            x = nnx.tanh(self.pre_logits(x))

        out["pre_logits_2d"] = x_2d
        out["pre_logits"] = x

        if self.num_classes:
            x_2d = out["logits_2d"] = self.head(x_2d)
            x = out["logits"] = self.head(x)

        return x, out


def Module(
    in_shape: tuple[int, int, int],
    rngs: nnx.Rngs,
    num_classes: int | None = None,
    *,
    variant: str = None,
    **kw,
):
    """Factory function."""
    return _Module(in_shape, rngs, num_classes, **{**decode_variant(variant), **kw})


class AveragePool2D(nnx.Module):
    """ABC's spatial pooling adapter for a flattened square grid of visual tokens."""

    def __init__(self, image_size: int, conv2d_patch_size: int, encoding_sequence_length: int):
        self.patches_per_dim = image_size // conv2d_patch_size
        self.output_grid_dim = int(encoding_sequence_length**0.5)

        # Compute kernel size and stride dynamically, otherwise fall back to default values.
        if self.patches_per_dim % self.output_grid_dim == 0:
            self.kernel_size = self.patches_per_dim // self.output_grid_dim
            self.stride = self.kernel_size
        else:
            self.kernel_size = 4
            self.stride = 4

    def __call__(self, x):
        B, T, C = x.shape
        width = int(T**0.5)
        if width * width != T:
            raise ValueError(f"Sequence length {T} cannot be reshaped to a square image.")

        if self.kernel_size == 1:
            return x
        x = einops.rearrange(x, "b (h w) c -> b h w c", w=width)
        x = nnx.avg_pool(x, window_shape=(self.kernel_size, self.kernel_size), strides=(self.stride, self.stride))
        x = einops.rearrange(x, "b h w c -> b (h w) c")
        return x


class SigLIPVisionModel(nnx.Module):
    """Wrapper combining the SigLIP encoder with the AveragePool2D adapter."""

    def __init__(
        self,
        config: SigLIPVisionModelConfig,
        rngs: nnx.Rngs,
        dtype_mm: str = "float32",
        remat_policy: str | None = "nothing_saveable",
    ):
        """Initialize the encoder and pooling from the vision configuration."""
        self.encoder = Module(
            (config.image_size, config.image_size, config.input_channels),
            rngs=rngs,
            width=config.embedding_dim,
            depth=config.num_hidden_layers,
            mlp_dim=config.intermediate_size,
            num_heads=config.num_attention_heads,
            patch_size=(config.conv2d_patch_size, config.conv2d_patch_size),
            embedding_use_bias=config.embedding_use_bias,
            layer_norm_eps=config.layer_norm_eps,
            pool_type="none",
            scan=True,
            remat_policy=remat_policy,
            dtype_mm=dtype_mm,
        )
        self.avg_pool = AveragePool2D(config.image_size, config.conv2d_patch_size, config.encoding_sequence_length)

    def __call__(self, images):
        """Encode images of shape (B, H, W, C) into pooled visual tokens."""
        encoded, _ = self.encoder(images)
        return self.avg_pool(encoded)


def decode_variant(variant):
    """Converts a string like "B" or "B/32" into a params dict."""
    if variant is None:
        return {}

    v, patch = variant, {}
    if "/" in variant:
        v, patch = variant.split("/")
        patch = {"patch_size": (int(patch), int(patch))}

    return {
        # Reference: Table 2 of https://arxiv.org/abs/2106.04560.
        "width": {
            "mu": 32,
            "Ti": 192,
            "S": 384,
            "M": 512,
            "B": 768,
            "L": 1024,
            "So400m": 1152,
            "H": 1280,
            "g": 1408,
            "g-opt": 1536,
            "G": 1664,
            "G-opt": 1536,
            "e": 1792,
        }[v],
        "depth": {
            "mu": 1,
            "Ti": 12,
            "S": 12,
            "M": 12,
            "B": 12,
            "L": 24,
            "So400m": 27,
            "H": 32,
            "g": 40,
            "g-opt": 40,
            "G": 48,
            "G-opt": 48,
            "e": 56,
        }[v],
        "mlp_dim": {
            "mu": 128,
            "Ti": 768,
            "S": 1536,
            "M": 2048,
            "B": 3072,
            "L": 4096,
            "So400m": 4304,
            "H": 5120,
            "g": 6144,
            "g-opt": 6144,
            "G": 8192,
            "G-opt": 8192,
            "e": 15360,
        }[v],
        "num_heads": {
            "mu": 2,
            "Ti": 3,
            "S": 6,
            "M": 8,
            "B": 12,
            "L": 16,
            "So400m": 16,
            "H": 16,
            "g": 16,
            "g-opt": 16,
            "G": 16,
            "G-opt": 16,
            "e": 16,
        }[v],
        **patch,
    }
