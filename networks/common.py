"""Shared activation and adaptive normalization primitives."""

from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx

NonAffineLayerNorm = partial(nnx.LayerNorm, use_bias=False, use_scale=False)


def gate_residual(gate: jax.Array, residual: jax.Array) -> jax.Array:
    """Gate a residual of shape (B, T, H) using a gate of shape (B, H) or (B, T, H)."""
    if gate.ndim == 2:
        gate = gate[:, None]
    return gate * residual


class GELU(nnx.Module):
    """Compute GELU in at least FP32, then restore the input dtype."""

    def __init__(self, approximate: bool = True) -> None:
        """Select the tanh approximation or exact GELU."""
        self.approximate = approximate

    def __call__(self, x: jax.Array) -> jax.Array:
        """Apply GELU while preserving the input shape and dtype."""
        dtype = x.dtype
        x = x.astype(jnp.promote_types(dtype, jnp.float32))
        return jax.nn.gelu(x, approximate=self.approximate).astype(dtype)


class AdaLN(nnx.LayerNorm):
    """Helper module to apply adaptive LayerNorm with provided scale and shift."""

    def __init__(self, num_features: int, rngs: nnx.Rngs):
        super().__init__(num_features, use_bias=False, use_scale=False, rngs=rngs)

    def __call__(self, x, shift, scale):
        x = super().__call__(x)
        if shift.ndim == 2:
            shift = shift[:, None]
            scale = scale[:, None]
        return x * (1 + scale) + shift
