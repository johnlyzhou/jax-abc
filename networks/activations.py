"""Activation layers with stable mixed-precision computation."""

import jax
import jax.numpy as jnp
from flax import nnx


class GELU(nnx.Module):
    """Compute GELU in at least FP32, then restore the input dtype."""

    def __init__(self, approximate: bool = True):
        self.approximate = approximate

    def __call__(self, x):
        dtype = x.dtype
        x = x.astype(jnp.promote_types(dtype, jnp.float32))
        return jax.nn.gelu(x, approximate=self.approximate).astype(dtype)
