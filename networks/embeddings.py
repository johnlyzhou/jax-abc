import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


def get_1d_sincos_pos_embed(embed_dim, length):
    """Compute with numpy and cast to jax.numpy later on, following ABC conventions."""
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", np.arange(length, dtype=np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def diffusion_fourier_features(timesteps: jax.Array, embed_dim: int, max_period: float = 10_000.0) -> jax.Array:
    """Encode timesteps with the DiT frequency convention and cosine-first ordering."""
    assert embed_dim % 2 == 0, "Embedding dimension must be even."
    half_dim = embed_dim // 2

    frequencies = jnp.exp(-math.log(max_period) * jnp.arange(half_dim, dtype=jnp.float32) / half_dim)
    phases = timesteps.astype(jnp.float32)[..., None] * frequencies
    return jnp.concatenate([jnp.cos(phases), jnp.sin(phases)], axis=-1)


class TimestepEmbedder(nnx.Module):
    """Fourier features followed by a learnable two-layer MLP."""

    def __init__(
        self,
        hidden_size: int,
        rngs: nnx.Rngs,
        frequency_embedding_size: int = 256,
        max_period: float = 10_000.0,
        kernel_init: Callable = nnx.initializers.lecun_normal(),
    ):
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period
        self.mlp = nnx.Sequential(
            nnx.Linear(frequency_embedding_size, hidden_size, rngs=rngs, kernel_init=kernel_init),
            nnx.silu,
            nnx.Linear(hidden_size, hidden_size, rngs=rngs, kernel_init=kernel_init),
        )

    def __call__(self, t: jax.Array) -> jax.Array:
        """Embed timesteps while preserving all leading dimensions."""
        features = diffusion_fourier_features(t, self.frequency_embedding_size, self.max_period)
        return self.mlp(features)
