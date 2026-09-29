import jax
import jax.numpy as jnp

from utils import make_broadcastable


def masked_mean(x: jax.Array, mask: jax.Array):
    """Mean of x over elements selected by mask. The mask broadcasts over x's trailing dimensions."""
    mask = jnp.broadcast_to(make_broadcastable(mask, x.shape), x.shape)
    return (x * mask).sum() / jnp.maximum(mask.sum(), 1.0)


def masked_mse(x: jax.Array, y: jax.Array, mask: jax.Array):
    """Masked mean-squared error."""
    return masked_mean((x - y) ** 2, mask)
