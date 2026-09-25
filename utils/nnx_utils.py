"""Small NNX helpers retained from jaxrl."""

import math
from functools import partial

import flax
import jax
from flax import nnx

nonpytree_field = partial(flax.struct.field, pytree_node=False)


def count_params(state: nnx.State):
    """Count scalar entries in a parameter state."""
    return sum(math.prod(x.shape) if hasattr(x, "shape") else 1 for x in jax.tree_util.tree_leaves(state))
