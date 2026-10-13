import dataclasses
import functools
import inspect
import math
import re
from functools import partial
from typing import Any, Callable, ParamSpec, TypeVar

import flax
import jax
import jax.numpy as jnp
from flax import nnx

P = ParamSpec("P")
R = TypeVar("R")
nonpytree_field = partial(flax.struct.field, pytree_node=False)


class Constant(nnx.Variable):
    """Variable type to store constants."""

    pass


class FrozenState(nnx.Variable):
    """Variable type to safely store non-trainable reference weights."""

    pass


def count_params(state: nnx.State):
    return sum(math.prod(x.shape) if hasattr(x, "shape") else 1 for x in jax.tree_util.tree_leaves(state))


def state_map(state: nnx.State, filter: nnx.filterlib.Filter, fn: Callable[[Any], Any]) -> nnx.State:
    """Apply a function to the leaves of the state that match the filter."""
    filtered_keys = set(state.filter(filter).flat_state())
    return state.map(lambda k, v: fn(v) if k in filtered_keys else v)


def cast_module_to(module: nnx.Module, dtype: jnp.dtype, filter: nnx.filterlib.Filter = nnx.Param):
    graphdef, state = nnx.split(module)
    cast = lambda p: p.replace(p.value.astype(dtype)) if p.value is not None else p  # Handle None-valued params.
    state = state_map(state, filter, cast)
    return nnx.merge(graphdef, state)


def set_module_compute_dtype(module: nnx.Module, dtype: jnp.dtype) -> nnx.Module:
    """Set standard NNX layers to a compute dtype without casting parameters."""
    compute_dtype = jnp.dtype(dtype)
    compute_layers = (
        nnx.Conv,
        nnx.LayerNorm,
        nnx.Linear,
        nnx.MultiHeadAttention,
        nnx.RMSNorm,
    )
    for _, node in nnx.iter_graph(module):
        if isinstance(node, compute_layers):
            node.dtype = compute_dtype
    return module


def clone(module: nnx.Module):
    """Standard nnx.clone keeps the same buffer IDs, which leads to issues with donating buffers. This drop-in
    replacement forces a full copy of the state to ensure different IDs."""
    graphdef, state = nnx.split(module)
    state_copy = jax.tree_util.tree_map(jnp.copy, state)
    return nnx.merge(graphdef, state_copy)


def freeze(module: nnx.Module):
    """Freeze the module state but still allow gradients to be computed through, unlike jax.lax.stop_gradient."""
    graphdef, state = nnx.split(module)
    return nnx.merge(graphdef, jax.lax.stop_gradient(state))


def module_jit(meth: Callable[P, R], *jit_args, **jit_kwargs) -> Callable[P, R]:
    """From https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/shared/nnx_utils.py.

    Similar to our TrainState, it splits off the static nnx.GraphDef once when applied to a function to avoid the
    nnx.jit graph traversal overhead. Important: it also maintains the frozen state from when it was called via closure
    and passes that same state to the jitted function with every call, and as such is *only for inference*.
    """
    if not (inspect.ismethod(meth) and isinstance(meth.__self__, nnx.Module)):
        raise ValueError("module_jit must only be used on bound methods of nnx.Modules.")

    graphdef, state = nnx.split(meth.__self__)

    def fun(state: nnx.State, *args: P.args, **kwargs: P.kwargs) -> R:
        module = nnx.merge(graphdef, state)
        return meth.__func__(module, *args, **kwargs)

    jitted_fn = jax.jit(fun, *jit_args, **jit_kwargs)

    @functools.wraps(meth)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return jitted_fn(state, *args, **kwargs)

    return wrapper


@dataclasses.dataclass(frozen=True)
class PathRegex:
    """NNX Filter that matches paths using a regex.

    By default, paths are joined with a `/` separator. This can be overridden by setting the `sep` argument.
    """

    pattern: str | re.Pattern
    sep: str = "/"

    def __post_init__(self):
        if not isinstance(self.pattern, re.Pattern):
            object.__setattr__(self, "pattern", re.compile(self.pattern))

    def __call__(self, path: nnx.filterlib.PathParts, x: Any) -> bool:
        joined_path = self.sep.join(str(x) for x in path)
        assert isinstance(self.pattern, re.Pattern)
        return self.pattern.fullmatch(joined_path) is not None


def merge_params(loaded_params, params, *, missing_regex: str):
    """Merges the loaded parameters with the reference parameters. Modifies the LAP-VLA implementation to handle
    integer path components (e.g., in nnx.Sequential containers) and ensures shapes match as well.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for all missing keys that should be merged from the reference parameters.

    Returns:
        A new dictionary with the merged parameters.
    """
    # Flatten with tuple keys so we preserve int components for unflatten.
    flat_ref_t = flax.traverse_util.flatten_dict(params)
    flat_loaded_t = flax.traverse_util.flatten_dict(loaded_params)

    def cast_join(k):
        """Helper to join non-string path components."""
        return "/".join(str(p) for p in k)

    ref_by_str = {cast_join(k): (k, v) for k, v in flat_ref_t.items()}
    loaded_by_str = {cast_join(k): v for k, v in flat_loaded_t.items()}

    result = {}
    unmatched = []

    def match_array(value, reference):
        """Check and cast array leaves, including constants containing tuples of arrays."""
        if value.shape != reference.shape:
            raise ValueError(f"{ks}: expected shape {reference.shape}, got {value.shape}")
        return value.astype(reference.dtype) if value.dtype != reference.dtype else value

    for ks, v in loaded_by_str.items():
        if ks in ref_by_str:
            orig_k, ref_v = ref_by_str[ks]
            result[orig_k] = jax.tree.map(match_array, v, ref_v)
        else:
            unmatched.append(ks)
    if unmatched:
        print(f"Model missing the following loaded weights: {unmatched}")

    pattern = re.compile(missing_regex)
    missing = []
    for ks, (orig_k, ref_v) in ref_by_str.items():
        if orig_k not in result:
            if pattern.fullmatch(ks):
                result[orig_k] = ref_v
            else:
                missing.append(ks)
    if missing:
        raise ValueError(f"Loaded checkpoint missing required model weights: {missing}")

    return flax.traverse_util.unflatten_dict(result)


def load_pretrained_params(model: nnx.Module, state, *, missing_regex: str = "") -> None:
    """Load parameters and persistent constants, retaining only explicitly allowed missing weights."""
    weight_filter = nnx.Any(nnx.Param, Constant)
    reference = nnx.state(model, weight_filter)
    if isinstance(state, nnx.State):
        state = state.filter(weight_filter).to_pure_dict()
    merged = merge_params(state, reference.to_pure_dict(), missing_regex=missing_regex)
    reference.replace_by_pure_dict(merged)
    nnx.update(model, reference)
