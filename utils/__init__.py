from typing import Mapping


def recursive_shape_print(input_data, indent: int = 0, step: int = 1, base_name: str = "input"):
    """Utility to traverse a tree-like structure, printing out array shapes or variable types."""
    print(" " * indent + f"{base_name}:", end="")

    if hasattr(input_data, "shape"):
        print(f" {input_data.shape}")
        return
    elif isinstance(input_data, Mapping):
        print()
        for k, v in input_data.items():
            recursive_shape_print(v, indent=indent + step, step=step, base_name=str(k))
    elif isinstance(input_data, str):
        print(f" {input_data}")
    else:
        print(f" {type(input_data).__name__}")


def make_broadcastable(source, target_shape):
    """Append trailing singleton dimensions to the array to make it broadcastable to the given shape (standard
    broadcasting handles different *leading* dimensions).

    For example, if the source array is of shape (bsz,) and target_shape is (bsz, 3, 11, 11), this function will return
    the source array with shape (bsz, 1, 1, 1). Each leading dimension of the source must either match the corresponding
    dimension of target_shape or be a singleton (1), so that standard broadcasting can expand it.

    Args:
        source: Array to be broadcasted.
        target_shape: Target shape.

    Returns:
        The source array with added singleton dimensions.
    """
    dims_to_add = len(target_shape) - len(source.shape)
    if dims_to_add == 0:
        return source

    assert dims_to_add > 0, "Source has more dimensions that the target shape!"
    assert all(s == t or s == 1 for s, t in zip(source.shape, target_shape)), (
        "Source dimensions must match the leading target dimensions or be singletons!"
    )
    return source.reshape(*source.shape, *([1] * dims_to_add))
