"""Convert Meta or Hugging Face DINOv3 ViT-B/16 weights to stacked NNX tensors."""

import argparse
import pickle
from collections.abc import Mapping
from pathlib import Path

import einops
import numpy as np
import torch
from flax import nnx

from networks.dino import DinoVisionTransformer
from utils.train_state import Constant


def _huggingface_to_meta(tensors: dict[str, np.ndarray], depth: int) -> dict[str, np.ndarray]:
    """Reassemble Transformers' split QKV tensors in Meta's naming convention."""
    remaining = tensors.copy()
    result = {}

    def move(source, target):
        result[target] = remaining.pop(source)

    move("embeddings.cls_token", "cls_token")
    move("embeddings.register_tokens", "storage_tokens")
    result["mask_token"] = einops.rearrange(remaining.pop("embeddings.mask_token"), "1 1 d -> 1 d")
    for suffix in ("weight", "bias"):
        move(f"embeddings.patch_embeddings.{suffix}", f"patch_embed.proj.{suffix}")
        move(f"norm.{suffix}", f"norm.{suffix}")
    layer_prefix = next(
        prefix for prefix in ("layer", "encoder.layer", "model.layer") if f"{prefix}.0.norm1.weight" in remaining
    )
    for index in range(depth):
        source = f"{layer_prefix}.{index}"
        target = f"blocks.{index}"
        for layer in ("norm1", "norm2"):
            for suffix in ("weight", "bias"):
                move(f"{source}.{layer}.{suffix}", f"{target}.{layer}.{suffix}")
        for number in (1, 2):
            move(f"{source}.layer_scale{number}.lambda1", f"{target}.ls{number}.gamma")
        for hf_layer, meta_layer in (
            ("attention.o_proj", "attn.proj"),
            ("mlp.up_proj", "mlp.fc1"),
            ("mlp.down_proj", "mlp.fc2"),
        ):
            for suffix in ("weight", "bias"):
                move(f"{source}.{hf_layer}.{suffix}", f"{target}.{meta_layer}.{suffix}")
        weights = [remaining.pop(f"{source}.attention.{qkv}_proj.weight") for qkv in ("q", "k", "v")]
        result[f"{target}.attn.qkv.weight"] = np.concatenate(weights, axis=0)
        query_bias = remaining.pop(f"{source}.attention.q_proj.bias")
        value_bias = remaining.pop(f"{source}.attention.v_proj.bias")
        # The official HF ViT-B/16 export omits K bias, which Meta masks to zero.
        result[f"{target}.attn.qkv.bias"] = np.concatenate([query_bias, np.zeros_like(query_bias), value_bias])
    if remaining:
        raise ValueError(f"Unexpected Hugging Face tensors: {sorted(remaining)}")
    return result


def convert_dino_state_dict(state_dict: Mapping, model: nnx.Module) -> nnx.State:
    """Transpose and stack every parameter and persistent buffer for a transformer."""
    tensors = {}
    for name, tensor in state_dict.items():
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().cpu().float().numpy()
        tensors[name] = np.asarray(tensor, dtype=np.float32)
    is_huggingface = "embeddings.cls_token" in tensors
    if is_huggingface:
        tensors = _huggingface_to_meta(tensors, model.depth)

    consumed = set()
    converted = {}
    target_state = nnx.state(model, nnx.Any(nnx.Param, Constant))
    for path, variable in target_state.flat_state().items():
        leaf = path[-1]
        source_leaf = "weight" if leaf in ("kernel", "scale") else leaf
        if path[0] == "blocks":
            names = [".".join(("blocks", str(index), *path[1:-1], source_leaf)) for index in range(model.depth)]
        else:
            names = [".".join((*path[:-1], source_leaf))]
        values = []
        for name in names:
            if name in tensors:
                value = tensors[name]
                consumed.add(name)
            elif is_huggingface and leaf == "bias_mask":
                dim = variable.value.shape[-1] // 3
                value = np.concatenate([np.ones(dim), np.zeros(dim), np.ones(dim)]).astype(np.float32)
            elif is_huggingface and path == ("rope_embed", "periods"):
                # The HF export does not persist its RoPE frequencies (base=100).
                count = variable.value.shape[0]
                value = (100 ** (torch.arange(count, dtype=torch.float32) / count)).numpy()
            else:
                raise ValueError(f"Missing source tensor: {name}")
            if leaf == "kernel":
                pattern = "o i h w -> h w i o" if path[0] == "patch_embed" else "o i -> i o"
                value = einops.rearrange(value, pattern)
            values.append(value)
        value = np.stack(values) if path[0] == "blocks" else values[0]
        if value.shape != variable.value.shape:
            raise ValueError(f"{'/'.join(path)}: expected {variable.value.shape}, got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite tensor: {'/'.join(path)}")
        converted["/".join(path)] = value
    if unexpected := tensors.keys() - consumed:
        raise ValueError(f"Unexpected source tensors: {sorted(unexpected)}")
    for path, variable in target_state.flat_state().items():
        variable.value = converted["/".join(path)]
    return target_state


def main():
    """Write a strict, complete backbone checkpoint without initializing its weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Meta .pth or official HF model.safetensors")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/dinov3_vitb16_nnx.pkl"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.input.suffix == ".safetensors":
        from safetensors.numpy import load_file

        state_dict = load_file(args.input)
    else:
        state_dict = torch.load(args.input, map_location="cpu", weights_only=True)
        state_dict = state_dict.get("model", state_dict)
    model = nnx.eval_shape(lambda: DinoVisionTransformer(768, 12, 12, nnx.Rngs(params=0, training=1)))
    converted = convert_dino_state_dict(state_dict, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as checkpoint:
        pickle.dump({"state": converted}, checkpoint, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(converted.flat_state())} tensors to {args.output}")


if __name__ == "__main__":
    main()
