"""Convert OpenAI CLIP text weights from TorchScript or a state dict to stacked NNX tensors."""

import argparse
import pickle
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from flax import nnx

from networks.clip import CLIPTextTower
from utils.train_state import Constant


def clip_text_config(state_dict: Mapping) -> dict:
    """Infer the standard OpenAI CLIP text architecture from its weights."""
    width = state_dict["ln_final.weight"].shape[0]
    return dict(
        vocab_size=state_dict["token_embedding.weight"].shape[0],
        context_length=state_dict["positional_embedding"].shape[0],
        width=width,
        layers=len({name.split(".")[2] for name in state_dict if name.startswith("transformer.resblocks.")}),
        heads=width // 64,
        embed_dim=state_dict["text_projection"].shape[1],
    )


def convert_clip_state_dict(state_dict: Mapping, model: CLIPTextTower) -> nnx.State:
    """Split QKV projections, transpose linear weights, and stack every text block."""
    # Full CLIP checkpoints also contain an unused vision tower and logit scale.
    tensors = {}
    for name, tensor in state_dict.items():
        if name.startswith("visual.") or name in ("logit_scale", "input_resolution", "context_length", "vocab_size"):
            continue
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().cpu().float().numpy()
        tensors[name] = np.asarray(tensor, dtype=np.float32)

    consumed = set()

    def take(name, expected_shape=None):
        if name not in tensors:
            raise ValueError(f"Missing source tensor: {name}")
        consumed.add(name)
        value = tensors[name]
        if expected_shape is not None and value.shape != expected_shape:
            raise ValueError(f"{name}: expected {expected_shape}, got {value.shape}")
        return value

    target = nnx.state(model, nnx.Any(nnx.Param, Constant))
    width = model.token_embedding.embedding.value.shape[1]
    for path, variable in target.flat_state().items():
        shape = variable.value.shape
        leaf = path[-1]
        if path == ("blocks", "mask"):
            # The causal mask is a nonpersistent buffer in the PyTorch model.
            value = np.broadcast_to(np.tril(np.ones(shape[-2:], dtype=bool)), shape).copy()
        elif path[0] == "blocks":
            values = []
            source_leaf = "weight" if leaf in ("kernel", "scale") else leaf
            for index in range(model.layers):
                prefix = f"transformer.resblocks.{index}"
                if path[1] == "attn":
                    projection = path[2]
                    if projection in ("query", "key", "value"):
                        packed_shape = (3 * width, width) if leaf == "kernel" else (3 * width,)
                        packed = take(f"{prefix}.attn.in_proj_{source_leaf}", packed_shape)
                        item = np.split(packed, 3, axis=0)[("query", "key", "value").index(projection)]
                    else:
                        out_shape = (width, width) if leaf == "kernel" else (width,)
                        item = take(f"{prefix}.attn.out_proj.{source_leaf}", out_shape)
                    if leaf == "kernel":
                        item = item.T
                    item = item.reshape(shape[1:])
                else:
                    if path[1] == "mlp":
                        layer = {0: "c_fc", 2: "c_proj"}[path[3]]
                        name = f"{prefix}.mlp.{layer}.{source_leaf}"
                    else:
                        name = f"{prefix}.{path[1]}.{source_leaf}"
                    item = take(name)
                    if leaf == "kernel":
                        item = item.T
                values.append(item)
            value = np.stack(values)
        else:
            names = {
                ("token_embedding", "embedding"): "token_embedding.weight",
                ("ln_final", "scale"): "ln_final.weight",
                ("ln_final", "bias"): "ln_final.bias",
                ("positional_embedding",): "positional_embedding",
                ("text_projection",): "text_projection",
            }
            value = take(names[path])
        if value.shape != shape:
            raise ValueError(f"{path}: expected {shape}, got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite tensor: {path}")
        variable.value = value
    if unexpected := tensors.keys() - consumed:
        raise ValueError(f"Unexpected source tensors: {sorted(unexpected)}")
    return target


def main():
    """Write a complete text checkpoint with the architecture needed to load it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="OpenAI CLIP TorchScript .pt or PyTorch state dict")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/clip_vitb32_text_nnx.pkl"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        state_dict = torch.jit.load(str(args.input), map_location="cpu").state_dict()
    except RuntimeError:
        state_dict = torch.load(args.input, map_location="cpu", weights_only=True)
        state_dict = state_dict.get("state_dict", state_dict)
    config = clip_text_config(state_dict)
    model = nnx.eval_shape(lambda: CLIPTextTower(**config, rngs=nnx.Rngs(0)))
    converted = convert_clip_state_dict(state_dict, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as checkpoint:
        pickle.dump({"state": converted, "model_config": config}, checkpoint, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(converted.flat_state())} tensors to {args.output}")


if __name__ == "__main__":
    main()
