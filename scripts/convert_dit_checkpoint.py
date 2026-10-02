"""Convert ABC's DINO-backed Torch DiT policy checkpoint to stacked Flax NNX weights."""

import argparse
import json
import pickle
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from flax import nnx

from agents.dit import DiTPolicy, get_config
from scripts.convert_dino_checkpoint import convert_dino_state_dict
from utils.train_state import Constant


def model_state_dict(checkpoint: Mapping) -> dict:
    """Extract policy weights and remove DDP/compile wrappers from their names."""
    state = next(
        (checkpoint[key] for key in ("model", "model_state_dict", "state_dict") if key in checkpoint), checkpoint
    )
    result = {}
    for name, value in state.items():
        while name.startswith(("module.", "_orig_mod.")):
            name = name.split(".", 1)[1]
        if name in result:
            raise ValueError(f"Duplicate source tensor after removing wrappers: {name}")
        result[name] = value
    return result


def dit_config(checkpoint: Mapping, state_dict: Mapping, overrides: Mapping | None = None):
    """Infer tensor dimensions, using released ABC defaults for heads and camera order.

    Head counts and camera order cannot in general be inferred from weights.
    Nonstandard architectures must supply those fields through overrides.
    """
    config = get_config()
    source_config = checkpoint.get("train_config", {})
    for source, target in (
        ("vision_backbone", "vision_backbone"),
        ("max_action_prefix", "max_action_prefix"),
        ("prefix_conditioning_prob", "p_prefix_cond"),
        ("prefix_noise_scale", "prefix_noise_scale"),
        ("num_diffusion_steps", "num_diffusion_steps"),
    ):
        if source in source_config:
            config[target] = source_config[source]
    if config.vision_backbone != "dinov3":
        raise ValueError("Only DINOv3-backed ABC DiT policies are supported")
    backbone = "img_backbone.dinov3_model."
    hidden, state_dim = state_dict["x_embedder.weight"].shape
    config.hidden_size, config.state_dim = hidden, state_dim
    config.action_dim = state_dict["y_embedder.weight"].shape[1]
    config.chunk_length = state_dict["pos_embed"].shape[1]
    config.task_embed_dim = state_dict["task_to_hidden.weight"].shape[1]
    config.depth = len({name.split(".")[1] for name in state_dict if name.startswith("blocks.")})
    config.mlp_ratio = state_dict["blocks.0.mlp.fc1.weight"].shape[0] / hidden
    config.vit_embed_dim = state_dict[f"{backbone}cls_token"].shape[-1]
    config.vit_depth = len({name.split(".")[3] for name in state_dict if name.startswith(f"{backbone}blocks.")})
    config.vit_num_heads = config.vit_embed_dim // (4 * state_dict[f"{backbone}rope_embed.periods"].shape[0])
    camera = (overrides or {}).get("camera_keys", config.camera_keys)[0]
    config.vision_pool_num_queries = state_dict[f"apool_queries.{camera}"].shape[1]
    with config.ignore_type():
        config.vision_pool_mlp_ratio = state_dict[f"apool.{camera}.mlp.fc1.weight"].shape[0] / config.vit_embed_dim
    for key, value in (overrides or {}).items():
        if key not in config:
            raise ValueError(f"Unknown config field: {key}")
        config[key] = tuple(value) if key == "camera_keys" else value
    return config


def convert_dit_state_dict(state_dict: Mapping, model: DiTPolicy) -> nnx.State:
    """Convert every active parameter/buffer, rejecting unmapped or malformed tensors."""
    tensors = {}
    for name, value in state_dict.items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().float().numpy()
        tensors[name] = np.asarray(value, dtype=np.float32)
    consumed = set()

    def take(name, expected_shape=None):
        if name not in tensors:
            raise ValueError(f"Missing source tensor: {name}")
        value = tensors[name]
        if expected_shape is not None and value.shape != expected_shape:
            raise ValueError(f"{name}: expected {expected_shape}, got {value.shape}")
        if name not in consumed and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite source tensor: {name}")
        consumed.add(name)
        return value

    backbone_prefix = "img_backbone.dinov3_model."
    backbone = {
        name.removeprefix(backbone_prefix): value for name, value in tensors.items() if name.startswith(backbone_prefix)
    }
    converted_backbone = convert_dino_state_dict(backbone, model.networks["img_backbone"].dinov3_model).flat_state()
    consumed.update(name for name in tensors if name.startswith(backbone_prefix))
    target = nnx.state(model, nnx.Any(nnx.Param, Constant))

    def convert_leaf(path, shape):
        leaf = path[-1]
        source_leaf = "weight" if leaf in ("kernel", "scale", "embedding") else leaf
        # PyTorch packs Q/K/V; NNX uses separate DenseGeneral head axes.
        attention = next((i for i, part in enumerate(path) if part in ("xattn", "attention")), None)
        if attention is not None:
            prefix = ".".join("cross_attn" if p == "xattn" else str(p) for p in path[: attention + 1])
            projection = path[attention + 1]
            if projection in ("query", "key", "value"):
                width = int(np.prod(shape[1:] if leaf == "kernel" else shape))
                packed_shape = (3 * width, shape[0]) if leaf == "kernel" else (3 * width,)
                packed = take(f"{prefix}.in_proj_{source_leaf}", packed_shape)
                value = np.split(packed, 3, axis=0)[("query", "key", "value").index(projection)]
            else:
                source_shape = (shape[-1], int(np.prod(shape[:-1]))) if leaf == "kernel" else shape
                value = take(f"{prefix}.out_proj.{source_leaf}", source_shape)
            if leaf == "kernel":
                value = value.T
            return value.reshape(shape)

        parts = []
        for i, part in enumerate(path[:-1]):
            if part == "layers":
                continue
            if isinstance(part, int) and i > 0 and path[i - 1] == "layers":
                # Pool/DiT MLPs use fc1/fc2; time/conditioning/modulation use Sequential indices.
                if "mlp" in path and path[0] != "t_embedder":
                    part = {0: "fc1", 2: "fc2"}[part]
            parts.append("adaLN_modulation" if part == "adaln_modulation" else str(part))
        value = take(".".join((*parts, source_leaf)))
        return value.T if leaf == "kernel" else value

    for path, variable in target.flat_state().items():
        if variable.value is None:
            continue  # Non-affine LayerNorm has no weight or bias to convert.
        path = path[1:]  # All policy weights live under networks.
        shape = variable.value.shape
        if path[:2] == ("img_backbone", "dinov3_model"):
            value = converted_backbone[path[2:]].value
        elif path[:2] == ("dit", "blocks"):
            value = np.stack(
                [convert_leaf(("blocks", str(index), *path[2:]), shape[1:]) for index in range(model.config.depth)]
            )
        elif path == ("dit", "pos_embed"):
            value = take("pos_embed")
        elif path[0] == "attn_pool_queries":
            value = take(f"apool_queries.{path[1]}")
        else:
            if path[0] == "dit":
                path = path[1:]
            names = {
                "state_embedder": "x_embedder",
                "action_embedder": "y_embedder",
                "time_embedder": "t_embedder",
                "attn_pool": "apool",
            }
            value = convert_leaf((names.get(path[0], path[0]), *path[1:]), shape)
        if value.shape != shape:
            raise ValueError(f"{path}: expected {shape}, got {value.shape}")
        variable.value = np.ascontiguousarray(value)

    # These buffers describe preprocessing performed by the data pipeline, not the NNX policy.
    for name, expected in (("clip_mean", [0.485, 0.456, 0.406]), ("clip_std", [0.229, 0.224, 0.225])):
        np.testing.assert_allclose(
            take(name).reshape(3),
            np.asarray(expected, np.float32),
            rtol=0,
            atol=1e-7,
            err_msg=f"Unsupported DINO image normalization: {name}",
        )
    # ABC explicitly freezes this unused layer; this port has removed it.
    ignored = {"img_proj.weight", "img_proj.bias"}
    if unexpected := tensors.keys() - consumed - ignored:
        raise ValueError(f"Unexpected source tensors: {sorted(unexpected)}")
    return target


def main():
    """Write policy weights and metadata, with normalization in a JSON sidecar."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="ABC Torch policy checkpoint (.pt)")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/abc_dit_xl_200k_nnx.pkl"))
    parser.add_argument(
        "--config", type=Path, help="JSON overrides; defaults to released ABC head counts and camera order"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=True, mmap=True)
    norm_path = args.output.parent / "norm_stats.json"
    norm_json = None
    if "norm_stats" in checkpoint:
        norm_json = json.dumps(checkpoint["norm_stats"], indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n"
        if norm_path.exists() and json.loads(norm_path.read_text()) != json.loads(norm_json):
            raise ValueError(
                f"{norm_path} contains different normalization statistics; use a separate output directory"
            )
    weights = model_state_dict(checkpoint)
    overrides = json.loads(args.config.read_text()) if args.config else None
    config = dit_config(checkpoint, weights, overrides)
    model = nnx.eval_shape(lambda: DiTPolicy(0, config))
    converted = convert_dit_state_dict(weights, model)
    payload = {"state": converted, "model_config": config.to_dict(), "source_path": str(args.input)}
    for key in ("train_config", "sim_prompt_map", "license"):
        if key in checkpoint:
            payload[key] = checkpoint[key]
    payload["source_step"] = next(
        (int(checkpoint[k]) for k in ("global_step", "training_step", "step") if k in checkpoint), 0
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        pickle.dump(payload, output, protocol=pickle.HIGHEST_PROTOCOL)
    if norm_json is not None:
        if not norm_path.exists():
            with norm_path.open("x") as output:
                output.write(norm_json)
        print(f"Normalization statistics: {norm_path}")
    count = sum(variable.value is not None for variable in converted.flat_state().values())
    print(f"Saved {count} tensors to {args.output}; source step {payload['source_step']}")


if __name__ == "__main__":
    main()
