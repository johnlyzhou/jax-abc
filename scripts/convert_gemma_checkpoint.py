"""Convert Hugging Face Gemma 3 4B base weights to ABC's Torch and NNX layouts."""

import argparse
import json
import pickle
from pathlib import Path

import jax
import numpy as np
import torch
from flax import nnx
from safetensors.torch import load_file

from networks.gemma.config import AttentionType, get_config_for_4b
from networks.gemma.gemma import Gemma3ForMultimodalLM, precompute_rotary_freqs
from utils.nnx_utils import Constant


def huggingface_to_reference(tensors, image_size=224):
    """Map HF tensors to the reference, resizing vision positions with its bicubic convention."""
    remaining = dict(tensors)
    result = {}
    # HF pads the vocabulary to 262208 rows; ABC uses the tokenizer's 262144 entries.
    result["text_token_embedder.weight"] = remaining.pop("language_model.model.embed_tokens.weight")[:262144]
    result["model.norm.weight"] = remaining.pop("language_model.model.norm.weight")
    result["mm_soft_embedding_norm.weight"] = remaining.pop("multi_modal_projector.mm_soft_emb_norm.weight")
    result["mm_input_projection.weight"] = remaining.pop("multi_modal_projector.mm_input_projection_weight").T
    depth = len({key.split(".")[3] for key in remaining if key.startswith("language_model.model.layers.")})
    for index in range(depth):
        source, target = f"language_model.model.layers.{index}.", f"model.layers.{index}."
        result[target + "self_attn.qkv_proj.weight"] = torch.cat(
            [remaining.pop(source + f"self_attn.{part}_proj.weight") for part in ("q", "k", "v")]
        )
        for key in list(remaining):
            if key.startswith(source):
                suffix = key[len(source) :].replace("q_norm", "query_norm").replace("k_norm", "key_norm")
                result[target + suffix] = remaining.pop(key)
    for key in list(remaining):
        if key.startswith("vision_tower.vision_model."):
            suffix = key.removeprefix("vision_tower.vision_model.")
            suffix = suffix.removeprefix("embeddings.").replace("encoder.layers", "encoder_blocks")
            suffix = suffix.replace("post_layernorm", "final_norm").replace("out_proj", "o_proj")
            result["siglip_vision_model." + suffix] = remaining.pop(key)
    if remaining:
        raise ValueError(f"Unmapped HF tensors: {sorted(remaining)}")
    position_key = "siglip_vision_model.position_embedding.weight"
    position = result[position_key].float()
    old_side, new_side = int(position.shape[0] ** 0.5), image_size // 14
    if old_side != new_side:
        position = position.reshape(1, old_side, old_side, -1).permute(0, 3, 1, 2)
        position = torch.nn.functional.interpolate(position, (new_side, new_side), mode="bicubic", align_corners=True)
        position = position.permute(0, 2, 3, 1).reshape(new_side * new_side, -1)
    result[position_key] = position
    return result


def reference_leaf(path, shape):
    """Return the reference tensor name and transform for a single unstacked NNX parameter."""
    leaf = path[-1]
    suffix = "weight" if leaf in ("kernel", "scale", "embedding") else leaf
    parts = list(path[:-1])
    if parts[0] == "siglip_vision_model":
        parts = parts[2:]
        if leaf == "pos_embedding":
            return "siglip_vision_model.position_embedding.weight", lambda value: value[None]
        if parts[0] == "embedding":
            return f"siglip_vision_model.patch_embedding.{suffix}", (
                (lambda value: value.transpose(2, 3, 1, 0)) if leaf == "kernel" else lambda value: value
            )
        parts = parts[1:]
        if parts[0] == "encoder_norm":
            parts = ["final_norm"]
        else:
            parts[0] = "encoder_blocks"
            replacements = {
                "LayerNorm_0": "layer_norm1",
                "LayerNorm_1": "layer_norm2",
                "MlpBlock_0": "mlp",
                "Dense_0": "fc1",
                "Dense_1": "fc2",
                "MultiHeadDotProductAttention_0": "self_attn",
                "query": "q_proj",
                "key": "k_proj",
                "value": "v_proj",
                "out": "o_proj",
            }
            parts = [replacements.get(part, part) for part in parts]
        parts = ["siglip_vision_model", *parts]
    name = ".".join(map(str, [*parts, suffix]))
    return name, (lambda value: value.T.reshape(shape)) if leaf == "kernel" else lambda value: value.reshape(shape)


def convert_reference_state(tensors, model):
    """Convert reference Gemma weights to the model's NNX state, retaining computed RoPE constants."""
    target = nnx.state(model, nnx.Any(nnx.Param, Constant))
    consumed = set()
    for path, variable in target.flat_state().items():
        if variable.value is None or path[0] in ("local_freqs", "global_freqs"):
            continue
        shape = variable.value.shape
        stacked = path[:4] == ("siglip_vision_model", "encoder", "Transformer", "encoderblock")
        paths = [(*path[:4], index, *path[4:]) for index in range(shape[0])] if stacked else [path]
        values = []
        for source_path in paths:
            name, transform = reference_leaf(source_path, shape[1:] if stacked else shape)
            consumed.add(name)
            value = tensors[name]
            if hasattr(value, "detach"):
                value = value.detach().cpu().float().numpy()
            values.append(transform(value))
        value = np.stack(values) if stacked else values[0]
        if value.shape != shape:
            raise ValueError(f"{path}: expected {shape}, got {value.shape}")
        variable.value = value
    unused = set(tensors) - consumed - {"local_freqs_cis", "global_freqs_cis"}
    if unused:
        raise ValueError(f"Unmapped reference tensors: {sorted(unused)}")
    return target


def main():
    """Write NNX weights and optionally a reference-compatible Torch checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Hugging Face snapshot directory.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    tensors = {}
    for shard in sorted(args.source.glob("*.safetensors")):
        tensors.update(load_file(shard))
    reference = huggingface_to_reference(tensors, args.image_size)
    del tensors
    if args.reference_output:
        torch.save(reference, args.reference_output)
    config = get_config_for_4b("float32")
    config.tokenizer = str(args.tokenizer)
    config.vision_config.image_size = args.image_size
    config.vision_config.encoding_sequence_length = 64
    # Trace parameter shapes without allocating random copies of the full model.
    model = nnx.eval_shape(lambda: Gemma3ForMultimodalLM(config, nnx.Rngs(0)))
    state = convert_reference_state(reference, model).to_pure_dict()
    # RoPE is deterministic and small; materialize the constants separately.
    for name, kind, scale in (
        ("local_freqs", AttentionType.LOCAL_SLIDING, 1),
        ("global_freqs", AttentionType.GLOBAL, 8),
    ):
        state[name] = jax.tree.map(
            np.asarray,
            precompute_rotary_freqs(
                config.head_dim, config.max_position_embeddings * 2, config.rope_wave_length[kind], scale
            ),
        )
    with args.output.open("wb") as output:
        pickle.dump({"state": state}, output, protocol=pickle.HIGHEST_PROTOCOL)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {"source": str(args.source), "image_size": args.image_size, "tokenizer": str(args.tokenizer)}, indent=2
        )
        + "\n"
    )
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
