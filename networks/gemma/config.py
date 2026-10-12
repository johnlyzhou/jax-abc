# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gemma 3 4B text and vision configuration."""

import dataclasses
import enum
from importlib.resources import files

import jax.numpy as jnp


class AttentionType(enum.Enum):
    """Attention patterns used by Gemma decoder layers."""

    GLOBAL = 1
    LOCAL_SLIDING = 2


@dataclasses.dataclass
class SigLIPVisionModelConfig:
    """Vision encoder dimensions and spatial pooling settings from ABC's Gemma3 implementation."""

    num_hidden_layers: int = 27
    embedding_dim: int = 1152
    embedding_use_bias: bool = True
    input_channels: int = 3
    image_size: int = 896
    conv2d_patch_size: int = 14
    num_attention_heads: int = 16
    head_dim: int = 72
    intermediate_size: int = 4304
    layer_norm_eps: float = 1e-6
    encoding_sequence_length: int = 256


@dataclasses.dataclass
class GemmaConfig:
    """Gemma 3 4B decoder and multimodal settings."""

    vocab_size: int = 262_144
    max_position_embeddings: int = 8192
    num_hidden_layers: int = 34
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    hidden_size: int = 2560
    intermediate_size: int = 10240
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    dtype: str = "bfloat16"
    # Use the tokenizer bundled with the reference package.
    tokenizer: str = dataclasses.field(
        default_factory=lambda: str(
            files("abc_minimal.gemma").joinpath("tokenizer/gemma3_cleaned_262144_v2.spiece.model")
        )
    )
    attn_types: tuple[AttentionType, ...] = (
        AttentionType.LOCAL_SLIDING,
        AttentionType.LOCAL_SLIDING,
        AttentionType.LOCAL_SLIDING,
        AttentionType.LOCAL_SLIDING,
        AttentionType.LOCAL_SLIDING,
        AttentionType.GLOBAL,
    )
    sliding_window_size: int = 1024
    rope_wave_length: dict[AttentionType, int] = dataclasses.field(
        default_factory=lambda: {
            AttentionType.LOCAL_SLIDING: 10_000,
            AttentionType.GLOBAL: 1_000_000,
        }
    )
    use_qk_norm: bool = True
    vision_config: SigLIPVisionModelConfig = dataclasses.field(default_factory=SigLIPVisionModelConfig)
    rope_scaling_factor: int = 8

    def get_dtype(self) -> jnp.dtype:
        """Return the configured JAX dtype."""
        return jnp.dtype(
            {"float16": jnp.float16, "float": jnp.float32, "float32": jnp.float32, "bfloat16": jnp.bfloat16}[self.dtype]
        )


def get_config_for_4b(dtype: str = "bfloat16") -> GemmaConfig:
    """Return the Gemma 3 4B configuration."""
    return GemmaConfig(dtype=dtype)
