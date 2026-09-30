import dataclasses
from typing import Literal


@dataclasses.dataclass
class DiTConfig:
    """ABC-DiT architecture defaults."""

    hidden_size: int = 1536
    depth: int = 32
    num_heads: int = 24
    mlp_ratio: float = 4.0
    state_dim: int = 14
    action_dim: int = 14
    chunk_length: int = 30
    camera_keys: tuple[str, ...] = ("top", "left", "right")
    task_embed_dim: int = 512

    # Vision backbone: "dinov3" or "clip"
    vision_backbone: Literal["dinov3", "clip"] = "dinov3"

    vit_embed_dim: int = 768
    vit_depth: int = 12
    vit_num_heads: int = 12
    vision_pool_num_queries: int = 12
    vision_pool_num_heads: int = 8
    vision_pool_mlp_ratio: int = 4
