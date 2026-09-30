"""Adapt native ABC dataloaders to JAX-RL observation and action batches."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import einops
import jax
import numpy as np

if TYPE_CHECKING:
    from abc_minimal.config import TrainConfig
    from abc_minimal.dataloader import DataParallelScope
    from torch.utils.data import DataLoader


def format_batch(batch: dict) -> tuple[dict, tuple[str, ...]]:
    """Convert a native CPU batch to NumPy arrays and separate host-side prompts."""
    # Keep ABC's normalized values and augmentations; change only the field and axis layout.
    actions = batch["actions"].numpy()
    observations = {
        "state": {"state": batch["state"].numpy()},
        "image": {
            camera: einops.rearrange(image.numpy(), "b c h w -> b h w c") for camera, image in batch["images"].items()
        },
    }
    if "task_vec_clip" in batch:
        observations["task_vec_clip"] = batch["task_vec_clip"].numpy()

    numeric_batch = {
        "observations": observations,
        "actions": actions,
        "action_masks": np.ones(actions.shape[:2], dtype=bool),
        "state_is_masked": batch["state_is_masked"].numpy(),
    }
    return numeric_batch, tuple(batch["prompt"])


@dataclass
class ABCDataLoader:
    """Yield formatted batches and prompts while retaining native ABC sampling."""

    loader: "DataLoader"
    device: jax.Device | jax.sharding.Sharding | None = None

    def __len__(self):
        """Return the native loader's remaining batch count."""
        return len(self.loader)

    def __iter__(self):
        """Keep prompts on the host and optionally place numeric batches on a device."""
        for native_batch in self.loader:
            batch, prompts = format_batch(native_batch)
            if self.device is not None:
                batch = jax.device_put(batch, self.device)
            yield batch, prompts


def make_dataloaders(
    config: "TrainConfig",
    *,
    norm_stats: dict | None = None,
    data_scope: "DataParallelScope | None" = None,
    resume_step: int = 0,
    device: jax.Device | jax.sharding.Sharding | None = None,
) -> tuple[ABCDataLoader, dict[str, ABCDataLoader], dict]:
    """Build native training and per-component validation loaders with ABC normalization."""
    from abc_minimal.dataloader import DataParallelScope, build_train_loader, build_val_loaders
    from abc_minimal.operator import load_operator_label_maps
    from abc_minimal.preprocess import load_norm_stats

    # Checkpoint loading belongs to the training runner; do not silently replace its statistics.
    if norm_stats is None:
        if config.inherit_ckpt_norm_stats and (config.load_pretrained or config.resume_from):
            raise ValueError("Pass the checkpoint's parsed norm_stats when inheriting checkpoint normalization.")
        norm_stats = load_norm_stats(Path(config.cache_root) / "norm_stats.json")
    if data_scope is None:
        data_scope = DataParallelScope(rank=0, world=1, placement="shared", checkpoint_writer=True)

    # VLA preprocessing leaves pixels in [0, 1]; DiT applies its backbone's normalization.
    if config.policy == "dit":
        model_config = config.model
        norm_preset = "auto"
    elif config.policy == "vla":
        model_config = config.vla_model
        norm_preset = None
    else:
        raise ValueError(f"Unsupported ABC policy: {config.policy!r}.")

    components = config.resolve_mixture()
    operator_label_maps = load_operator_label_maps(config.prompt.operator_label_map_path)
    if config.prompt.use_operator_id_as_prompt and not config.prompt.operator_label_map_path:
        raise ValueError("Operator prompting requires an operator label map path.")
    train_loader, _ = build_train_loader(
        config,
        components,
        norm_stats,
        data_scope,
        resume_step,
        model_config,
        operator_label_maps=operator_label_maps,
        norm_preset=norm_preset,
    )
    val_loaders, _ = build_val_loaders(
        config,
        components,
        norm_stats,
        data_scope,
        model_config,
        operator_label_maps=operator_label_maps,
        norm_preset=norm_preset,
    )

    # Spawn workers so iteration remains safe after JAX initializes its thread pools.
    for loader in (train_loader, *val_loaders.values()):
        if loader.num_workers > 0:
            loader.multiprocessing_context = "spawn"

    return (
        ABCDataLoader(train_loader, device),
        {name: ABCDataLoader(loader, device) for name, loader in val_loaders.items()},
        norm_stats,
    )
