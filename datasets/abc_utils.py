"""Adapt native ABC dataloaders to NumPy/JAX batches."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import einops
import jax
import numpy as np
from abc_minimal.config import MIXTURE_PRESETS as NATIVE_MIXTURE_PRESETS
from abc_minimal.config import MixtureComponent

from datasets.metadata_cache import bound_metadata_caches, initialize_metadata_caches

if TYPE_CHECKING:
    from abc_minimal.config import TrainConfig
    from abc_minimal.dataloader import DataParallelScope
    from torch.utils.data import DataLoader


class DataMixture(StrEnum):
    """Dataset mixtures accepted by the training runner."""

    BOTTLES = "bottles"
    TSHIRT = "tshirt"
    SIM_TASK = "sim_task"
    REAL = "real"
    FULL = "full"


@dataclass(frozen=True)
class MixturePreset:
    """Define dataset sources and whether to weight them by usable training chunk counts."""

    components: tuple[MixtureComponent, ...]
    uniform_frame_sampling: bool = False


MIXTURE_PRESETS: dict[DataMixture, MixturePreset] = {
    DataMixture.BOTTLES: MixturePreset(tuple(NATIVE_MIXTURE_PRESETS["bottles"])),
    DataMixture.TSHIRT: MixturePreset(tuple(NATIVE_MIXTURE_PRESETS["tshirt"])),
    DataMixture.SIM_TASK: MixturePreset(tuple(NATIVE_MIXTURE_PRESETS["sim_task"])),
    # Empty task names retain each episode's metadata prompts.
    DataMixture.REAL: MixturePreset((MixtureComponent("train_real", "val_real", 1.0, ""),)),
    DataMixture.FULL: MixturePreset(
        components=(
            # Source weights are replaced by usable training chunk proportions after scanning.
            MixtureComponent("real_full/train_real", "real_full/val_real", 0.5, ""),
            MixtureComponent("train_sim", "val_sim", 0.5, ""),
        ),
        uniform_frame_sampling=True,
    ),
}


def format_batch(batch: dict) -> tuple[dict, tuple[str, ...]]:
    """Convert a native CPU batch to NumPy arrays and separate prompt strings."""
    numeric_batch = jax.tree.map(
        lambda tensor: tensor.numpy(), {key: value for key, value in batch.items() if key != "prompt"}
    )
    # Rearrange to channel-last for Flax.
    numeric_batch["images"] = {
        camera: einops.rearrange(image, "b c h w -> b h w c") for camera, image in numeric_batch["images"].items()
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
    uniform_frame_sampling: bool = False,
) -> tuple[ABCDataLoader, dict[str, ABCDataLoader], dict]:
    """Build native loaders, optionally weighting sources by their usable training chunk counts.

    With uniform_frame_sampling, every usable training chunk start has equal probability across sources.
    Otherwise, sampling uses the configured mixture weights. Validation remains separate for each source.
    """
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
    train_loader, train_components = build_train_loader(
        config,
        components,
        norm_stats,
        data_scope,
        resume_step,
        model_config,
        operator_label_maps=operator_label_maps,
        norm_preset=norm_preset,
    )
    if uniform_frame_sampling:
        # Count eligible starts after the native loader excludes short and unlabelled episodes.
        counts = np.asarray([len(dataset) for dataset in train_components], dtype=np.float64)
        train_loader.dataset.weights = counts / counts.sum()
        for component, count, weight in zip(components, counts, train_loader.dataset.weights, strict=True):
            print(f"[mixture] {component.train_dir}: {int(count)} usable chunk starts, weight={weight:.8f}")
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
            loader.worker_init_fn = initialize_metadata_caches
        else:
            bound_metadata_caches(loader.dataset)

    return (
        ABCDataLoader(train_loader, device),
        {name: ABCDataLoader(loader, device) for name, loader in val_loaders.items()},
        norm_stats,
    )
