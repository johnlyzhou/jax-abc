"""Shared rollout scoring, serialization, and reproducibility helpers."""

import dataclasses
from pathlib import Path

import numpy as np


def as_numpy(value):
    """Copy Torch observations to the host; leave NumPy observations as arrays."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def policy_rng(seed, world_index):
    """Give each world its own stream, independent of batch width and early stops."""
    return np.random.default_rng([seed, world_index])


def resolved_physics(env, parallel=False):
    """Read the actual timestep after scene construction/reset."""
    base = env.base_env if parallel else env.env
    dt = float(base.model.opt.timestep)
    decimation = int(base._control_decimation)
    return {
        "backend": "mjwarp" if parallel else "cpu_mujoco",
        "physics_dt": dt,
        "control_decimation": decimation,
        "control_hz": 1 / (dt * decimation),
    }


def rollout_over(result):
    """Maintenance tasks finish on failure; other tasks finish on success."""
    return bool(result["ever_failed"] if "ever_failed" in result else result["ever_success"])


def video_frame(images, cameras):
    """Join CHW camera images horizontally for a rollout video."""
    return np.concatenate([np.asarray(images[c]).transpose(1, 2, 0) for c in cameras], axis=1)


def jsonable(value):
    """Convert simulator NumPy metadata for JSON output."""
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")
