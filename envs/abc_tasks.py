"""Local evaluation horizons for canonical ABC simulator task names.

Paper source: https://arxiv.org/html/2606.27375v1#A7 (Table 3).
These are timeout settings, not a claim to reproduce the full paper protocol.
The paper's bottles rubric is also applied to the put-bottles simulation scene.
Mugs and unlisted tasks retain the reference runner's 236-chunk fallback.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskEvalConfig:
    """Task-specific time budget and its provenance."""

    timeout_seconds: float | None = None
    source: str = "reference fallback; paper timeout unspecified"
    fallback_chunks: int = 236


TASK_EVAL_CONFIGS = {
    "throw_plastic_bottles_in_bin": TaskEvalConfig(120, "paper Table 3: bottles"),
    "put_plastic_bottles_in_bin": TaskEvalConfig(120, "paper Table 3: bottles, mapped to put-bottles scene"),
    "load_plates_into_dish_rack": TaskEvalConfig(180, "paper Table 3: dish rack"),
    "turn_mug_right_side_up": TaskEvalConfig(),
}


@dataclass(frozen=True)
class EvalHorizon:
    """Resolved budget at the environment's actual control timestep."""

    max_steps: int
    max_chunks: int
    control_dt: float
    timeout_seconds: float | None
    source: str


def resolve_horizon(task, control_dt, execute_chunk_dim, *, num_chunks=None, timeout_seconds=None):
    """Resolve explicit overrides before task defaults, rounding up to an action.

    Seconds measure simulated control time, excluding reset settling and policy
    inference. The final chunk may be partial; overshoot is less than one action.
    """
    if not math.isfinite(control_dt) or control_dt <= 0 or execute_chunk_dim <= 0:
        raise ValueError("Control timestep and executed chunk length must be positive")
    if num_chunks is not None and timeout_seconds is not None:
        raise ValueError("Specify either num_chunks or timeout_seconds, not both")
    config = TASK_EVAL_CONFIGS.get(task, TaskEvalConfig())
    if num_chunks is not None:
        if num_chunks <= 0:
            raise ValueError("num_chunks must be positive")
        return EvalHorizon(num_chunks * execute_chunk_dim, num_chunks, control_dt, None, "explicit num_chunks")
    source = "explicit timeout_seconds" if timeout_seconds is not None else config.source
    timeout_seconds = config.timeout_seconds if timeout_seconds is None else timeout_seconds
    if timeout_seconds is None:
        return EvalHorizon(config.fallback_chunks * execute_chunk_dim, config.fallback_chunks, control_dt, None, source)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    max_steps = max(1, math.ceil(timeout_seconds / control_dt - 1e-9))
    return EvalHorizon(max_steps, math.ceil(max_steps / execute_chunk_dim), control_dt, timeout_seconds, source)
