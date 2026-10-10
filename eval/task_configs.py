"""Task evaluation configs for ABC simulator task names."""

from dataclasses import dataclass

# Reference fallback for tasks without a specified timeout in seconds.
DEFAULT_HORIZON_STEPS = 236 * 15


@dataclass(frozen=True)
class TaskEvalConfig:
    """Task-specific time budget and the source of that setting."""

    timeout_seconds: float | None = None
    source: str = "reference fallback; paper timeout unspecified"
    fallback_steps: int = DEFAULT_HORIZON_STEPS


TASK_EVAL_CONFIGS = {
    "throw_plastic_bottles_in_bin": TaskEvalConfig(120, "paper Table 3: bottles"),
    "put_plastic_bottles_in_bin": TaskEvalConfig(120, "paper Table 3: bottles, mapped to put-bottles scene"),
    "load_plates_into_dish_rack": TaskEvalConfig(180, "paper Table 3: dish rack"),
    "turn_mug_right_side_up": TaskEvalConfig(),
}
