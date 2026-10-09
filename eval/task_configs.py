"""Local task evaluation configurations for canonical ABC simulator task names.

Paper source: https://arxiv.org/html/2606.27375v1#A7 (Table 3).
These are timeout settings, not a claim to reproduce the full paper protocol.
The paper's bottles rubric is also applied to the put-bottles simulation scene.
Mugs and unlisted tasks retain the reference runner's 3,540-action fallback.
"""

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
