"""Reusable synchronous and RTC evaluation over a Gym-style chunked environment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from eval.environments import SimulationEnv
from eval.video import EpisodeVideos, VideoRecorder

if TYPE_CHECKING:
    from concurrent.futures import Future


class RTCScheduler:
    """Wraps the environment and sampling function to schedule asynchronous RTC inference and execution."""

    def __init__(
        self,
        sample: Callable[[dict, int, np.ndarray | None], np.ndarray],
        env: SimulationEnv,
        *,
        execute_length: int,
        prefix_length: int,
    ) -> None:
        """Initialize action chunk lengths and the inference worker.

        Args:
            sample: Stateless function accepting observations, chunk index, and an optional action prefix of shape
                (B, prefix_length, A). Returns actions *after* the prefix of shape (B, execute_length, A).
            env: Environment to step on the calling thread.
            execute_length: Number of actions executed from each prediction.
            prefix_length: Number of committed tail actions used as conditioning and executed during sampling.
        """
        self.sample = sample
        self.env = env
        self.execute_length = execute_length
        self.prefix_length = prefix_length
        self.inference_pool = ThreadPoolExecutor(max_workers=1)
        self.pending_prediction: Future[np.ndarray] | None = None

    def close(self) -> None:
        """Wait for sampling and release the background worker."""
        self.inference_pool.shutdown(wait=True)

    def check_pending_prediction(self) -> None:
        """Surface unused prediction failures after a successful rollout."""
        if self.pending_prediction is not None:
            self.pending_prediction.result()

    def get_actions(self, observations: dict, chunk_index: int) -> np.ndarray:
        """Await the scheduled prediction, or sample the first chunk without a prefix."""
        if self.pending_prediction is None:
            return self.sample(observations, chunk_index, None)
        prediction = self.pending_prediction.result()
        self.pending_prediction = None
        return prediction

    def step_and_predict(
        self, observations: dict, actions: np.ndarray, chunk_index: int
    ) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Execute the current chunk and start the next prediction in the background.

        Step the first execute_length - prefix_length actions, then start inference for the next action chunk
        asynchronously before executing the remaining prefix_length actions.
        """
        if (chunk_index + 1) * self.execute_length >= self.env.horizon.max_steps:
            return self.env.step(actions)

        lead_index = self.execute_length - self.prefix_length
        if lead_index:
            result = self.env.step(actions[:, :lead_index])
            observations = result[0]
            if not self.env.active.any():
                return result

        prefix = actions[:, lead_index:].copy()
        prefix[~self.env.active] = 0
        self.pending_prediction = self.inference_pool.submit(self.sample, observations, chunk_index + 1, prefix)
        return self.env.step(actions[:, lead_index:])


@dataclass(frozen=True)
class EvaluationConfig:
    """Episode selection, RTC scheduling, and video settings, independent of the policy."""

    num_episodes: int = 5
    seed: int = 20260511
    randomization: dict | None = None
    video_every_n_actions: int = 15
    rtc_prefix_length: int = 0
    execute_length: int = 15

    def validate(self, num_envs: int) -> None:
        """Reject incomplete fixed-width cohorts before running a policy."""
        if num_envs <= 0 or self.num_episodes <= 0 or self.num_episodes % num_envs:
            raise ValueError("num_episodes must be a positive multiple of num_envs")
        if self.video_every_n_actions <= 0:
            raise ValueError("video_every_n_actions must be positive")


def mask_carry(carry, active):
    """Zero finished slots in a pytree of arrays with leading world axes."""

    def mask(value):
        value = jnp.asarray(value)
        if value.ndim == 0 or value.shape[0] != len(active):
            raise ValueError("Carry leaves must be arrays with a leading num_envs axis")
        return jnp.where(jnp.asarray(active).reshape((len(active),) + (1,) * (value.ndim - 1)), value, 0)

    return jax.tree.map(mask, carry)


def rollout(
    actor_fn: Callable,
    env: SimulationEnv,
    *,
    seeds: list[int],
    episode_indices: Sequence[int],
    actor_seed: int = 0,
    carry_init_fn: Callable | None = None,
    options: dict | None = None,
    recorder: VideoRecorder | None = None,
    rtc_prefix_length: int = 0,
    execute_length: int = 15,
    progress: Callable | None = None,
) -> list[dict]:
    """Run one cohort with synchronous or RTC action prediction.

    Args:
        actor_fn: Function that returns actions of shape (B, execute_length, A). If carry_init_fn is provided, also
            takes carry and returns (actions, next_carry). If rtc_prefix_length > 0, instead accepts an action_prefix
            of shape (B, rtc_prefix_length, A) and returns only the actions after that prefix.
        env: Environment with support for chunked actions.
        seeds: A list of environment reset seeds, one per world.
        episode_indices: One episode index per world, useful when we run sequential batches of parallel environments.
        actor_seed: Sampling seed for the actor_fn.
        carry_init_fn: Optional callable to generate the initial actor carry on the first step.
        options: Optional environment reset options.
        recorder: Optional video recorder called for the initial observation and after each environment action.
        rtc_prefix_length: Number of committed actions to execute while sampling the next prediction.
        execute_length: Number of actions executed per prediction, defaulting to 15. Must be positive.
        progress: Optional callback receiving the cohort's first episode index, chunk index, number of active worlds,
            and total number of worlds.

    Returns:
        One record per world in episode_indices order, containing environment and episode information, world index,
        policy seed, and per-chunk rewards.
    """
    if execute_length <= 0:
        raise ValueError("execute_length must be positive")
    if not 0 <= rtc_prefix_length <= execute_length:
        raise ValueError("RTC prefix length must be between zero and execute_length")
    if rtc_prefix_length and carry_init_fn is not None:
        raise ValueError("RTC cannot be combined with historical actor carry")

    observation, _ = env.reset(seed=seeds, options=options)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(actor_seed), i))(
        jnp.asarray(episode_indices, dtype=jnp.uint32)
    )
    carry = carry_init_fn(observations=observation) if carry_init_fn is not None else None
    metrics = [[] for _ in seeds]
    active = np.ones(len(seeds), bool)

    def sample(observations: dict, chunk_index: int, action_prefix: np.ndarray | None = None) -> np.ndarray:
        """Sample actions, update optional carry, and copy actions to the host."""
        nonlocal carry
        kwargs = {} if action_prefix is None else {"action_prefix": action_prefix}
        if carry_init_fn is not None:
            kwargs["carry"] = mask_carry(carry, active)

        rng = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, chunk_index)
        prediction = actor_fn(observations=observations, rng=rng, **kwargs)

        if carry_init_fn is not None:
            actions, carry = prediction
        else:
            actions = prediction

        return np.asarray(jax.device_get(actions))

    if rtc_prefix_length > 0:
        rtc = RTCScheduler(sample, env, execute_length=execute_length, prefix_length=rtc_prefix_length)
    else:
        rtc = None

    old_callback = env.on_step
    env.on_step = recorder
    try:
        if recorder is not None:
            recorder.initial(observation)
        chunk = 0
        while active.any():
            if rtc is not None:
                actions = rtc.get_actions(observation, chunk)
            else:
                actions = sample(observation, chunk)
            if actions.shape[1] != execute_length:
                raise ValueError("Actor must return execute_length actions per prediction")
            if rtc is not None:
                observation, rewards, terminated, truncated, infos = rtc.step_and_predict(observation, actions, chunk)
            else:
                observation, rewards, terminated, truncated, infos = env.step(actions)
            for i in np.flatnonzero(active):
                metrics[i].append({"chunk": chunk, "reward": float(rewards[i])})
            active = ~(terminated | truncated)
            if progress is not None:
                progress(episode_indices[0], chunk, int(active.sum()), len(seeds))
            chunk += 1
    finally:
        env.on_step = old_callback
        if rtc is not None:
            rtc.close()
    if rtc is not None:
        rtc.check_pending_prediction()
    return [
        {
            **{k: v for k, v in info.items() if k != "episode"},
            **info["episode"],
            "world_index": episode_indices[i],
            "policy_seed": [actor_seed, episode_indices[i]],
            "chunk_metrics": metrics[i],
        }
        for i, info in enumerate(infos)
    ]


def evaluate(
    actor_fn: Callable,
    env,
    config=None,
    *,
    actor_seed=0,
    carry_init_fn: Callable | None = None,
    video_dir=None,
    cameras=(),
    progress: Callable | None = None,
):
    """Evaluate a fixed set of episodes and return per-episode records.

    The caller owns env and must close it. Video writers are always closed here.
    All episodes count toward statistics, including those with saved videos.
    """
    config = EvaluationConfig() if config is None else config
    config.validate(env.num_envs)
    options = {"randomization": config.randomization} if config.randomization is not None else None
    records = []
    for start in range(0, config.num_episodes, env.num_envs):
        indices = list(range(start, start + env.num_envs))
        with EpisodeVideos(
            video_dir,
            indices,
            cameras,
            every_n_actions=config.video_every_n_actions,
            include_terminal=env.metadata.get("record_terminal_frames", True),
        ) as videos:
            cohort = rollout(
                actor_fn,
                env,
                actor_seed=actor_seed,
                carry_init_fn=carry_init_fn,
                seeds=[config.seed + i for i in indices],
                episode_indices=indices,
                options=options,
                recorder=videos.recorder,
                rtc_prefix_length=config.rtc_prefix_length,
                execute_length=config.execute_length,
                progress=progress,
            )
            for record, path in zip(cohort, videos.paths):
                record["video_path"] = path
            records.extend(cohort)
    return records


def aggregate(records):
    """Summarize success and progress without losing individual trials."""
    if not records:
        raise ValueError("Cannot summarize an empty evaluation")
    summary = {
        "num_worlds": len(records),
        "num_success": sum(w["success"] for w in records),
        "success_rate": float(np.mean([w["success"] for w in records])),
        "mean_reward": float(np.mean([w["reward"] for w in records])),
        "mean_max_progress": float(np.mean([w["max_reward"] for w in records])),
        "worlds": records,
    }
    counts = [w["final_task_eval"].get("max_bottles_in_bin_so_far") for w in records]
    if all(count is not None for count in counts):
        summary["mean_max_bottles_in_bin"] = float(np.mean(counts))
    return summary
