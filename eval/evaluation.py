"""Reusable synchronous and RTC evaluation over a Gym-style chunked environment.

The evaluator owns episode selection, chunk scheduling, sampling keys, and reporting. Environments own
physics, task scores, termination, and time limits. Actors own sampling state.
No checkpoint loading, simulator imports, or CLI namespaces are needed here.
"""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from eval.environments import SimulationEnv
from eval.video import EpisodeVideos, VideoRecorder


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
    """Run one cohort using a stateless callable or a callable with explicit carry.

    actor_fn(observations=obs, rng=keys) returns actions of shape (B, execute_length, A).
    execute_length is the number of actions executed per prediction, defaulting to 15.
    With carry_init_fn(observations=obs), pass carry to the actor and expect
    (actions, next_carry). Carry is a pytree of arrays with leading world axes;
    finished slots are zeroed before subsequent calls. rng contains one JAX
    key per world, derived from actor_seed, episode index, and chunk index.

    With rtc_prefix_length > 0, launch the next inference that many actions before
    the chunk ends. The actor receives action_prefix of shape (B, P, A), containing
    the committed future actions, and returns only the actions after that prefix.
    The first prediction is unprefixed. RTC requires a stateless actor; historical
    carry cannot be combined with it. Slow inference is awaited at the chunk boundary.
    """
    if execute_length <= 0:
        raise ValueError("execute_length must be positive")
    if not 0 <= rtc_prefix_length <= execute_length:
        raise ValueError("RTC prefix length must be between zero and execute_length")
    if rtc_prefix_length and carry_init_fn is not None:
        raise ValueError("RTC cannot be combined with historical actor carry")
    observation, infos = env.reset(seed=seeds, options=options)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(actor_seed), i))(
        jnp.asarray(episode_indices, dtype=jnp.uint32)
    )
    carry = carry_init_fn(observations=observation) if carry_init_fn is not None else None
    metrics = [[] for _ in seeds]
    active = np.ones(len(seeds), bool)

    def sample(
        observations: dict, chunk_index: int, action_prefix: np.ndarray | None = None
    ) -> tuple[np.ndarray, float]:
        start = time.perf_counter()
        rng = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, chunk_index)
        kwargs = {} if action_prefix is None else {"action_prefix": action_prefix}
        actions = actor_fn(observations=observations, rng=rng, **kwargs)
        return np.asarray(jax.device_get(actions)), time.perf_counter() - start

    executor = ThreadPoolExecutor(max_workers=1) if rtc_prefix_length else None
    pending = None
    old_callback = env.on_step
    env.on_step = recorder
    try:
        if recorder is not None:
            recorder.initial(observation)
        chunk = 0
        while active.any():
            if pending is not None:
                actions, infer_s = pending.result()
                pending = None
            elif carry_init_fn is None:
                actions, infer_s = sample(observation, chunk)
            else:
                start = time.perf_counter()
                rng = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, chunk)
                carry = mask_carry(carry, active)
                actions, carry = actor_fn(observations=observation, rng=rng, carry=carry)
                actions = np.asarray(jax.device_get(actions))
                infer_s = time.perf_counter() - start
            if actions.shape[1] != execute_length:
                raise ValueError("Actor must return execute_length actions per prediction")
            start = time.perf_counter()
            if executor is not None and (chunk + 1) * execute_length < env.horizon.max_steps:
                lead_index = execute_length - rtc_prefix_length
                if lead_index:
                    observation, rewards, terminated, truncated, infos = env.step(actions[:, :lead_index])
                if env.active.any():
                    # The observation is a host snapshot; only the main thread touches the simulator.
                    prefix = actions[:, lead_index:].copy()
                    prefix[~env.active] = 0
                    pending = executor.submit(sample, observation, chunk + 1, prefix)
                    observation, rewards, terminated, truncated, infos = env.step(actions[:, lead_index:])
            else:
                observation, rewards, terminated, truncated, infos = env.step(actions)
            steps_s = time.perf_counter() - start
            for i in np.flatnonzero(active):
                metric = {"chunk": chunk, "infer_s": infer_s, "steps_s": steps_s, "reward": float(rewards[i])}
                if env.metadata.get("timing_scope") == "batch":
                    metric["timing_scope"] = "batch"
                metrics[i].append(metric)
            active = ~(terminated | truncated)
            if progress is not None:
                progress(episode_indices[0], chunk, int(active.sum()), len(seeds), infer_s)
            chunk += 1
    finally:
        env.on_step = old_callback
        if executor is not None:
            executor.shutdown(wait=True)
    if pending is not None:
        pending.result()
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
