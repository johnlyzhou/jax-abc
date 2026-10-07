"""Reusable synchronous evaluation over a Gym-style chunked environment.

The evaluator owns the selected episode cohort and reporting. Environments own
physics, task scores, termination, and time limits. Actors own sampling state.
No checkpoint loading, simulator imports, or CLI namespaces are needed here.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from eval.video import EpisodeVideos


@dataclass(frozen=True)
class EvaluationConfig:
    """Episode selection and optional video settings, independent of the policy."""

    num_episodes: int = 5
    seed: int = 20260511
    randomization: dict | None = None
    video_every_n_actions: int = 15

    def validate(self, num_envs):
        """Reject incomplete fixed-width cohorts before running a policy."""
        if num_envs <= 0 or self.num_episodes <= 0 or self.num_episodes % num_envs:
            raise ValueError("num_episodes must be a positive multiple of num_envs")
        if self.video_every_n_actions <= 0:
            raise ValueError("video_every_n_actions must be positive")


def rollout(env, actor, *, seeds, episode_indices, options=None, recorder=None, progress=None):
    """Run one cohort; reset both environment and actor and freeze ended episodes.

    actor.reset(observation, episode_indices) initializes episode-local state;
    actor(observation, active=mask) returns physical action chunks (B, T, A).
    The environment uses Gym's five-result step convention with vector flags
    and a list of per-world info dictionaries. No slot is reused mid-cohort.
    """
    observation, infos = env.reset(seed=seeds, options=options)
    actor.reset(observation, episode_indices)
    metrics = [[] for _ in seeds]
    active = np.ones(len(seeds), bool)
    old_callback = env.on_step
    env.on_step = recorder
    try:
        if recorder is not None:
            recorder.initial(observation)
        chunk = 0
        while active.any():
            start = time.perf_counter()
            actions = actor(observation, active=active.copy())
            infer_s = time.perf_counter() - start
            start = time.perf_counter()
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
    return [
        {
            **{k: v for k, v in info.items() if k != "episode"},
            **info["episode"],
            "world_index": episode_indices[i],
            "policy_seed": [actor.seed, episode_indices[i]],
            "chunk_metrics": metrics[i],
        }
        for i, info in enumerate(infos)
    ]


def evaluate(env, actor, config=None, *, video_dir=None, cameras=(), progress: Callable | None = None):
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
                env,
                actor,
                seeds=[config.seed + i for i in indices],
                episode_indices=indices,
                options=options,
                recorder=videos.recorder,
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
