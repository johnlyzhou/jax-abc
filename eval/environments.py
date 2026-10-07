"""Gym-style, chunk-stepping evaluation environments for ABC simulators.

All observations have a leading world axis, including CPU evaluation (width 1).
reset(seed=[...], options=...) returns (observation, infos); step(actions) takes
(B, T, A) physical actions and returns (observation, reward, terminated,
truncated, infos). Rewards are the latest task scores, not sums over the chunk.
Termination and timeout are checked after every control action. There is no
implicit autoreset. This is a small Gym-style interface, not a Gymnasium Env
subclass: camera spaces and the chunk length are determined by the policy.
"""

import copy
import dataclasses

import numpy as np

from eval.abc_tasks import resolve_horizon
from eval.common import as_numpy, resolved_physics, rollout_over


def world_eval(result, index, per_world_keys):
    """Snapshot a batched task result before upstream reuses its buffers."""
    if result is None:
        return {"reward": 0.0, "success": False, "ever_success": False}
    keys = per_world_keys | {"reward", "success"}
    values = {"reward": result.reward, "success": result.success, **result.metrics}
    return copy.deepcopy({key: value[index] if key in keys else value for key, value in values.items()})


class ABCBackend:
    """Normalize the two upstream simulator APIs without policy or rollout logic."""

    def __init__(self, env, *, num_envs=1, parallel=False):
        """Wrap an existing CPU SimTaskEnv or upstream MJWarp batch."""
        self.env, self.num_envs, self.parallel = env, num_envs, parallel

    @property
    def physics(self):
        """Read timing after reset, when the scene has been constructed."""
        return resolved_physics(self.env, parallel=self.parallel)

    def reset(self, seeds, options):
        """Reset the entire cohort and report actual simulator seeds."""
        if self.parallel:
            self.env.base_env.forget_arm_state()
            obs = self.env.reset(seeds, options)
            actual, randomization = self.env.seeds, self.env.randomization
        else:
            self.env.forget_arm_state()
            obs = self.env.reset(seed=seeds[0], options=options)
            actual, randomization = seeds, [self.env.randomization]
        infos = [
            {"world_seed": int(seed), "requested_world_seed": requested, "randomization": copy.deepcopy(random)}
            for seed, requested, random in zip(actual, seeds, randomization)
        ]
        return self._batch(obs), infos

    def _batch(self, obs):
        if self.parallel:
            return obs
        return {
            "state": as_numpy(obs["state"])[None],
            "images": {k: as_numpy(v)[None] for k, v in obs["images"].items()},
            "prompt": [obs["prompt"]],
        }

    def observe(self):
        """Render observations once per action chunk."""
        return self._batch(self.env.get_obs() if self.parallel else self.env.obs())

    def scores(self, result=None):
        """Return independent per-world evaluator dictionaries."""
        if self.parallel:
            result = self.env.evaluate() if result is None else result
            return [world_eval(result, i, self.env.per_world_metric_keys) for i in range(self.num_envs)]
        return [copy.deepcopy(self.env.evaluate())]

    def advance(self, actions):
        """Advance physics without rendering cameras."""
        if self.parallel:
            result = self.env.step(actions)
            return self.scores(result), np.isfinite(self.env.qpos).all(axis=1)
        self.env.step_one(actions[0])
        # Preserve CPU behavior: upstream errors propagate; no new retry policy.
        return self.scores(), np.ones(1, dtype=bool)

    def images(self):
        """Return raw CHW cameras with a leading world axis."""
        images = self.env.render_cameras()
        return {k: as_numpy(v) if self.parallel else as_numpy(v)[None] for k, v in images.items()}

    def close(self):
        """Release upstream simulator resources."""
        self.env.close()


class SimulationEnv:
    """Apply episode limits and freeze finished slots around a simulator backend.

    MJWarp still advances finished physical slots with zero actions. Their
    observations are masked and their episode statistics remain frozen. An
    optional on_step(env, active_before_step) callback observes control steps,
    allowing video recording without putting I/O in the rollout loop.
    """

    def __init__(self, backend, *, task, execute_chunk_dim=15, num_chunks=None, timeout_seconds=None):
        """Configure task limits; resolve actual control timing on reset."""
        self.backend, self.num_envs = backend, backend.num_envs
        self.task, self.execute_chunk_dim = task, execute_chunk_dim
        self.num_chunks, self.timeout_seconds = num_chunks, timeout_seconds
        self.metadata = {
            "timing_scope": "batch" if backend.parallel else "world",
            "record_terminal_frames": backend.parallel,
        }
        self.on_step = None
        self._ready = False

    @property
    def physics(self):
        """Expose the resolved simulator timing and backend."""
        return self.backend.physics

    @property
    def active(self):
        """Identify slots whose episodes have not ended."""
        return ~(self.terminated | self.truncated)

    def reset(self, *, seed, options=None):
        """Reset exactly num_envs worlds; return observations and per-world info."""
        seeds = [int(s) for s in seed]
        if len(seeds) != self.num_envs:
            raise ValueError("seed must contain exactly num_envs entries")
        self._ready = False
        obs, infos = self.backend.reset(seeds, options)
        physics = self.physics
        self.control_dt = physics["physics_dt"] * physics["control_decimation"]
        self.horizon = resolve_horizon(
            self.task,
            self.control_dt,
            self.execute_chunk_dim,
            num_chunks=self.num_chunks,
            timeout_seconds=self.timeout_seconds,
        )
        self.terminated = np.zeros(self.num_envs, bool)
        self.truncated = np.zeros(self.num_envs, bool)
        self.steps = np.zeros(self.num_envs, int)
        self.scores = self.backend.scores()
        self.max_rewards = np.array([s["reward"] for s in self.scores], dtype=float)
        self.diverged = np.zeros(self.num_envs, bool)
        self.reset_infos = infos
        self._ready = True
        self._observation = self._mask(obs)
        return self._observation, self._infos()

    def _mask(self, obs):
        state = as_numpy(obs["state"]).copy()
        state[~self.active] = 0
        images = {k: as_numpy(v).copy() for k, v in obs["images"].items()}
        for image in images.values():
            image[~self.active] = 0
        return {"state": state, "images": images, "prompt": obs["prompt"]}

    def _infos(self):
        return [
            {
                **self.reset_infos[i],
                "episode": {
                    "success": bool(s["ever_success"]),
                    "final_success": bool(s["success"]),
                    "reward": float(s["reward"]),
                    "max_reward": float(self.max_rewards[i]),
                    "steps": int(self.steps[i]),
                    "simulated_seconds": self.steps[i] * self.control_dt,
                    "horizon": dataclasses.asdict(self.horizon),
                    "diverged": bool(self.diverged[i]),
                    "final_task_eval": copy.deepcopy(s),
                },
            }
            for i, s in enumerate(self.scores)
        ]

    def step(self, actions):
        """Execute a chunk, checking termination and truncation per action.

        Finished slots return their frozen final reward/info and zeroed
        observations. At whole-batch completion the observation is the last
        observation with all slots masked; terminal images are available via
        render(), without forcing a redundant policy-camera render.
        """
        if not self._ready or not self.active.any():
            raise RuntimeError("Call reset before stepping a new episode cohort")
        actions = np.asarray(actions)
        if actions.ndim != 3 or actions.shape[0] != self.num_envs or actions.shape[1] != self.execute_chunk_dim:
            raise ValueError("actions must have shape (num_envs, execute_chunk_dim, action_dim)")
        for offset in range(actions.shape[1]):
            active = self.active.copy()
            action = actions[:, offset].copy()
            action[~active] = 0
            scores, finite = self.backend.advance(action)
            for i in np.flatnonzero(active):
                self.steps[i] += 1
                self.diverged[i] = not finite[i]
                self.scores[i] = scores[i] if finite[i] else {"reward": 0.0, "success": False, "ever_success": False}
                self.max_rewards[i] = max(self.max_rewards[i], self.scores[i]["reward"])
                self.terminated[i] = self.diverged[i] or rollout_over(self.scores[i])
                self.truncated[i] = self.steps[i] >= self.horizon.max_steps and not self.terminated[i]
            if self.on_step is not None:
                self.on_step(self, active)
            if not self.active.any():
                break
        obs = self.backend.observe() if self.active.any() else self._observation
        self._observation = self._mask(obs)
        rewards = np.array([s["reward"] for s in self.scores], dtype=float)
        return self._observation, rewards, self.terminated.copy(), self.truncated.copy(), self._infos()

    def render(self):
        """Return raw batched CHW images keyed by camera name."""
        return self.backend.images()

    def close(self):
        """Release simulator resources."""
        self.backend.close()


def make_env(
    *,
    task,
    prompt,
    camera_keys,
    parallel_worlds=0,
    camera_backend="mjwarp",
    height=168,
    width=224,
    execute_chunk_dim=15,
    num_chunks=None,
    timeout_seconds=None,
):
    """Build a local adapter; import simulator dependencies only when needed."""
    import abc_sim
    from abc_minimal.sim_env import SimTaskEnv

    if parallel_worlds:
        if parallel_worlds < 0 or camera_backend != "mjwarp":
            raise ValueError("Parallel evaluation requires positive width and MJWarp cameras")
        raw = abc_sim.make_batched_env(
            task, num_worlds=parallel_worlds, prompt=prompt, camera_height=height, camera_width=width, camera_gpu_id=0
        )
    else:
        raw = SimTaskEnv(
            task=task,
            prompt=prompt,
            camera_keys=tuple(camera_keys),
            height=height,
            width=width,
            camera_backend=camera_backend,
            gpu_id=0,
        )
    backend = ABCBackend(raw, num_envs=parallel_worlds or 1, parallel=bool(parallel_worlds))
    return SimulationEnv(
        backend, task=task, execute_chunk_dim=execute_chunk_dim, num_chunks=num_chunks, timeout_seconds=timeout_seconds
    )
