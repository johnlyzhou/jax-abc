"""Gym-style environments for ABC simulators with support for multi-step action chunks and parallel execution."""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from abc_minimal.sim_env import SimTaskEnv
    from abc_sim.batched_env import BatchedWarpYAMEnv

import numpy as np

from eval.task_configs import TASK_EVAL_CONFIGS, TaskEvalConfig


@dataclasses.dataclass(frozen=True)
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


def as_numpy(value):
    """Copy Torch observations to the host; leave NumPy observations as arrays."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def rollout_over(result):
    """Maintenance tasks finish on failure; other tasks finish on success."""
    return bool(result["ever_failed"] if "ever_failed" in result else result["ever_success"])


def world_eval(result, index, per_world_keys):
    """Snapshot a batched task result before upstream reuses its buffers."""
    if result is None:
        return {"reward": 0.0, "success": False, "ever_success": False}
    keys = per_world_keys | {"reward", "success"}
    values = {"reward": result.reward, "success": result.success, **result.metrics}
    return copy.deepcopy({key: value[index] if key in keys else value for key, value in values.items()})


class ABCBackend:
    """Wrap the two different simulator APIs (CPU or parallel MJWarp) into a single API with a leading batch axis."""

    def __init__(self, env: SimTaskEnv | BatchedWarpYAMEnv, *, num_envs: int = 1, parallel: bool = False):
        self.env = env
        self.num_envs = num_envs
        self.parallel = parallel

    @property
    def physics(self):
        """Read timing after reset, once the scene has been constructed."""
        base = self.env.base_env if self.parallel else self.env.env
        dt = float(base.model.opt.timestep)
        decimation = int(base._control_decimation)
        return {
            "backend": "mjwarp" if self.parallel else "cpu_mujoco",
            "physics_dt": dt,
            "control_decimation": decimation,
            "control_hz": 1 / (dt * decimation),
        }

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
        """Add a leading batch axis to single-env return values."""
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
        # Preserve CPU behavior where upstream errors propagate and there is no new retry policy.
        return self.scores(), np.ones(1, dtype=bool)

    def images(self):
        """Return raw CHW cameras with a leading world axis."""
        images = self.env.render_cameras()
        return {k: as_numpy(v) if self.parallel else as_numpy(v)[None] for k, v in images.items()}

    def close(self):
        """Release upstream simulator resources."""
        self.env.close()


class SimulationEnv:
    """Apply episode limits, and mask observations and freeze episode statistics for terminated episodes."""

    def __init__(
        self,
        backend: ABCBackend,
        *,
        task: str,
        execute_chunk_dim: int = 15,
        num_chunks: int | None = None,
        timeout_seconds: float | None = None,
    ):
        self.backend = backend
        self.num_envs = backend.num_envs
        self.task = task
        self.execute_chunk_dim = execute_chunk_dim
        self.num_chunks = num_chunks
        self.timeout_seconds = timeout_seconds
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
        """Identify worlds whose episodes have not ended."""
        return ~(self.terminated | self.truncated)

    def reset(self, *, seed: list, options: dict | None = None):
        """Reset all worlds."""
        seeds = [int(s) for s in seed]
        if len(seeds) != self.num_envs:
            raise ValueError("seed must contain exactly num_envs entries")
        self._ready = False
        obs, infos = self.backend.reset(seeds, options)
        physics = self.physics

        # Set internal simulator states.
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
        """Mask out observations from terminated worlds."""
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

        Terminated worlds return their frozen final reward/info and masked observations. When all worlds are
        completed, the returned observation is fully masked, which  saves an extra camera render at the end that is
        unused by the policy. However, terminal images can be retrieved via render().
        """
        if not self._ready or not self.active.any():
            raise RuntimeError("No active worlds, call reset first.")

        actions = np.asarray(actions)
        if actions.ndim != 3 or actions.shape[0] != self.num_envs or actions.shape[1] != self.execute_chunk_dim:
            raise ValueError("Actions must have shape (num_envs, execute_chunk_dim, action_dim).")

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
    """Build an environment and wrap it in SimulationEnv."""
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
        backend,
        task=task,
        execute_chunk_dim=execute_chunk_dim,
        num_chunks=num_chunks,
        timeout_seconds=timeout_seconds,
    )
