"""Regression checks for batched policy inputs and independent world records."""

import unittest
from types import SimpleNamespace

import numpy as np
from ml_collections import ConfigDict

from eval.abc_policy import DiTActor, DiTInferencePolicy
from eval.environments import ABCBackend, SimulationEnv
from eval.evaluation import rollout
from eval.video import VideoRecorder
from eval_sim import validate_parallel


def rollout_batch(raw, policy, args, start, videos):
    """Exercise the public components with a fake upstream batch."""
    env = SimulationEnv(
        ABCBackend(raw, num_envs=args.parallel_worlds, parallel=True),
        task=args.task,
        execute_chunk_dim=args.execute_chunk_dim,
        num_chunks=args.num_chunks,
        timeout_seconds=args.timeout_seconds,
    )
    actor = DiTActor(policy, execute_chunk_dim=args.execute_chunk_dim, prefix_length=args.prefix_length)
    indices = list(range(start, start + args.parallel_worlds))
    return rollout(
        actor,
        env,
        actor_seed=args.policy_seed,
        carry_init_fn=actor.initialize_carry if args.prefix_length else None,
        seeds=[args.seed + i for i in indices],
        episode_indices=indices,
        recorder=VideoRecorder(videos, policy.model_config.camera_keys, every_n_actions=args.video_every_n_actions),
    )


class FakeEnv:
    """Reuse evaluator arrays deliberately to expose stale-record aliasing."""

    def __init__(self, size, diverge=False):
        """Create mutable evaluator buffers."""
        self.size, self.diverge = size, diverge
        self.base_env = SimpleNamespace(
            forget_arm_state=lambda: None,
            model=SimpleNamespace(opt=SimpleNamespace(timestep=0.1)),
            _control_decimation=1,
        )
        self.per_world_metric_keys = {"ever_success"}
        self.randomization = [{} for _ in range(size)]
        self.qpos = np.zeros((size, 1))
        self.result = SimpleNamespace(
            reward=np.zeros(size),
            success=np.zeros(size, bool),
            metrics={"ever_success": np.zeros(size, bool), "names": ["object"]},
        )

    def reset(self, seeds, options):
        """Start fake scenes at the requested seeds."""
        self.seeds = seeds
        self.step_count = 0
        return self.get_obs()

    def get_obs(self):
        """Expose the state, including simulated divergence."""
        return {
            "state": self.qpos.copy(),
            "images": {"top": np.zeros((self.size, 3, 2, 2), np.uint8)},
            "prompt": ["test"] * self.size,
        }

    def render_cameras(self):
        """Return blank test frames."""
        return self.get_obs()["images"]

    def evaluate(self):
        """Return shared mutable result arrays."""
        return self.result

    def step(self, actions):
        """Complete or diverge world 123 while other worlds continue."""
        self.step_count += 1
        self.result.reward[:] = self.step_count / 10
        self.result.success[:] = False
        self.result.metrics["ever_success"][:] = False
        for i, seed in enumerate(self.seeds):
            if seed == 123:
                if self.diverge:
                    self.qpos[i] = np.nan
                elif self.step_count == 1:
                    self.result.reward[i] = 1
                    self.result.success[i] = True
                    self.result.metrics["ever_success"][i] = True
        return self.result


class FakePolicy:
    """Record calls and emit fixed actions so rollout bookkeeping is observable."""

    chunk_length, action_dim, max_prefix_length = 4, 1, 3
    model_config = SimpleNamespace(camera_keys=("top",))

    def __init__(self):
        """Collect policy calls for assertions."""
        self.calls = []

    def infer(self, obs, **kwargs):
        """Emit distinct prefix and executed action positions."""
        self.calls.append((obs, kwargs))
        assert np.isfinite(obs["state"]).all()
        return np.broadcast_to(np.arange(4, dtype=np.float32)[None, :, None], (len(obs["state"]), 4, 1)).copy()


def arguments(size=2):
    """A horizon ending partway through the third chunk."""
    return SimpleNamespace(
        parallel_worlds=size,
        seed=123,
        policy_seed=7,
        randomization=None,
        task="test",
        execute_chunk_dim=2,
        num_chunks=None,
        timeout_seconds=0.45,
        prefix_length=1,
        video_every_n_actions=2,
    )


class BatchedEvaluationTest(unittest.TestCase):
    """Verify batching without requiring MuJoCo or a GPU."""

    def test_early_completion_and_partial_timeout(self):
        """One world freezes while another continues to its exact action budget."""
        frames = [[], []]
        videos = [SimpleNamespace(append_data=frames[i].append) for i in range(2)]
        policy = FakePolicy()
        worlds = rollout_batch(FakeEnv(2), policy, arguments(), 0, videos)
        self.assertEqual([w["steps"] for w in worlds], [1, 5])
        self.assertEqual([w["success"] for w in worlds], [True, False])
        self.assertEqual([w["reward"] for w in worlds], [1, 0.5])
        self.assertTrue(worlds[0]["final_task_eval"]["ever_success"])
        self.assertEqual([len(w["chunk_metrics"]) for w in worlds], [1, 3])
        self.assertEqual([len(f) for f in frames], [2, 4])
        np.testing.assert_array_equal(policy.calls[1][1]["action_prefix"][1], [[2]])

    def test_divergence_isolated(self):
        """Diverged states never enter subsequent inference or become successes."""
        policy = FakePolicy()
        worlds = rollout_batch(FakeEnv(2, diverge=True), policy, arguments(), 0, [None, None])
        self.assertTrue(worlds[0]["diverged"])
        self.assertFalse(worlds[0]["success"])
        self.assertEqual(worlds[0]["steps"], 1)
        self.assertEqual(worlds[1]["steps"], 5)
        self.assertEqual(policy.calls[1][0]["state"][0, 0], 0)

    def test_noise_independent_of_batch_width_and_early_stop(self):
        """The same global world gets identical noise alone or beside a finished world."""
        batched, single = FakePolicy(), FakePolicy()
        rollout_batch(FakeEnv(2), batched, arguments(), 0, [None, None])
        rollout_batch(FakeEnv(1), single, arguments(1), 1, [None])
        for (_, left), (_, right) in zip(batched.calls, single.calls):
            np.testing.assert_array_equal(left["noise"][1], right["noise"][0])

    def test_cli_restrictions(self):
        """Reject partial batches and non-Warp rendering explicitly."""
        for count, width, backend in [(3, 2, "mjwarp"), (2, 2, "mujoco"), (2, -1, "mjwarp")]:
            with self.assertRaises(ValueError):
                validate_parallel(SimpleNamespace(num_worlds=count, parallel_worlds=width, camera_backend=backend))

    def test_batched_wrapper_matches_individual_preprocessing(self):
        """Each batch element retains its own prompt, state, prefix, and image."""
        policy = DiTInferencePolicy.__new__(DiTInferencePolicy)
        policy.model_config = ConfigDict({"state_dim": 2, "camera_keys": ("top",)})
        policy.chunk_length, policy.action_dim, policy.max_prefix_length = 4, 2, 3
        policy.norm_preset, policy.diffusion_steps = "imagenet", 10
        policy.norm_stats = {k: {"mean": np.array([3, 5]), "std": np.array([2, 4])} for k in ("state", "actions")}
        captured = []
        prompts_seen = []
        policy.embedder = SimpleNamespace(
            encode=lambda prompts: prompts_seen.append(prompts) or np.zeros((len(prompts), 512))
        )

        def sample(batch, prefix, **kwargs):
            captured.append(batch)
            return prefix

        policy._sample_rtc_fn = sample
        states = np.array([[5, 9], [7, 13]], np.float32)
        images = np.stack([np.zeros((3, 168, 224), np.uint8), np.full((3, 168, 224), 255, np.uint8)])
        prefix = np.array([[[7, 13]], [[9, 17]]], np.float32)
        actions = policy.infer(
            {"state": states, "images": {"top": images}, "prompt": ["a", "b"]},
            noise=np.zeros((2, 4, 2)),
            action_prefix=prefix,
            prefix_length=1,
        )
        batch = captured[0]
        self.assertEqual(actions.shape, (2, 4, 2))
        np.testing.assert_allclose(actions[:, :1], prefix, atol=2e-6)
        self.assertEqual(prompts_seen[0], ["a", "b"])
        for i in range(2):
            policy.infer(
                {"state": states[i], "images": {"top": images[i]}, "prompt": ["a", "b"][i]},
                noise=np.zeros((4, 2)),
                action_prefix=prefix[i],
                prefix_length=1,
            )
            np.testing.assert_allclose(captured[-1]["images"]["top"][0], batch["images"]["top"][i], atol=1e-6)
            np.testing.assert_array_equal(captured[-1]["state"][0], batch["state"][i])


if __name__ == "__main__":
    unittest.main()
