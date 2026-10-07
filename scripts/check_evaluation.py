"""Check the public chunked-environment and evaluator contracts."""

import unittest
from unittest.mock import patch

import jax
import numpy as np

from eval.abc_policy import DiTActor
from eval.environments import ABCBackend, SimulationEnv
from eval.evaluation import EvaluationConfig, aggregate, evaluate, rollout
from eval.video import EpisodeVideos
from scripts.check_batched_eval import FakeEnv, FakePolicy


class EvaluationInterfaceTest(unittest.TestCase):
    """Check episode boundaries independently of model loading and rendering."""

    def make_env(self, *, timeout=0.25):
        """Use a one-step success beside a continuing world."""
        return SimulationEnv(
            ABCBackend(FakeEnv(2), num_envs=2, parallel=True), task="test", execute_chunk_dim=2, timeout_seconds=timeout
        )

    def test_termination_truncation_and_frozen_info(self):
        """Success is termination, the exact action budget is truncation."""
        env = self.make_env()
        obs, _info = env.reset(seed=[123, 124])
        self.assertEqual(obs["state"].shape, (2, 1))
        obs, _reward, terminated, truncated, first = env.step(np.ones((2, 2, 1)))
        np.testing.assert_array_equal(terminated, [True, False])
        self.assertFalse(truncated.any())
        self.assertEqual(first[0]["episode"]["steps"], 1)
        obs, _reward, terminated, truncated, final = env.step(np.ones((2, 2, 1)))
        np.testing.assert_array_equal(truncated, [False, True])
        self.assertEqual(final[1]["episode"]["steps"], 3)
        self.assertEqual(first[0], final[0])
        self.assertTrue((obs["state"] == 0).all())
        with self.assertRaises(RuntimeError):
            env.step(np.ones((2, 2, 1)))

    def test_success_at_timeout_is_termination(self):
        """An action that succeeds exactly at the budget still counts as success."""
        env = self.make_env(timeout=0.1)
        env.reset(seed=[123, 124])
        _, _, terminated, truncated, _ = env.step(np.ones((2, 2, 1)))
        np.testing.assert_array_equal(terminated, [True, False])
        np.testing.assert_array_equal(truncated, [False, True])

    def test_reset_required_and_action_shape(self):
        """Reject malformed chunks instead of silently skipping or overstepping."""
        env = self.make_env()
        with self.assertRaises(RuntimeError):
            env.step(np.ones((2, 2, 1)))
        with self.assertRaises(ValueError):
            env.reset(seed=[123])
        env.reset(seed=[123, 124])
        with self.assertRaises(ValueError):
            env.step(np.ones((2, 3, 1)))

    def test_cohorts_and_actor_reset(self):
        """Batch completion resets actor state and retains every selected seed."""
        policy = FakePolicy()
        actor = DiTActor(policy, execute_chunk_dim=2, prefix_length=1)
        records = evaluate(
            actor,
            self.make_env(),
            EvaluationConfig(num_episodes=4, seed=123),
            actor_seed=7,
            carry_init_fn=actor.initialize_carry,
        )
        self.assertEqual([r["world_seed"] for r in records], [123, 124, 125, 126])
        self.assertEqual([r["world_index"] for r in records], [0, 1, 2, 3])
        self.assertEqual(aggregate(records)["num_worlds"], 4)
        # First inference of the second cohort starts from reset state, not the previous chunk.
        np.testing.assert_array_equal(policy.calls[2][1]["action_prefix"], np.zeros((2, 1, 1)))
        with self.assertRaises(ValueError):
            evaluate(actor, self.make_env(), EvaluationConfig(num_episodes=3), carry_init_fn=actor.initialize_carry)

    def test_plain_stateless_actor(self):
        """A plain function using jitted sampling needs no actor attributes."""

        @jax.jit
        def sample(rng):
            return jax.vmap(lambda key: jax.random.normal(key, (2, 1)))(rng)

        def actor_fn(*, observations, rng):
            return sample(rng)

        records = evaluate(actor_fn, self.make_env(), EvaluationConfig(num_episodes=4, seed=123), actor_seed=42)
        self.assertEqual([r["steps"] for r in records], [1, 3, 3, 3])
        self.assertEqual([r["policy_seed"] for r in records], [[42, i] for i in range(4)])

    def test_generic_pytree_carry(self):
        """Carry resets for new cohorts and masks a completed slot before the next call."""
        initializations, calls = [], []

        def initialize(*, observations):
            initializations.append(observations)
            return {"memory": np.ones((2, 3)), "count": np.zeros(2, dtype=np.int32)}

        def actor_fn(*, observations, rng, carry):
            calls.append(carry)
            return np.ones((2, 2, 1)), jax.tree.map(lambda x: x + 1, carry)

        records = evaluate(
            actor_fn, self.make_env(), EvaluationConfig(num_episodes=4, seed=123), carry_init_fn=initialize
        )
        self.assertEqual(len(records), 4)
        self.assertEqual(len(initializations), 2)
        np.testing.assert_array_equal(calls[1]["memory"], [[0, 0, 0], [2, 2, 2]])
        np.testing.assert_array_equal(calls[1]["count"], [0, 1])
        np.testing.assert_array_equal(calls[2]["memory"], np.ones((2, 3)))
        np.testing.assert_array_equal(calls[2]["count"], [0, 0])

    def test_actor_seed_controls_sampling_keys(self):
        """Sampling keys repeat for the same seed and change with a new actor seed."""

        def collect(seed):
            keys = []

            def actor_fn(*, observations, rng):
                keys.append(np.asarray(jax.random.key_data(rng)))
                return np.ones((2, 2, 1))

            evaluate(actor_fn, self.make_env(), EvaluationConfig(num_episodes=2, seed=123), actor_seed=seed)
            return np.stack(keys)

        np.testing.assert_array_equal(collect(7), collect(7))
        self.assertFalse(np.array_equal(collect(7), collect(8)))

    def test_maintenance_failure(self):
        """Maintenance success continues until failure, even inside a chunk."""
        env = self.make_env()
        raw = env.backend.env
        original = raw.step
        raw.per_world_metric_keys.add("ever_failed")

        def step(actions):
            result = original(actions)
            result.metrics["ever_success"][:] = True
            result.metrics["ever_failed"] = np.full(2, raw.step_count == 2)
            return result

        raw.step = step
        env.reset(seed=[124, 125])
        _, _, terminated, truncated, info = env.step(np.ones((2, 2, 1)))
        self.assertTrue(terminated.all())
        self.assertFalse(truncated.any())
        self.assertEqual(info[0]["episode"]["steps"], 2)

    def test_callback_and_video_cleanup_on_failure(self):
        """Policy exceptions restore callbacks and close video resources."""
        env = self.make_env()
        callback = object()
        env.on_step = callback
        actor = DiTActor(FakePolicy(), execute_chunk_dim=2)
        with (
            patch.object(FakePolicy, "infer", side_effect=RuntimeError("policy failure")),
            self.assertRaisesRegex(RuntimeError, "policy failure"),
        ):
            rollout(actor, env, seeds=[123, 124], episode_indices=[0, 1])
        self.assertIs(env.on_step, callback)
        with patch("imageio.v2.get_writer") as writer:
            with self.assertRaisesRegex(RuntimeError, "policy failure"), EpisodeVideos("/tmp", [0, 1], ()):
                raise RuntimeError("policy failure")
            self.assertEqual(writer.return_value.close.call_count, 2)


if __name__ == "__main__":
    unittest.main()
