"""Check inference units and synchronous rollout action alignment."""

import dataclasses
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from flax import nnx
from ml_collections import ConfigDict

from eval.abc_policy import DiTActor, DiTInferencePolicy
from eval.environments import ABCBackend, SimulationEnv, resolve_horizon, rollout_over
from eval.evaluation import rollout
from eval_sim import jsonable


def rollout_world(raw, policy, args, seed):
    """Drive the shared evaluator through the CPU adapter using scalar test policies."""

    def infer(obs, **kwargs):
        scalar = {
            "state": obs["state"][0],
            "images": {k: v[0] for k, v in obs["images"].items()},
            "prompt": obs["prompt"][0],
        }
        kwargs["noise"] = kwargs["noise"][0]
        if kwargs["action_prefix"] is not None:
            kwargs["action_prefix"] = kwargs["action_prefix"][0]
        return policy.infer(scalar, **kwargs)[None]

    batched = SimpleNamespace(
        infer=infer, chunk_length=policy.chunk_length, action_dim=policy.action_dim, trained_max_prefix=8
    )
    env = SimulationEnv(
        ABCBackend(raw),
        task=args.task,
        execute_chunk_dim=args.execute_chunk_dim,
        num_chunks=args.num_chunks,
        timeout_seconds=args.timeout_seconds,
    )
    actor = DiTActor(batched, execute_chunk_dim=args.execute_chunk_dim, prefix_length=args.prefix_length)
    return rollout(
        actor,
        env,
        seeds=[seed],
        episode_indices=[0],
        carry_init_fn=actor.initialize_carry if args.prefix_length else None,
    )[0]


class EvaluationTest(unittest.TestCase):
    """Exercise the adapter contract without allocating a full DiT."""

    def test_parameter_only_checkpoint(self):
        """Converted exports omit RNGs; shape-only initialization must fill them."""

        class TinyPolicy(nnx.Module):
            def __init__(self, seed, config):
                self.rngs = nnx.Rngs(params=seed, training=seed, sampling=seed)
                self.weight = nnx.Param(jnp.array(0.0))

            def sample_actions(self, batch, num_steps, noise):
                return noise * 0 + self.weight.value

            def sample_actions_rtc(self, batch, action_prefix, prefix_length, num_steps, noise):
                return action_prefix

        model = TinyPolicy(0, None)
        model.weight.value = jnp.array(2.0)
        config = {
            "state_dim": 2,
            "action_dim": 2,
            "chunk_length": 4,
            "camera_keys": ["top"],
            "vision_backbone": "dinov3",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (path / "model.pkl").open("wb") as file:
                pickle.dump({"model_config": config, "state": nnx.state(model, nnx.Param)}, file)
            stats = {key: {"mean": [0, 0], "std": [1, 1]} for key in ("state", "actions")}
            (path / "norm_stats.json").write_text(json.dumps(stats))
            embedder = SimpleNamespace(encode=lambda prompts: np.zeros((1, 512), np.float32))
            with (
                patch("eval.abc_policy.DiTPolicy", TinyPolicy),
                patch("eval.abc_policy.CLIPTextEmbedder", return_value=embedder),
            ):
                policy = DiTInferencePolicy(path / "model.pkl")
                actions = policy.infer(
                    {"state": np.zeros(2), "images": {"top": np.zeros((3, 224, 224), np.uint8)}, "prompt": "test"}
                )
            np.testing.assert_allclose(actions, 2, atol=3e-6)

    def test_wrapper_normalization_and_prefix(self):
        """Physical prefixes round-trip and camera/state inputs match training."""
        policy = DiTInferencePolicy.__new__(DiTInferencePolicy)
        policy.model_config = ConfigDict({"state_dim": 2, "camera_keys": ("top",)})
        policy.chunk_length, policy.action_dim = 4, 2
        policy.trained_max_prefix = 3
        policy.diffusion_steps = 10
        policy.norm_preset = "imagenet"
        policy.norm_stats = {
            "state": {"mean": np.array([1, 2]), "std": np.array([2, 4])},
            "actions": {"mean": np.array([3, 5]), "std": np.array([2, 3])},
        }
        policy.embedder = SimpleNamespace(encode=lambda prompts: np.ones((1, 512), np.float32))
        captured = {}

        def sample(batch, prefix, **kwargs):
            captured.update(batch=batch, prefix=prefix, kwargs=kwargs)
            return prefix

        policy._sample_rtc = sample
        result = policy.infer(
            {"state": np.array([5, 10]), "images": {"top": np.zeros((3, 168, 224), np.uint8)}, "prompt": "test"},
            noise=np.zeros((4, 2)),
            action_prefix=np.array([[7, 11], [9, 14]]),
            prefix_length=2,
        )
        np.testing.assert_allclose(captured["batch"]["state"], [[2, 2]], atol=2e-6)
        self.assertEqual(captured["batch"]["images"]["top"].shape, (1, 224, 224, 3))
        np.testing.assert_allclose(result[:2], [[7, 11], [9, 14]], atol=2e-6)
        with self.assertRaises(ValueError):
            policy.infer({}, prefix_length=3)

    def test_executed_prefix_alignment_and_progress(self):
        """Skip the prefix slots and carry the executed tail into the next call."""
        calls, executed = [], []
        obs = {"state": np.array([10.0]), "images": {}, "prompt": "test"}

        def infer(observation, **kwargs):
            calls.append(kwargs)
            return np.arange(5, dtype=np.float32)[:, None] + 10 * (len(calls) - 1)

        def evaluate():
            return {"success": False, "ever_success": False, "reward": 1.0 if len(executed) == 1 else 0.0}

        env = SimpleNamespace(
            env=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=0.1)), _control_decimation=1),
            forget_arm_state=lambda: None,
            reset=lambda **kw: obs,
            obs=lambda: obs,
            evaluate=evaluate,
            step_one=lambda action: executed.append(float(action[0])),
            randomization={},
        )
        policy = SimpleNamespace(infer=infer, chunk_length=5, action_dim=1)
        args = SimpleNamespace(
            task="test", timeout_seconds=None, randomization=None, prefix_length=2, num_chunks=2, execute_chunk_dim=3
        )
        result = rollout_world(env, policy, args, 123)
        self.assertEqual(executed, [2, 3, 4, 12, 13, 14])
        np.testing.assert_array_equal(calls[0]["action_prefix"], [[10], [10]])
        np.testing.assert_array_equal(calls[1]["action_prefix"], [[3], [4]])
        self.assertEqual(result["max_reward"], 1)
        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["steps"], 6)

    def test_task_horizons(self):
        """Paper budgets use actual physics timing; CLI chunk overrides win."""
        bottles = resolve_horizon("put_plastic_bottles_in_bin", 0.034, 15)
        plates = resolve_horizon("load_plates_into_dish_rack", 0.034, 15)
        self.assertEqual(bottles.max_steps, 3530)
        self.assertEqual(plates.max_steps, 5295)
        self.assertLess(bottles.max_steps * 0.034 - 120, 0.034)
        self.assertEqual(resolve_horizon("turn_mug_right_side_up", 0.034, 15).max_chunks, 236)
        self.assertEqual(resolve_horizon("load_plates_into_dish_rack", 0.034, 15, num_chunks=60).max_steps, 900)
        self.assertEqual(resolve_horizon("load_plates_into_dish_rack", 0.1, 15, timeout_seconds=1).max_steps, 10)
        with self.assertRaises(ValueError):
            resolve_horizon("test", 0.034, 15, timeout_seconds=float("nan"))
        with self.assertRaises(ValueError):
            resolve_horizon("test", 0.034, 15, num_chunks=1, timeout_seconds=1)

    def test_timeout_truncates_final_chunk(self):
        """A short seconds budget stops inside a chunk at the control boundary."""
        executed = []
        obs = {"state": np.array([0.0]), "prompt": "test", "images": {}}
        env = SimpleNamespace(
            env=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=0.1)), _control_decimation=1),
            forget_arm_state=lambda: None,
            reset=lambda **kw: obs,
            obs=lambda: obs,
            evaluate=lambda: {"success": False, "ever_success": False, "reward": 0.0},
            step_one=lambda action: executed.append(action),
            randomization={},
        )
        policy = SimpleNamespace(chunk_length=5, action_dim=1, infer=lambda *a, **kw: np.ones((5, 1)))
        args = SimpleNamespace(
            task="test", randomization=None, prefix_length=0, num_chunks=None, timeout_seconds=0.25, execute_chunk_dim=2
        )
        result = rollout_world(env, policy, args, 123)
        self.assertEqual(len(executed), 3)
        self.assertEqual(len(result["chunk_metrics"]), 2)
        self.assertAlmostEqual(result["simulated_seconds"], 0.3)

    def test_randomization_serialization(self):
        """Simulator dataclasses can contain nested NumPy metadata."""

        @dataclasses.dataclass
        class Metadata:
            values: object

        encoded = json.dumps(Metadata(np.array([1, 2])), default=jsonable)
        self.assertEqual(json.loads(encoded), {"values": [1, 2]})

    def test_maintenance_termination(self):
        """A maintenance task must keep running while it is successful."""
        self.assertFalse(rollout_over({"ever_success": True, "ever_failed": False}))
        self.assertTrue(rollout_over({"ever_success": False, "ever_failed": True}))
        self.assertTrue(rollout_over({"ever_success": True}))


if __name__ == "__main__":
    unittest.main()
