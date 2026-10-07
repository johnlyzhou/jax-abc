"""JAX ABC inference and stateful action-chunk sampling for simulation evaluation."""

import json
import pickle
from pathlib import Path

import jax
import numpy as np
from abc_minimal.preprocess import (
    load_norm_stats,
    normalize,
    preset_for_backbone,
    resize_pad_normalize,
    resize_pad_normalize_batch,
    unnormalize,
)
from flax import nnx
from ml_collections import ConfigDict

from agents.dit import DiTPolicy
from networks.clip import CLIPTextEmbedder
from utils.nnx_utils import module_jit
from utils.train_state import restore_model_state


class DiTInferencePolicy:
    """Single or batched inference with raw CHW images and physical-unit actions."""

    def __init__(
        self,
        checkpoint,
        *,
        norm_stats_path=None,
        clip_checkpoint="checkpoints/clip_vitb32_text_nnx.pkl",
        clip_bpe="cache/clip/bpe_simple_vocab_16e6.txt.gz",
        diffusion_steps=10,
        seed=0,
    ):
        """Load a model export or full TrainState, without initializing an optimizer."""
        if diffusion_steps <= 0:
            raise ValueError("diffusion_steps must be positive")
        path = Path(checkpoint).expanduser().resolve()
        with path.open("rb") as file:
            saved = pickle.load(file)
        self.model_config = ConfigDict(saved["model_config"])
        self.source_step = int(saved.get("step", saved.get("source_step", 0)))
        self.sim_prompt_map = saved.get("sim_prompt_map", {})
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            self.sim_prompt_map = json.loads(sidecar.read_text()).get("sim_prompt_map", self.sim_prompt_map)
        if norm_stats_path is None:
            norm_stats_path = path.parent / "norm_stats.json"
            if not norm_stats_path.exists() and path.parent.name == "latest":
                norm_stats_path = path.parent.parent / "norm_stats.json"
        self.norm_stats_path = Path(norm_stats_path).expanduser().resolve()
        self.norm_stats = load_norm_stats(self.norm_stats_path)
        self.norm_preset = preset_for_backbone(self.model_config.vision_backbone)
        self.chunk_length = self.model_config.chunk_length
        self.action_dim = self.model_config.action_dim
        self.trained_max_prefix = self.model_config.get("max_action_prefix", 0)
        # Shape-only construction avoids allocating random full-model weights.
        model = nnx.eval_shape(lambda: DiTPolicy(seed, self.model_config))
        # Converted exports contain parameters/constants only, leaving abstract
        # RNGs from eval_shape. Materialize those before restoring any saved RNGs.
        nnx.reseed(model, params=seed, training=seed, sampling=seed)
        restore_model_state(model, saved["state"])
        del saved
        nnx.update(model, jax.device_put(nnx.state(model)))
        model.eval()
        self._sample = module_jit(model.sample_actions, static_argnames=("num_steps",))
        self._sample_rtc = module_jit(model.sample_actions_rtc, static_argnames=("prefix_length", "num_steps"))
        self.embedder = CLIPTextEmbedder(clip_checkpoint, clip_bpe)
        self.diffusion_steps = diffusion_steps
        # Explicit host noise avoids reusing the frozen RNG in module_jit.
        self.rng = np.random.default_rng(seed)

    def infer(self, obs, noise=None, action_prefix=None, prefix_length=0):
        """Return physical-unit actions, shaped (T, A) or (B, T, A).

        Batched observations contain states (B, S), images (B, C, H, W), and
        either one prompt or a prompt per world. NumPy and Torch CUDA images
        are accepted; preprocessing currently transfers pixels through the CPU.
        Prefixes must match the observation's batch shape and use physical units.
        """
        from eval.environments import as_numpy

        prefix_length = int(prefix_length)
        if not 0 <= prefix_length <= self.chunk_length:
            raise ValueError("prefix_length must be between zero and chunk_length")
        if prefix_length and prefix_length >= self.trained_max_prefix:
            raise ValueError("prefix_length exceeds the checkpoint's exclusive training bound")
        state = as_numpy(obs["state"]).astype(np.float32)
        batched = state.ndim == 2
        if state.ndim not in (1, 2) or state.shape[-1] != self.model_config.state_dim or not np.isfinite(state).all():
            raise ValueError("Expected finite state shaped (state_dim,) or (batch, state_dim)")
        states = state if batched else state[None]
        size = len(states)
        if size == 0:
            raise ValueError("Observation batch must be nonempty")
        prompt = obs["prompt"]
        prompts = [prompt] * size if isinstance(prompt, str) else list(prompt)
        if len(prompts) != size or any(not isinstance(p, str) for p in prompts):
            raise ValueError("Expected one prompt string per world")
        images = {}
        for camera in self.model_config.camera_keys:
            raw = as_numpy(obs["images"][camera])
            if batched:
                if raw.ndim != 4 or raw.shape[:2] != (size, 3):
                    raise ValueError(f"Expected {camera} images shaped (batch, 3, height, width)")
                images[camera] = resize_pad_normalize_batch(raw, preset=self.norm_preset).numpy().transpose(0, 2, 3, 1)
            else:
                if raw.ndim != 3 or raw.shape[0] != 3:
                    raise ValueError(f"Expected {camera} image shaped (3, height, width)")
                images[camera] = resize_pad_normalize(raw, preset=self.norm_preset).numpy().transpose(1, 2, 0)[None]
        batch = {
            "state": normalize(states, self.norm_stats["state"]),
            "images": images,
            "task_vec_clip": self.embedder.encode(prompts),
        }
        action_shape = (self.chunk_length, self.action_dim)
        shape = (size, *action_shape) if batched else action_shape
        noise = (
            self.rng.standard_normal(shape, dtype=np.float32) if noise is None else as_numpy(noise).astype(np.float32)
        )
        if noise.shape != shape or not np.isfinite(noise).all():
            raise ValueError(f"noise must be finite with shape {shape}")
        noise_batch = noise if batched else noise[None]
        if prefix_length:
            prefix = as_numpy(action_prefix).astype(np.float32)
            short_shape = (size, prefix_length, self.action_dim) if batched else (prefix_length, self.action_dim)
            if prefix.shape not in (short_shape, shape) or not np.isfinite(prefix).all():
                raise ValueError(
                    "A finite action_prefix with matching batch and prefix length (or full chunk) is required"
                )
            prefix_batch = prefix if batched else prefix[None]
            padded = np.zeros((size, *action_shape), dtype=np.float32)
            padded[:, :prefix_length] = prefix_batch[:, :prefix_length]
            actions = self._sample_rtc(
                batch,
                normalize(padded, self.norm_stats["actions"]),
                prefix_length=prefix_length,
                num_steps=self.diffusion_steps,
                noise=noise_batch,
            )
        else:
            actions = self._sample(batch, num_steps=self.diffusion_steps, noise=noise_batch)
        actions = unnormalize(np.asarray(jax.device_get(actions)), self.norm_stats["actions"]).astype(np.float32)
        if actions.shape != (size, *action_shape) or not np.isfinite(actions).all():
            raise ValueError("Policy produced invalid actions")
        return actions if batched else actions[0]


class DiTActor:
    """Adapt DiT inference to the evaluator's callable and optional-carry API."""

    def __init__(self, policy: DiTInferencePolicy, *, execute_chunk_dim: int = 15, prefix_length: int = 0):
        """Validate the DiT-specific prediction and executed-prefix alignment."""
        if execute_chunk_dim <= 0 or prefix_length < 0:
            raise ValueError("execute_chunk_dim must be positive and prefix_length nonnegative")
        if prefix_length > execute_chunk_dim or prefix_length + execute_chunk_dim > policy.chunk_length:
            raise ValueError("Require prefix_length <= execute_chunk_dim and their sum <= chunk_length")
        if prefix_length and prefix_length >= policy.trained_max_prefix:
            raise ValueError("prefix_length exceeds the checkpoint's exclusive training bound")
        self.policy, self.execute_chunk_dim = policy, execute_chunk_dim
        self.prefix_length = prefix_length

    def initialize_carry(self, *, observations):
        """Initialize the historical action prefix from each world's robot state."""
        return np.repeat(np.asarray(observations["state"])[:, None, :], self.prefix_length, axis=1)

    def __call__(self, *, observations, rng, carry=None):
        """Sample a prediction and return only the physical actions to execute.

        rng is a batch of JAX keys. With a nonzero prefix, carry contains the
        previous executed tail and the return value includes the updated tail.
        The stateless, zero-prefix path returns actions alone.
        """
        if self.prefix_length and carry is None:
            raise ValueError("Prefix-conditioned DiT requires initialize_carry as carry_init_fn")
        noise = jax.vmap(
            lambda key: jax.random.normal(
                key, (self.policy.chunk_length, self.policy.action_dim), dtype=jax.numpy.float32
            )
        )(rng)
        actions = self.policy.infer(
            observations,
            noise=np.asarray(jax.device_get(noise)),
            action_prefix=carry if self.prefix_length else None,
            prefix_length=self.prefix_length,
        )
        executed = actions[:, self.prefix_length : self.prefix_length + self.execute_chunk_dim]
        if self.prefix_length:
            return executed, executed[:, -self.prefix_length :].copy()
        return executed
