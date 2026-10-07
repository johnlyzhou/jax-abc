"""Translate ABC simulator observations into JAX DiT inference inputs."""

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
    unnormalize,
)
from flax import nnx
from ml_collections import ConfigDict

from agents.dit import DiTPolicy
from networks.clip import CLIPTextEmbedder
from utils.nnx_utils import module_jit
from utils.train_state import restore_model_state


class JaxInferencePolicy:
    """Single-world inference with raw CHW images and physical-unit actions."""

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
        """Return a physical-unit (chunk_length, action_dim) NumPy action chunk.

        Prefix actions use physical units. They can be provided as a short
        prefix or a full chunk; only the first prefix_length positions matter.
        """
        prefix_length = int(prefix_length)
        if not 0 <= prefix_length <= self.chunk_length:
            raise ValueError("prefix_length must be between zero and chunk_length")
        if prefix_length and prefix_length >= self.trained_max_prefix:
            raise ValueError("prefix_length exceeds the checkpoint's exclusive training bound")
        state = np.asarray(obs["state"], dtype=np.float32)
        if state.shape != (self.model_config.state_dim,):
            raise ValueError(f"Expected single-world state shape {(self.model_config.state_dim,)}, got {state.shape}")
        batch = {
            "state": normalize(state, self.norm_stats["state"])[None],
            "images": {
                camera: resize_pad_normalize(obs["images"][camera], preset=self.norm_preset)
                .numpy()
                .transpose(1, 2, 0)[None]
                for camera in self.model_config.camera_keys
            },
            "task_vec_clip": self.embedder.encode([obs["prompt"]]),
        }
        shape = (self.chunk_length, self.action_dim)
        noise = self.rng.standard_normal(shape, dtype=np.float32) if noise is None else np.asarray(noise, np.float32)
        if noise.shape != shape or not np.isfinite(noise).all():
            raise ValueError(f"noise must be finite with shape {shape}")
        if prefix_length:
            prefix = np.asarray(action_prefix, dtype=np.float32)
            if prefix.shape not in ((prefix_length, self.action_dim), shape) or not np.isfinite(prefix).all():
                raise ValueError("A finite action_prefix with prefix_length rows (or a full chunk) is required")
            padded = np.zeros(shape, dtype=np.float32)
            padded[:prefix_length] = prefix[:prefix_length]
            actions = self._sample_rtc(
                batch,
                normalize(padded, self.norm_stats["actions"])[None],
                prefix_length=prefix_length,
                num_steps=self.diffusion_steps,
                noise=noise[None],
            )
        else:
            actions = self._sample(batch, num_steps=self.diffusion_steps, noise=noise[None])
        actions = unnormalize(np.asarray(jax.device_get(actions))[0], self.norm_stats["actions"]).astype(np.float32)
        if actions.shape != shape or not np.isfinite(actions).all():
            raise ValueError("Policy produced invalid actions")
        return actions
