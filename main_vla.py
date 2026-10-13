"""Train ABC-VLA with host tokenization before compiled training and validation."""

import json
import os
import pickle
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

# Limit threads and memory per worker: glibc holds memory even when the dataloader workers free it, leading to OOMs.
for variable, default in {
    "MALLOC_ARENA_MAX": "2",
    "MALLOC_MMAP_THRESHOLD_": "131072",
    "MALLOC_TRIM_THRESHOLD_": "131072",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
}.items():
    os.environ.setdefault(variable, default)

import jax
import ml_collections
import numpy as np
import torch
import tqdm
from abc_minimal.config import PromptConfig as ABCPromptConfig
from abc_minimal.config import TrainConfig as ABCTrainConfig
from abc_minimal.preprocess import load_norm_stats
from absl import app, flags
from flax import nnx
from jax import numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from ml_collections import config_flags

from agents.vla import VLAPolicy
from datasets.abc_utils import MIXTURE_PRESETS, ABCDataLoader, DataMixture, make_dataloaders
from networks.gemma.config import get_config_for_4b
from networks.vla import GemmaVLABackbone
from utils.loggers import setup_training_logging
from utils.nnx_utils import load_pretrained_params
from utils.train_state import (
    GradAccTrainState,
    restore_model_state,
    restore_trainstate,
    save_final_trainstate,
    save_latest_trainstate,
    save_model,
    save_trainstate,
)

FLAGS = flags.FLAGS

flags.DEFINE_bool("test", False, "Test mode.")

flags.DEFINE_string("project", "ABC-VLA", "WandB project name.")
flags.DEFINE_string("run_group", "Debug", "WandB run group.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")
flags.DEFINE_string("restore_path", None, "Full TrainState checkpoint directory path.")
flags.DEFINE_integer("restore_epoch", None, "Epoch of TrainState checkpoint to restore.")
flags.DEFINE_bool("resume_wandb", True, "Reuse the W&B run and experiment directory on a full checkpoint restore.")
flags.DEFINE_string("restore_model_path", None, "Model-only checkpoint file path.")

flags.DEFINE_integer("train_steps", 200000, "Number of training steps.")
flags.DEFINE_integer("log_interval", 10, "Logging interval.")
flags.DEFINE_integer("validation_interval", 500, "Validation loss interval.")
flags.DEFINE_integer("latest_checkpoint_interval", 200, "Rolling recovery-checkpoint interval.")
flags.DEFINE_integer("checkpoint_interval", 0, "Periodic TrainState checkpoint interval.")
flags.DEFINE_integer("save_interval", 5000, "Model-only snapshot interval.")

flags.DEFINE_string("gemma_ckpt", None, "Converted NNX Gemma multimodal backbone checkpoint.")
flags.DEFINE_string("tokenizer_path", None, "Gemma SentencePiece model path; defaults to the reference package asset.")

flags.DEFINE_integer("batch_size", 4608, "Global batch size per optimizer update, including accumulation.")
flags.DEFINE_integer("batch_size_per_device", 128, "Microbatch size per GPU.")
flags.DEFINE_integer("num_workers", 16, "Number of ABC data-loading workers.")
flags.DEFINE_integer("val_batches", 4, "Number of validation batches per dataset component.")

flags.DEFINE_string("cache_root", str(Path(__file__).resolve().parent / "data"), "ABC dataset directory.")
flags.DEFINE_enum_class("mixture_preset", DataMixture.BOTTLES, DataMixture, "ABC dataset mixture.")
flags.DEFINE_float("mask_state_ratio", 0.1, "Probability of masking proprioceptive state during training.")

config_flags.DEFINE_config_file("agent", "agents/vla.py", lock_config=False)
config_flags.DEFINE_config_dict("prompt", ml_collections.ConfigDict(asdict(ABCPromptConfig())))


def tokenize_prompts(prompts: Sequence[str], backbone: GemmaVLABackbone):
    """Tokenize prompt text on the host without assembling the multimodal sequence.

    Args:
        prompts: One text prompt per example.
        backbone: Provides the tokenizer, prompt capacity, and reference whitespace convention.

    Returns:
        A dictionary containing prompt_token_ids of shape (B, prompt_capacity) and prompt_lengths of shape (B,).
        IDs include the reference's boundary whitespace, but no BOS, image, state, or action-start tokens.
    """
    tokenizer = backbone.tokenizer
    capacity = backbone.prompt_capacity
    input_ids = np.full((len(prompts), capacity), tokenizer.pad_id, dtype=np.int32)
    lengths = np.empty(len(prompts), dtype=np.int32)
    for index, prompt in enumerate(prompts):
        # Preserve the whitespace around prompt text in ABC's special-token-delimited sequence.
        text = (" " if backbone.config.proprio_token else "") + prompt.replace("_", " ") + " "
        token_ids = tokenizer.encode(text, bos=False, eos=False)
        length = len(token_ids)
        input_ids[index, :length] = token_ids
        lengths[index] = length
    return {"prompt_token_ids": input_ids, "prompt_lengths": lengths}


def prepare_dataset(
    config: ml_collections.ConfigDict,
    *,
    cache_root: str,
    batch_size: int,
    train_steps: int,
    seed: int,
    num_workers: int = 0,
    mixture_preset: DataMixture = DataMixture.BOTTLES,
    val_batches: int = 4,
    mask_state_ratio: float = 0.1,
    resume_step: int = 0,
    norm_stats: dict | None = None,
    prompt_config: ABCPromptConfig | None = None,
) -> tuple[ABCDataLoader, dict[str, ABCDataLoader], dict]:
    """Build ABC train/validation loaders and return their shared normalization stats."""
    preset = MIXTURE_PRESETS[mixture_preset]
    data_config = ABCTrainConfig(
        policy="vla",
        cache_root=str(Path(cache_root).expanduser()),
        batch_size=batch_size,
        train_steps=train_steps,
        seed=seed,
        num_workers=num_workers,
        mixture=list(preset.components),
        val_batches=val_batches,
        prompt=ABCPromptConfig() if prompt_config is None else prompt_config,
    )

    # Match the native loader's state/action dimensions, camera order, and image size.
    data_config.vla_model.camera_keys = tuple(config["camera_keys"])
    for name in ("state_dim", "action_dim", "chunk_length"):
        setattr(data_config.vla_model.dit, name, config["dit"][name])
    data_config.vla_model.backbone.image_size = config["backbone"]["image_size"]
    data_config.flow.mask_state_ratio = mask_state_ratio
    torch.manual_seed(seed)
    return make_dataloaders(
        data_config,
        norm_stats=norm_stats,
        resume_step=resume_step,
        uniform_frame_sampling=preset.uniform_frame_sampling,
    )


@jax.jit
def validation_step(train_state, batch):
    """Evaluate a batch and return advanced RNGs without copying model and optimizer buffers."""
    agent = nnx.merge(train_state.model_def, train_state.state)
    agent.eval()
    _, info = train_state.loss_fn(agent, batch, validation=True)
    return nnx.state(agent, nnx.RngState), info


def validate(train_state, val_loaders, backbone, data_sharding):
    """Average agent validation metrics over examples in each dataset split."""
    val_state = train_state  # Advance evaluation RNGs across batches without replacing the training state.
    metrics = {}
    for name, loader in val_loaders.items():
        totals = {}
        num_examples = 0
        for batch, prompts in loader:
            batch.update(tokenize_prompts(prompts, backbone))
            batch_size = batch["actions"].shape[0]
            rng_state, info = validation_step(val_state, jax.device_put(batch, data_sharding))
            _, other_state = val_state.state.split(nnx.RngState, ...)
            val_state = val_state.replace(state=nnx.State.merge(rng_state, other_state))
            for key, value in jax.device_get(info).items():
                totals[key] = totals.get(key, 0.0) + float(value) * batch_size
            num_examples += batch_size
        if num_examples == 0:
            tqdm.tqdm.write(f"Validation split {name} has no full batches; reporting NaN.")
            metrics[f"validation/{name}/loss"] = float("nan")
        else:
            metrics.update({f"validation/{name}/{key}": value / num_examples for key, value in totals.items()})
    return metrics


def main(_):
    """Initialize VLA training and log periodic update metrics."""
    jax.config.update("jax_default_matmul_precision", "highest")  # Keep FP32 matmul/conv precision.
    config = FLAGS.agent
    if FLAGS.restore_path is not None and FLAGS.restore_model_path is not None:
        raise ValueError("Use either --restore_path to resume or --restore_model_path to fine-tune, not both.")

    logging = setup_training_logging(FLAGS)

    if FLAGS.checkpoint_interval is None:
        FLAGS.checkpoint_interval = FLAGS.train_steps

    if FLAGS.save_interval is None:
        FLAGS.save_interval = FLAGS.train_steps

    # Initialize agent and restore pretrained model params or full TrainState checkpoint.
    gemma_config = get_config_for_4b(config["backbone"]["dtype"])
    if FLAGS.tokenizer_path is not None:
        gemma_config.tokenizer = str(Path(FLAGS.tokenizer_path).expanduser())
    agent = VLAPolicy(FLAGS.seed, config, gemma_config)

    norm_stats = None
    if FLAGS.restore_model_path is not None:
        model_path = Path(FLAGS.restore_model_path).expanduser()
        with model_path.open("rb") as checkpoint_file:
            model_checkpoint = pickle.load(checkpoint_file)
        restore_model_state(agent, model_checkpoint["state"])
        norm_stats = load_norm_stats(model_path.parent / "norm_stats.json")
        del model_checkpoint
        print(f"Loaded pretrained model weights from {model_path}.")
    elif FLAGS.restore_path is None and FLAGS.gemma_ckpt:
        gemma_path = Path(FLAGS.gemma_ckpt).expanduser()
        with gemma_path.open("rb") as checkpoint_file:
            gemma_checkpoint = pickle.load(checkpoint_file)
        load_pretrained_params(agent.networks["backbone"].gemma_model, gemma_checkpoint["state"])
        del gemma_checkpoint
        print(f"Loaded pretrained Gemma weights from {gemma_path}.")

    # Compute microbatch sizes and gradient accumulation steps.
    devices = jax.devices()
    microbatch_size = FLAGS.batch_size_per_device * len(devices)
    accumulation_steps = FLAGS.batch_size // microbatch_size
    global_batch_size = microbatch_size * accumulation_steps
    print(f"Microbatch size {microbatch_size} accumulated over {accumulation_steps} steps = {global_batch_size}.")
    assert global_batch_size == FLAGS.batch_size, f"Could not match requested batch size {FLAGS.batch_size}"

    # Initialize train state.
    tx = agent.configure_optimizers()
    train_state = GradAccTrainState.create(
        agent,
        tx=tx,
        filter_fn=agent.configure_filter(),
        loss_fn=lambda model, batch, **kwargs: model(batch, **kwargs),
        axis_name="dp",
    )
    if FLAGS.restore_path is not None:
        train_state = restore_trainstate(train_state, FLAGS.restore_path, FLAGS.restore_epoch)
        train_state.update(agent)
        norm_stats = load_norm_stats(logging.restore_directory / "norm_stats.json")

    # Replicate model state and shard batches across visible devices.
    mesh = Mesh(devices, axis_names=("dp",))
    model_sharding = NamedSharding(mesh, PartitionSpec())
    data_sharding = NamedSharding(mesh, PartitionSpec("dp"))
    accumulation_sharding = NamedSharding(mesh, PartitionSpec(None, "dp"))
    train_state = jax.device_put(train_state, model_sharding)

    # Explicitly define loss function and gradients *per-device*, then psum to sync gradients once per optimizer step.
    train_step = jax.jit(
        shard_map(
            lambda state, batch: state.train_step(batch),
            mesh=mesh,
            in_specs=(PartitionSpec(), PartitionSpec(None, "dp")),
            out_specs=(PartitionSpec(), PartitionSpec()),
            check_rep=False,
        ),
        donate_argnums=(0,),
    )
    print(f"Sharding across devices: {devices}")

    train_loader, val_loaders, norm_stats = prepare_dataset(
        config,
        cache_root=FLAGS.cache_root,
        batch_size=microbatch_size,
        train_steps=FLAGS.train_steps * accumulation_steps,
        seed=FLAGS.seed,
        num_workers=FLAGS.num_workers,
        mixture_preset=FLAGS.mixture_preset,
        val_batches=FLAGS.val_batches,
        mask_state_ratio=FLAGS.mask_state_ratio,
        resume_step=int(train_state.step) * accumulation_steps,
        norm_stats=norm_stats,
        prompt_config=ABCPromptConfig(**FLAGS.prompt.to_dict()),
    )
    print(f"Train batches: {len(train_loader)}")
    for name, loader in val_loaders.items():
        print(f"Validation batches ({name}): {len(loader)}")

    if not FLAGS.test:
        with open(os.path.join(FLAGS.save_dir, "norm_stats.json"), "w") as f:
            json.dump(jax.tree.map(lambda value: value.tolist(), norm_stats), f)

    backbone = agent.networks["backbone"]

    # Train and validation loop.
    start_step = int(jax.device_get(train_state.step))
    logging.start(start_step)
    train_iterator = iter(train_loader)

    for step in tqdm.tqdm(
        range(start_step + 1, FLAGS.train_steps + 1),
        total=FLAGS.train_steps,
        initial=start_step,
        smoothing=0.1,
        dynamic_ncols=True,
    ):
        # Training.
        microbatches = []
        for _ in range(accumulation_steps):
            train_batch, prompts = next(train_iterator)
            train_batch.update(tokenize_prompts(prompts, backbone))
            microbatches.append(jax.device_put(train_batch, data_sharding))
        train_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *microbatches)
        sharded_train_batch = jax.device_put(train_batch, accumulation_sharding)
        train_state, update_info = train_step(train_state, sharded_train_batch)

        # Logging and validation.
        metrics = {}
        if step % FLAGS.log_interval == 0 or step == FLAGS.train_steps:
            train_metrics = {f"training/{key}": float(value) for key, value in jax.device_get(update_info).items()}
            train_metrics.update(logging.time_metrics(step))

            tqdm.tqdm.write(f"step {step}: " + " | ".join(f"{key}={value:.4g}" for key, value in train_metrics.items()))
            metrics.update(train_metrics)

        if FLAGS.validation_interval > 0 and (step % FLAGS.validation_interval == 0 or step == FLAGS.train_steps):
            val_metrics = validate(train_state, val_loaders, backbone, data_sharding)
            tqdm.tqdm.write(f"step {step}: " + " | ".join(f"{key}={value:.4g}" for key, value in val_metrics.items()))
            metrics.update(val_metrics)

        logging.log(metrics, step=step)

        # Checkpointing.
        if not FLAGS.test:
            # Rolling recovery checkpoint.
            if step != FLAGS.train_steps and step % FLAGS.latest_checkpoint_interval == 0:
                save_latest_trainstate(train_state, FLAGS.save_dir)
            # Final checkpoint.
            if step == FLAGS.train_steps:
                save_final_trainstate(train_state, FLAGS.save_dir, step)
            # Periodic checkpoint.
            elif FLAGS.checkpoint_interval > 0 and step % FLAGS.checkpoint_interval == 0:
                save_trainstate(train_state, FLAGS.save_dir, step)

            # Periodic model-only snapshot.
            if step % FLAGS.save_interval == 0 or step == FLAGS.train_steps:
                train_state.update(agent)
                save_model(agent, FLAGS.save_dir, step)

    logging.close()


if __name__ == "__main__":
    app.run(main)
