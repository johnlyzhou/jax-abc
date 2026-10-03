import glob
import json
import os
import pickle
import time
from pathlib import Path

import jax
import ml_collections
import torch
import tqdm
import wandb
from abc_minimal.config import TrainConfig as ABCTrainConfig
from abc_minimal.preprocess import load_norm_stats
from absl import app, flags
from flax import nnx
from jax import numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from ml_collections import config_flags

from agents.dit import DiTPolicy
from datasets.abc_utils import make_dataloaders
from networks.clip import CLIPTextEmbedder
from utils.loggers import CsvLogger, get_exp_name, get_flag_dict, setup_wandb
from utils.train_state import (
    GradAccTrainState,
    restore_model_state,
    restore_trainstate,
    save_latest_trainstate,
    save_model,
    save_trainstate,
)

FLAGS = flags.FLAGS

flags.DEFINE_bool("test", False, "Test mode.")

flags.DEFINE_string("project", "ABC-DiT", "WandB project name.")
flags.DEFINE_string("run_group", "Debug", "WandB run group.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")
flags.DEFINE_string("restore_path", None, "Full TrainState checkpoint directory path.")
flags.DEFINE_integer("restore_epoch", None, "Epoch of TrainState checkpoint to restore.")
flags.DEFINE_string("restore_model_path", None, "Model-only checkpoint file path.")

flags.DEFINE_integer("train_steps", 200000, "Number of training steps.")
flags.DEFINE_integer("log_interval", 100, "Logging interval.")
flags.DEFINE_integer("validation_interval", 1000, "Validation loss interval; zero disables validation.")
flags.DEFINE_integer("latest_checkpoint_interval", 100000, "Rolling recovery-checkpoint interval.")
flags.DEFINE_integer("checkpoint_interval", 20000, "Periodic TrainState checkpoint interval.")
flags.DEFINE_integer("save_interval", None, "Saving interval for model params.")

flags.DEFINE_string("dino_ckpt", "checkpoints/dinov3_vitb16_nnx.pkl", "Converted DINO checkpoint")
flags.DEFINE_string("clip_ckpt", "checkpoints/clip_vitb32_text_nnx.pkl", "Converted CLIP text checkpoint.")
flags.DEFINE_string("clip_bpe_path", "cache/clip/bpe_simple_vocab_16e6.txt.gz", "CLIP BPE vocabulary path.")

flags.DEFINE_integer("batch_size", 4096, "Global batch size per optimizer update, including accumulation.")
flags.DEFINE_integer("batch_size_per_device", 64, "Microbatch size per GPU.")
flags.DEFINE_integer("num_workers", 16, "Number of ABC data-loading workers.")
flags.DEFINE_integer("val_batches", 4, "Number of validation batches per dataset component.")

flags.DEFINE_string("cache_root", str(Path(__file__).resolve().parent / "data"), "ABC dataset directory.")
flags.DEFINE_enum("mixture_preset", "bottles", ["bottles", "tshirt", "sim_task"], "ABC dataset mixture.")
flags.DEFINE_float("mask_state_ratio", 0.1, "Probability of masking proprioceptive state during training.")

config_flags.DEFINE_config_file("agent", "agents/dit.py", lock_config=False)


def prepare_dataset(
    config: ml_collections.ConfigDict,
    *,
    cache_root: str,
    batch_size: int,
    train_steps: int,
    seed: int,
    num_workers: int = 0,
    mixture_preset: str = "bottles",
    val_batches: int = 4,
    mask_state_ratio: float = 0.1,
    resume_step: int = 0,
    norm_stats: dict | None = None,
):
    """Build ABC train/validation loaders and return their shared normalization stats."""

    data_config = ABCTrainConfig(
        policy="dit",
        cache_root=str(Path(cache_root).expanduser()),
        batch_size=batch_size,
        train_steps=train_steps,
        seed=seed,
        num_workers=num_workers,
        mixture_preset=mixture_preset,
        val_batches=val_batches,
    )

    # The native loader only needs these architecture fields from its model config.
    for name in ("state_dim", "action_dim", "chunk_length", "camera_keys", "vision_backbone"):
        setattr(data_config.model, name, getattr(config, name))
    data_config.flow.mask_state_ratio = mask_state_ratio
    torch.manual_seed(seed)
    return make_dataloaders(data_config, norm_stats=norm_stats, resume_step=resume_step)


@jax.jit
def validation_step(train_state, batch):
    """Evaluate a batch and advance evaluation state using the cached model graph."""
    agent = nnx.merge(train_state.model_def, train_state.state)
    agent.eval()
    _, info = train_state.loss_fn(agent, batch, validation=True)
    return train_state.replace(state=nnx.state(agent)), info


def validate(train_state, val_loaders, text_embedder, data_sharding):
    """Average agent validation metrics over examples in each dataset split."""
    val_state = train_state  # Advance evaluation RNGs across batches without replacing the training state.
    metrics = {}
    for name, loader in val_loaders.items():
        totals = {}
        num_examples = 0
        for batch, prompts in loader:
            batch["task_vec_clip"] = text_embedder.encode(prompts)
            batch_size = batch["actions"].shape[0]
            val_state, info = validation_step(val_state, jax.device_put(batch, data_sharding))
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
    """Initialize DiT training and log periodic update metrics."""
    jax.config.update("jax_default_matmul_precision", "highest")  # Keep FP32 matmul/conv precision.
    config = FLAGS.agent
    if FLAGS.restore_path is not None and FLAGS.restore_model_path is not None:
        raise ValueError("Use either --restore_path to resume or --restore_model_path to fine-tune, not both.")

    # Set up loggers.
    if not FLAGS.test:
        exp_name = get_exp_name(FLAGS.seed)
        setup_wandb(
            project=FLAGS.project, group=FLAGS.run_group, name=exp_name, mode=os.environ.get("WANDB_MODE", "online")
        )

        FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
        os.makedirs(FLAGS.save_dir, exist_ok=True)
        flag_dict = get_flag_dict()
        with open(os.path.join(FLAGS.save_dir, "flags.json"), "w") as f:
            json.dump(flag_dict, f)

    if FLAGS.checkpoint_interval is None:
        FLAGS.checkpoint_interval = FLAGS.train_steps

    if FLAGS.save_interval is None:
        FLAGS.save_interval = FLAGS.train_steps

    # Initialize agent and restore pretrained model params or full TrainState checkpoint.
    agent = DiTPolicy(FLAGS.seed, config)

    norm_stats = None
    if FLAGS.restore_model_path is not None:
        model_path = Path(FLAGS.restore_model_path).expanduser()
        with model_path.open("rb") as checkpoint_file:
            model_checkpoint = pickle.load(checkpoint_file)
        restore_model_state(agent, model_checkpoint["state"])
        norm_stats = load_norm_stats(model_path.parent / "norm_stats.json")
        del model_checkpoint
        print(f"Loaded pretrained model weights from {model_path}.")
    elif FLAGS.restore_path is None and FLAGS.dino_ckpt:
        dino_path = Path(FLAGS.dino_ckpt).expanduser()
        with dino_path.open("rb") as checkpoint_file:
            dino_checkpoint = pickle.load(checkpoint_file)
        restore_model_state(agent.networks["img_backbone"].dinov3_model, dino_checkpoint["state"])
        del dino_checkpoint
        print(f"Loaded pretrained DINO weights from {dino_path}.")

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
        loss_fn=lambda model, batch, **kwargs: model(batch, **kwargs),
        axis_name="dp",
    )
    if FLAGS.restore_path is not None:
        train_state = restore_trainstate(train_state, FLAGS.restore_path, FLAGS.restore_epoch)
        train_state.update(agent)
        restore_dir = Path(glob.glob(FLAGS.restore_path)[0])
        run_dir = restore_dir.parent if restore_dir.name == "latest" else restore_dir
        norm_stats = load_norm_stats(run_dir / "norm_stats.json")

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
    )
    print(f"Train batches: {len(train_loader)}")
    for name, loader in val_loaders.items():
        print(f"Validation batches ({name}): {len(loader)}")

    if not FLAGS.test:
        with open(os.path.join(FLAGS.save_dir, "norm_stats.json"), "w") as f:
            json.dump(jax.tree.map(lambda value: value.tolist(), norm_stats), f)

    text_embedder = CLIPTextEmbedder(FLAGS.clip_ckpt, FLAGS.clip_bpe_path)

    # Train and validation loop.
    train_logger = None if FLAGS.test else CsvLogger(os.path.join(FLAGS.save_dir, "train.csv"))
    val_logger = None if FLAGS.test else CsvLogger(os.path.join(FLAGS.save_dir, "validation.csv"))
    first_time = time.time()
    last_time = time.time()
    start_step = int(jax.device_get(train_state.step))
    last_log_step = start_step
    train_iterator = iter(train_loader)

    for step in tqdm.tqdm(
        range(start_step + 1, FLAGS.train_steps + 1),
        total=FLAGS.train_steps,
        initial=start_step,
        smoothing=0.1,
        dynamic_ncols=True,
    ):
        microbatches = []
        for _ in range(accumulation_steps):
            train_batch, prompts = next(train_iterator)
            train_batch["task_vec_clip"] = text_embedder.encode(prompts)
            microbatches.append(jax.device_put(train_batch, data_sharding))
        train_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *microbatches)
        sharded_train_batch = jax.device_put(train_batch, accumulation_sharding)
        train_state, update_info = train_step(train_state, sharded_train_batch)

        metrics = {}
        if step % FLAGS.log_interval == 0 or step == FLAGS.train_steps:
            # Synchronize metrics before measuring elapsed time, since JAX dispatch is asynchronous.
            train_metrics = {f"training/{key}": float(value) for key, value in jax.device_get(update_info).items()}
            now = time.time()
            train_metrics["time/epoch_time"] = (now - last_time) / (step - last_log_step)
            train_metrics["time/total_time"] = now - first_time
            last_time = now
            last_log_step = step

            tqdm.tqdm.write(f"step {step}: " + " | ".join(f"{key}={value:.4g}" for key, value in train_metrics.items()))
            if train_logger is not None:
                metrics.update(train_metrics)
                train_logger.log(train_metrics, step=step)

        if FLAGS.validation_interval > 0 and (step % FLAGS.validation_interval == 0 or step == FLAGS.train_steps):
            val_metrics = validate(train_state, val_loaders, text_embedder, data_sharding)
            tqdm.tqdm.write(f"step {step}: " + " | ".join(f"{key}={value:.4g}" for key, value in val_metrics.items()))
            if val_logger is not None:
                metrics.update(val_metrics)
                val_logger.log(val_metrics, step=step)

        if not FLAGS.test and metrics:
            wandb.log(metrics, step=step)

        # Save rolling and periodic checkpoints and model exports.
        if not FLAGS.test and (step % FLAGS.latest_checkpoint_interval == 0 or step == FLAGS.train_steps):
            save_latest_trainstate(train_state, FLAGS.save_dir)

        if not FLAGS.test and (step % FLAGS.checkpoint_interval == 0 or step == FLAGS.train_steps):
            save_trainstate(train_state, FLAGS.save_dir, step)

        if not FLAGS.test and (step % FLAGS.save_interval == 0 or step == FLAGS.train_steps):
            train_state.update(agent)
            save_model(agent, FLAGS.save_dir, step)

    if train_logger is not None:
        train_logger.close()
        val_logger.close()
        wandb.finish()


if __name__ == "__main__":
    app.run(main)
