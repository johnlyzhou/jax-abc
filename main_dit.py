"""Run offline imitation learning."""

import glob
import json
import os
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
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from ml_collections import config_flags

from agents.dit import DiTPolicy
from datasets.abc_utils import make_dataloaders
from utils.loggers import CsvLogger, get_exp_name, get_flag_dict, setup_wandb
from utils.train_state import TrainState, restore_trainstate, save_latest_trainstate, save_model, save_trainstate

FLAGS = flags.FLAGS

flags.DEFINE_bool("test", False, "Test mode.")

flags.DEFINE_string("project", "ABC-DiT", "WandB project name.")
flags.DEFINE_string("run_group", "Debug", "WandB run group.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")
flags.DEFINE_string("restore_path", None, "Restore path.")
flags.DEFINE_integer("restore_epoch", None, "Restore epoch.")

flags.DEFINE_integer("train_steps", 200000, "Number of training steps.")
flags.DEFINE_integer("log_interval", 100, "Logging interval.")
flags.DEFINE_integer("latest_checkpoint_interval", 100000, "Rolling recovery-checkpoint interval.")
flags.DEFINE_integer("checkpoint_interval", 20000, "Periodic TrainState checkpoint interval.")
flags.DEFINE_integer("save_interval", None, "Saving interval for model params.")

flags.DEFINE_string("cache_root", str(Path(__file__).resolve().parent / "data"), "ABC dataset directory.")
flags.DEFINE_integer("batch_size", 90, "Global batch size across visible devices.")
flags.DEFINE_integer("num_workers", 0, "Number of ABC data-loading workers.")
flags.DEFINE_enum("mixture_preset", "bottles", ["bottles", "tshirt", "sim_task"], "ABC dataset mixture.")
flags.DEFINE_integer("val_batches", 4, "Number of validation batches per dataset component.")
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
    """Build ABC train/validation loaders and return their shared normalization stats.

    Keep native sampling, image augmentation, and backbone-specific normalization.
    Batches remain on the host with prompts separate, ready for text encoding
    before device placement. On resume, pass the restored step and norm_stats.
    """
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


def main(_):
    """Initialize DiT training and log periodic update metrics."""
    config = FLAGS.agent
    if FLAGS.log_interval <= 0:
        raise ValueError("log_interval must be positive")
    if FLAGS.latest_checkpoint_interval <= 0:
        raise ValueError("latest_checkpoint_interval must be positive")

    if FLAGS.restore_path is not None and FLAGS.restore_epoch is None:
        raise ValueError("--restore_epoch is required when --restore_path is set; use 0 for a latest/ checkpoint.")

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
        # FLAGS.agent is included in flags.json and checkpoint model_config.
        # TODO: Include flow/text-encoder settings once they are wired in.

    if FLAGS.checkpoint_interval is None:
        FLAGS.checkpoint_interval = FLAGS.train_steps

    if FLAGS.save_interval is None:
        FLAGS.save_interval = FLAGS.train_steps

    agent = DiTPolicy(FLAGS.seed, config)
    # TODO: Restore converted pretrained DINO weights before creating optimizer state.
    # TODO: Expose the backbone BF16 computation option and apply it before tracing.

    # Initialize train state.
    tx = agent.configure_optimizers()
    # TODO: Configure max_action_prefix, p_prefix_cond, and prefix_noise_scale in this loss callback.
    train_state = TrainState.create(agent, tx=tx, loss_fn=lambda model, batch: model(batch))
    norm_stats = None
    if FLAGS.restore_path is not None:
        train_state = restore_trainstate(train_state, FLAGS.restore_path, FLAGS.restore_epoch)
        train_state.update(agent)
        # The restore helper has verified that the path matches exactly one directory.
        restore_dir = Path(glob.glob(FLAGS.restore_path)[0])
        run_dir = restore_dir.parent if restore_dir.name == "latest" else restore_dir
        norm_stats = load_norm_stats(run_dir / "norm_stats.json")

    # Replicate model state and shard batches across visible devices.
    devices = jax.devices()
    # Batch divisibility is enforced by device_put below.
    if jax.process_count() != 1:
        raise ValueError("DiT training assumes one process owns all visible devices.")
    mesh = Mesh(devices, axis_names=("dp",))
    model_sharding = NamedSharding(mesh, PartitionSpec())
    data_sharding = NamedSharding(mesh, PartitionSpec("dp"))
    train_state = jax.device_put(train_state, model_sharding)
    print(f"Sharding across devices: {devices}")

    train_loader, val_loaders, norm_stats = prepare_dataset(
        config,
        cache_root=FLAGS.cache_root,
        batch_size=FLAGS.batch_size,
        train_steps=FLAGS.train_steps,
        seed=FLAGS.seed,
        num_workers=FLAGS.num_workers,
        mixture_preset=FLAGS.mixture_preset,
        val_batches=FLAGS.val_batches,
        mask_state_ratio=FLAGS.mask_state_ratio,
        resume_step=int(train_state.step),
        norm_stats=norm_stats,
    )
    print(f"Train batches: {len(train_loader)}")
    for name, loader in val_loaders.items():
        print(f"Validation batches ({name}): {len(loader)}")

    if not FLAGS.test:
        with open(os.path.join(FLAGS.save_dir, "norm_stats.json"), "w") as f:
            json.dump(jax.tree.map(lambda value: value.tolist(), norm_stats), f)

    # TODO: Construct the reference's cached CPU CLIPTextEmbedder once, outside the loop.

    # Train and validate without environment rollouts. Test mode logs only to the console.
    train_logger = None if FLAGS.test else CsvLogger(os.path.join(FLAGS.save_dir, "train.csv"))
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
        train_batch, prompts = next(train_iterator)
        # TODO: Encode prompts and attach task_vec_clip before device_put; the loss requires it.
        sharded_train_batch = jax.device_put(train_batch, data_sharding)
        train_state, update_info = train_state.train_step(sharded_train_batch)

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
                wandb.log(train_metrics, step=step)
                train_logger.log(train_metrics, step=step)

        # TODO: Periodically sync TrainState to agent, switch to eval, and log each validation split's loss.
        if not FLAGS.test and (step % FLAGS.latest_checkpoint_interval == 0 or step == FLAGS.train_steps):
            save_latest_trainstate(train_state, FLAGS.save_dir)

        if not FLAGS.test and (step % FLAGS.checkpoint_interval == 0 or step == FLAGS.train_steps):
            save_trainstate(train_state, FLAGS.save_dir, step)

        if not FLAGS.test and (step % FLAGS.save_interval == 0 or step == FLAGS.train_steps):
            train_state.update(agent)
            save_model(agent, FLAGS.save_dir, step)

    if train_logger is not None:
        train_logger.close()
        wandb.finish()


if __name__ == "__main__":
    app.run(main)
