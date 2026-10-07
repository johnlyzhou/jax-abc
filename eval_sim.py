"""Run synchronous ABC simulation evaluation on CPU MuJoCo or parallel MJWarp."""

import argparse
import dataclasses
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from eval.environments import make_env
from eval.evaluation import EvaluationConfig, aggregate, evaluate


def jsonable(value):
    """Convert simulator NumPy metadata for JSON output."""
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def repo_revision():
    """Record the evaluation checkout's commit and whether it has local changes."""
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {"repo_commit": None, "repo_dirty": None}
    return {"repo_commit": commit, "repo_dirty": bool(status.strip())}


def write_summary(out, args, policy, worlds, physics, revision):
    """Write scores, rollout settings, and the repository revision to summary.json."""
    episodes = [{k: v for k, v in w.items() if k not in {"randomization", "chunk_metrics", "horizon"}} for w in worlds]
    summary = {
        "format": "jax_abc_sim_eval/v2",
        **revision,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "source_step": policy.source_step,
        "task": args.task,
        "prompt": args.prompt,
        "protocol": "synchronous",
        "arm_reset": "upstream_batch_reset" if args.parallel_worlds else "home_each_trial",
        "config": {
            key: getattr(args, key)
            for key in (
                "seed",
                "policy_seed",
                "parallel_worlds",
                "execute_chunk_dim",
                "prefix_length",
                "diffusion_steps",
            )
        },
        "resolved_physics": physics,
        "resolved_horizon": worlds[0]["horizon"],
        **aggregate(episodes),
    }
    if args.randomization:
        summary["config"]["randomization"] = json.loads(args.randomization)
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, default=jsonable, indent=2) + "\n")
    temporary.replace(out / "summary.json")
    print(f"success_rate={summary['success_rate']}; wrote {out / 'summary.json'}", flush=True)
    return summary


def validate_parallel(args):
    """Reject incompatible batching settings before loading a checkpoint."""
    if args.parallel_worlds < 0:
        raise ValueError("parallel_worlds must be nonnegative")
    if args.parallel_worlds:
        if args.num_worlds % args.parallel_worlds:
            raise ValueError("num_worlds must be a multiple of parallel_worlds")
        if args.camera_backend != "mjwarp":
            raise ValueError("parallel_worlds requires --camera-backend mjwarp")


def parser():
    """Build the local evaluation CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", default="put_plastic_bottles_in_bin")
    p.add_argument("--prompt", help="Exact training prompt; overrides checkpoint prompt metadata")
    p.add_argument("--norm-stats-path")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--num-worlds", type=int, default=5)
    p.add_argument(
        "--parallel-worlds",
        type=int,
        default=0,
        help="MJWarp batch width; 0 uses sequential CPU physics. Must divide num-worlds.",
    )
    horizon = p.add_mutually_exclusive_group()
    horizon.add_argument("--num-chunks", type=int, help="Override the task timeout with an action-chunk budget")
    horizon.add_argument("--timeout-seconds", type=float, help="Override the task timeout in simulated seconds")
    p.add_argument("--execute-chunk-dim", type=int, default=15)
    p.add_argument(
        "--prefix-length",
        type=int,
        default=0,
        help="Historical executed-action prefix (default 0, matching upstream --no-rtc)",
    )
    p.add_argument("--diffusion-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=20260511)
    p.add_argument("--policy-seed", type=int, default=0)
    p.add_argument("--camera-backend", choices=("mujoco", "mjwarp"), default="mjwarp")
    p.add_argument("--camera-height", type=int, default=168)
    p.add_argument("--camera-width", type=int, default=224)
    p.add_argument("--randomization", help="JSON reset request passed to the upstream randomizer")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--video-every-n-actions", type=int, default=15)
    p.add_argument("--clip-checkpoint", default="checkpoints/clip_vitb32_text_nnx.pkl")
    p.add_argument("--clip-bpe", default="cache/clip/bpe_simple_vocab_16e6.txt.gz")
    return p


def main():
    """Load one policy, evaluate independent scenes, and write summary.json."""
    args = parser().parse_args()
    revision = repo_revision()
    for name in (
        "num_worlds",
        "execute_chunk_dim",
        "diffusion_steps",
        "camera_height",
        "camera_width",
        "video_every_n_actions",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    validate_parallel(args)
    if args.num_chunks is not None and args.num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    if args.timeout_seconds is not None and (not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0):
        raise ValueError("timeout_seconds must be finite and positive")
    if args.prefix_length < 0:
        raise ValueError("prefix_length must be nonnegative")
    if args.randomization and not isinstance(json.loads(args.randomization), dict):
        raise ValueError("randomization must be a JSON object")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists() or any(out.glob("world_*.mp4")):
        raise FileExistsError(f"Evaluation outputs already exist in {out}")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import abc_sim
    from abc_minimal.sim_env import task_prompt

    from eval.abc_policy import DiTActor, DiTInferencePolicy

    policy = DiTInferencePolicy(
        args.checkpoint,
        norm_stats_path=args.norm_stats_path,
        clip_checkpoint=args.clip_checkpoint,
        clip_bpe=args.clip_bpe,
        diffusion_steps=args.diffusion_steps,
        seed=args.policy_seed,
    )
    actor = DiTActor(policy, execute_chunk_dim=args.execute_chunk_dim, prefix_length=args.prefix_length)
    spec = abc_sim.get_task_spec(args.task)
    args.task = spec.name
    args.prompt = args.prompt or policy.sim_prompt_map.get(spec.name) or task_prompt(spec.name)
    print(f"task={args.task} prompt={args.prompt!r} protocol=synchronous prefix={args.prefix_length}", flush=True)
    config = EvaluationConfig(
        num_episodes=args.num_worlds,
        seed=args.seed,
        randomization=json.loads(args.randomization) if args.randomization else None,
        video_every_n_actions=args.video_every_n_actions,
    )
    env = make_env(
        task=args.task,
        prompt=args.prompt,
        camera_keys=policy.model_config.camera_keys,
        parallel_worlds=args.parallel_worlds,
        camera_backend=args.camera_backend,
        height=args.camera_height,
        width=args.camera_width,
        execute_chunk_dim=args.execute_chunk_dim,
        num_chunks=args.num_chunks,
        timeout_seconds=args.timeout_seconds,
    )
    try:
        worlds = evaluate(
            actor,
            env,
            config,
            actor_seed=args.policy_seed,
            carry_init_fn=actor.initialize_carry if args.prefix_length else None,
            video_dir=out if args.save_video else None,
            cameras=policy.model_config.camera_keys,
            progress=print_progress,
        )
        physics = env.physics
    finally:
        env.close()
    write_summary(out, args, policy, worlds, physics, revision)


def print_progress(start, chunk, active, size, infer_s):
    """Keep console output outside the reusable evaluator."""
    print(f"batch={start} chunk={chunk} active={active}/{size} infer_s={infer_s:.3f}", flush=True)


if __name__ == "__main__":
    main()
