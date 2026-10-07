"""CPU-MuJoCo or parallel MJWarp evaluation of JAX ABC checkpoints.

This is synchronous evaluation, not upstream's default asynchronous RTC mode.
An explicit nonzero prefix reproduces its historical executed-action prefix.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from eval.abc_tasks import resolve_horizon
from eval.batched import rollout_batched_worlds, validate_parallel
from eval.common import jsonable, policy_rng, resolved_physics, rollout_over, video_frame


def rollout_world(env, policy, args, seed, rng, video=None):
    """Run one randomized world with the upstream synchronous action alignment."""
    env.forget_arm_state()
    obs = env.reset(
        seed=seed, options={"randomization": json.loads(args.randomization)} if args.randomization else None
    )
    control_dt = float(env.env.model.opt.timestep) * env.env._control_decimation
    horizon = resolve_horizon(
        args.task,
        control_dt,
        args.execute_chunk_dim,
        num_chunks=args.num_chunks,
        timeout_seconds=args.timeout_seconds,
    )
    print(f"world_seed={seed} horizon={horizon.max_steps * control_dt:.3f}s ({horizon.source})", flush=True)
    prefix = np.tile(np.asarray(obs["state"], np.float32), (args.prefix_length, 1))
    result = env.evaluate()
    max_reward = float(result.get("reward", 0))
    steps, metrics = 0, []
    if video is not None:
        video.append_data(video_frame(obs["images"], policy.model_config.camera_keys))
    for chunk in range(horizon.max_chunks):
        start = time.perf_counter()
        actions = policy.infer(
            obs,
            noise=rng.standard_normal((policy.chunk_length, policy.action_dim), dtype=np.float32),
            action_prefix=prefix if args.prefix_length else None,
            prefix_length=args.prefix_length,
        )
        infer_s = time.perf_counter() - start
        executed = actions[args.prefix_length : args.prefix_length + args.execute_chunk_dim]
        start = time.perf_counter()
        for action in executed[: horizon.max_steps - steps]:
            env.step_one(action)
            steps += 1
            result = env.evaluate()
            max_reward = max(max_reward, float(result.get("reward", 0)))
            if video is not None and steps % args.video_every_n_actions == 0:
                video.append_data(video_frame(env.render_cameras(), policy.model_config.camera_keys))
            if rollout_over(result):
                break
        metrics.append(
            {
                "chunk": chunk,
                "infer_s": infer_s,
                "steps_s": time.perf_counter() - start,
                "reward": float(result.get("reward", 0)),
            }
        )
        print(f"chunk={chunk} steps={steps} infer_s={infer_s:.3f} reward={result.get('reward', 0)}", flush=True)
        if rollout_over(result) or steps >= horizon.max_steps:
            break
        if chunk + 1 < horizon.max_chunks:
            obs = env.obs()
            if args.prefix_length:
                prefix = executed[-args.prefix_length :]
    return {
        "world_seed": seed,
        "success": bool(result["ever_success"]),
        "final_success": bool(result["success"]),
        "reward": float(result.get("reward", 0)),
        "max_reward": max_reward,
        "steps": steps,
        "simulated_seconds": steps * control_dt,
        "horizon": dataclasses.asdict(horizon),
        "chunk_metrics": metrics,
        "final_task_eval": result,
        "randomization": env.randomization,
    }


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
    import jax
    from abc_minimal.sim_env import SimTaskEnv, task_prompt

    from eval.abc_policy import JaxInferencePolicy

    policy = JaxInferencePolicy(
        args.checkpoint,
        norm_stats_path=args.norm_stats_path,
        clip_checkpoint=args.clip_checkpoint,
        clip_bpe=args.clip_bpe,
        diffusion_steps=args.diffusion_steps,
        seed=args.policy_seed,
    )
    if args.prefix_length > args.execute_chunk_dim or args.prefix_length + args.execute_chunk_dim > policy.chunk_length:
        raise ValueError("Require prefix_length <= execute_chunk_dim and their sum <= chunk_length")
    if args.prefix_length and args.prefix_length >= policy.trained_max_prefix:
        raise ValueError("prefix_length exceeds the checkpoint's exclusive training bound")
    spec = abc_sim.get_task_spec(args.task)
    args.task = spec.name
    args.prompt = args.prompt or policy.sim_prompt_map.get(spec.name) or task_prompt(spec.name)
    print(f"task={args.task} prompt={args.prompt!r} protocol=synchronous prefix={args.prefix_length}", flush=True)
    if args.parallel_worlds:
        env = abc_sim.make_batched_env(
            args.task,
            num_worlds=args.parallel_worlds,
            prompt=args.prompt,
            camera_height=args.camera_height,
            camera_width=args.camera_width,
            camera_gpu_id=0,
        )
    else:
        env = SimTaskEnv(
            task=args.task,
            height=args.camera_height,
            width=args.camera_width,
            camera_keys=tuple(policy.model_config.camera_keys),
            prompt=args.prompt,
            camera_backend=args.camera_backend,
            gpu_id=0,
        )
    worlds = []
    try:
        if args.parallel_worlds:
            worlds = rollout_batched_worlds(env, policy, args, out)
        else:
            for index in range(args.num_worlds):
                writer = None
                try:
                    if args.save_video:
                        import imageio.v2 as imageio

                        writer = imageio.get_writer(
                            str(out / f"world_{index:03d}.mp4"), fps=30 / args.video_every_n_actions, macro_block_size=1
                        )
                    world = rollout_world(
                        env, policy, args, args.seed + index, policy_rng(args.policy_seed, index), writer
                    )
                    world["world_index"] = index
                    world["policy_seed"] = [args.policy_seed, index]
                    world["video_path"] = str(out / f"world_{index:03d}.mp4") if args.save_video else None
                    worlds.append(world)
                finally:
                    if writer is not None:
                        writer.close()
        physics = resolved_physics(env, parallel=bool(args.parallel_worlds))
    finally:
        env.close()
    distribution = importlib.metadata.distribution("abc-minimal")
    # Hash simulator sources as well as recording package provenance (local edits included).
    digest = hashlib.sha256()
    root = Path(abc_sim.__file__).parent
    for path in sorted(root.rglob("*")):
        if path.suffix in (".py", ".xml", ".json"):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    summary = {
        "format": "jax_abc_sim_eval/v1",
        "protocol": "synchronous",
        "arm_reset": "upstream_batch_reset" if args.parallel_worlds else "home_each_trial",
        "policy_noise": "per_world_seed_v1",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "source_step": policy.source_step,
        "model_config": policy.model_config.to_dict(),
        "norm_stats_path": str(policy.norm_stats_path),
        "norm_stats_sha256": hashlib.sha256(policy.norm_stats_path.read_bytes()).hexdigest(),
        "task": args.task,
        "prompt": args.prompt,
        "config": vars(args),
        "resolved_device": str(jax.devices()[0]),
        "resolved_physics": physics,
        "resolved_horizon": worlds[0]["horizon"],
        "abc_version": distribution.version,
        "abc_direct_url": distribution.read_text("direct_url.json"),
        "abc_sim_source_sha256": digest.hexdigest(),
        "num_worlds": len(worlds),
        "num_success": sum(w["success"] for w in worlds),
        "success_rate": float(np.mean([w["success"] for w in worlds])),
        "mean_reward": float(np.mean([w["reward"] for w in worlds])),
        "mean_max_progress": float(np.mean([w["max_reward"] for w in worlds])),
        "worlds": worlds,
    }
    counts = [w["final_task_eval"].get("max_bottles_in_bin_so_far") for w in worlds]
    if all(count is not None for count in counts):
        summary["mean_max_bottles_in_bin"] = float(np.mean(counts))
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, default=jsonable, indent=2) + "\n")
    temporary.replace(out / "summary.json")
    print(f"success_rate={summary['success_rate']}; wrote {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
