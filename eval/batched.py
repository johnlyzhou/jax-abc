"""Synchronous JAX rollouts in the upstream MJWarp batched environment."""

import copy
import dataclasses
import json
import time
from contextlib import ExitStack

import numpy as np

from eval.abc_tasks import resolve_horizon
from eval.common import as_numpy, policy_rng, resolved_physics, rollout_over, video_frame


def validate_parallel(args):
    """Reject incompatible batching settings before loading a checkpoint."""
    if args.parallel_worlds < 0:
        raise ValueError("parallel_worlds must be nonnegative")
    if args.parallel_worlds:
        if args.num_worlds % args.parallel_worlds:
            raise ValueError("num_worlds must be a multiple of parallel_worlds")
        if args.camera_backend != "mjwarp":
            raise ValueError("parallel_worlds requires --camera-backend mjwarp")


def world_eval(result, index, per_world_keys):
    """Snapshot one world's metrics before the evaluator mutates its arrays."""
    if result is None:
        return {"reward": 0.0, "success": False, "ever_success": False}
    keys = per_world_keys | {"reward", "success"}
    values = {"reward": result.reward, "success": result.success, **result.metrics}
    return copy.deepcopy({key: value[index] if key in keys else value for key, value in values.items()})


def rollout_batch(env, policy, args, batch_start, videos):
    """Run a fixed-width batch, freezing each trial's record at termination.

    Finished worlds keep stepping in the simulator until the batch completes,
    but no further scores, steps, or frames are recorded for those worlds.
    Invalid states are masked before subsequent batched policy calls.
    """
    size = args.parallel_worlds
    indices = range(batch_start, batch_start + size)
    requested_seeds = [args.seed + i for i in indices]
    env.base_env.forget_arm_state()
    options = {"randomization": json.loads(args.randomization)} if args.randomization else None
    obs = env.reset(requested_seeds, options)
    physics = resolved_physics(env, parallel=True)
    control_dt = physics["physics_dt"] * physics["control_decimation"]
    horizon = resolve_horizon(
        args.task, control_dt, args.execute_chunk_dim, num_chunks=args.num_chunks, timeout_seconds=args.timeout_seconds
    )
    cameras = policy.model_config.camera_keys
    streams = [policy_rng(args.policy_seed, i) for i in indices]
    result = env.evaluate()
    records = []
    for index, world_index in enumerate(indices):
        initial = world_eval(result, index, env.per_world_metric_keys)
        records.append(
            {
                "world_index": world_index,
                "world_seed": int(env.seeds[index]),
                "requested_world_seed": requested_seeds[index],
                "policy_seed": [args.policy_seed, world_index],
                "success": False,
                "final_success": False,
                "reward": float(initial["reward"]),
                "max_reward": float(initial["reward"]),
                "steps": 0,
                "chunk_metrics": [],
                "randomization": copy.deepcopy(env.randomization[index]),
                "final_task_eval": initial,
                "horizon": dataclasses.asdict(horizon),
                "diverged": False,
            }
        )
    active = np.ones(size, dtype=bool)
    if any(video is not None for video in videos):
        frames = {camera: as_numpy(obs["images"][camera]) for camera in cameras}
        for index, video in enumerate(videos):
            if video is not None:
                video.append_data(video_frame({camera: frames[camera][index] for camera in cameras}, cameras))
    prefix = np.repeat(as_numpy(obs["state"])[:, None, :], args.prefix_length, axis=1)
    batch_steps = 0
    for chunk in range(horizon.max_chunks):
        # A diverged or already-finished world must not poison another world's
        # inference. Host staging also makes the Torch/JAX ownership explicit.
        state = as_numpy(obs["state"]).copy()
        state[~active] = 0
        images = {camera: as_numpy(obs["images"][camera]).copy() for camera in cameras}
        for image in images.values():
            image[~active] = 0
        batch_obs = {"state": state, "images": images, "prompt": obs["prompt"]}
        noise = np.stack(
            [rng.standard_normal((policy.chunk_length, policy.action_dim), dtype=np.float32) for rng in streams]
        )
        start = time.perf_counter()
        actions = policy.infer(
            batch_obs,
            noise=noise,
            action_prefix=prefix if args.prefix_length else None,
            prefix_length=args.prefix_length,
        )
        infer_s = time.perf_counter() - start
        executed = actions[:, args.prefix_length : args.prefix_length + args.execute_chunk_dim]
        active_at_start = active.copy()
        start = time.perf_counter()
        for offset in range(min(args.execute_chunk_dim, horizon.max_steps - batch_steps)):
            action = executed[:, offset].copy()
            action[~active] = 0
            result = env.step(action)
            batch_steps += 1
            finite = np.isfinite(env.qpos).all(axis=1)
            frame_indices = []
            for index in np.flatnonzero(active):
                record = records[index]
                record["steps"] += 1
                if not finite[index]:
                    record["diverged"] = True
                    final = {"reward": 0.0, "success": False, "ever_success": False}
                else:
                    final = world_eval(result, index, env.per_world_metric_keys)
                record["final_task_eval"] = final
                record["reward"] = float(final["reward"])
                record["max_reward"] = max(record["max_reward"], record["reward"])
                record["success"] = bool(final["ever_success"])
                record["final_success"] = bool(final["success"])
                done = record["diverged"] or rollout_over(final)
                if (
                    videos[index] is not None
                    and finite[index]
                    and (batch_steps % args.video_every_n_actions == 0 or done or batch_steps == horizon.max_steps)
                ):
                    frame_indices.append(index)
                if done:
                    active[index] = False
            if frame_indices:
                frames = {
                    camera: as_numpy(value) for camera, value in env.render_cameras().items() if camera in cameras
                }
                for index in frame_indices:
                    videos[index].append_data(
                        video_frame({camera: frames[camera][index] for camera in cameras}, cameras)
                    )
            if not active.any():
                break
        steps_s = time.perf_counter() - start
        for index in np.flatnonzero(active_at_start):
            records[index]["chunk_metrics"].append(
                {
                    "chunk": chunk,
                    "infer_s": infer_s,
                    "steps_s": steps_s,
                    "reward": records[index]["reward"],
                    "timing_scope": "batch",
                }
            )
        print(f"batch={batch_start} chunk={chunk} active={active.sum()}/{size} infer_s={infer_s:.3f}", flush=True)
        if not active.any() or batch_steps >= horizon.max_steps:
            break
        obs = env.get_obs()
        if args.prefix_length:
            prefix = executed[:, -args.prefix_length :].copy()
            prefix[~active] = 0
    for record in records:
        record["simulated_seconds"] = record["steps"] * control_dt
    return records


def rollout_batched_worlds(env, policy, args, out):
    """Evaluate divisible batches and close all per-world video writers."""
    worlds = []
    for start in range(0, args.num_worlds, args.parallel_worlds):
        with ExitStack() as stack:
            videos = [None] * args.parallel_worlds
            if args.save_video:
                import imageio.v2 as imageio

                for index in range(args.parallel_worlds):
                    video = imageio.get_writer(
                        str(out / f"world_{start + index:03d}.mp4"),
                        fps=30 / args.video_every_n_actions,
                        macro_block_size=1,
                    )
                    stack.callback(video.close)
                    videos[index] = video
            records = rollout_batch(env, policy, args, start, videos)
            for record in records:
                record["video_path"] = str(out / f"world_{record['world_index']:03d}.mp4") if args.save_video else None
            worlds.extend(records)
    return worlds
