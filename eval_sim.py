"""Run ABC simulation evaluation with RTC or synchronous action chunks on CPU MuJoCo or parallel MJWarp."""

import json
import os
from pathlib import Path

from absl import app, flags

from eval.environments import make_env
from eval.evaluation import EvaluationConfig, aggregate, evaluate
from utils.loggers import jsonable, repo_revision

FLAGS = flags.FLAGS

flags.DEFINE_string("task", "put_plastic_bottles_in_bin", "Simulation task name.")
flags.DEFINE_string("prompt", None, "Exact training prompt; overrides checkpoint prompt metadata.")

flags.DEFINE_string("checkpoint", None, "Model export or full TrainState checkpoint file.", required=True)
flags.DEFINE_string("clip_checkpoint", "checkpoints/clip_vitb32_text_nnx.pkl", "Converted CLIP text checkpoint.")
flags.DEFINE_string("clip_bpe", "cache/clip/bpe_simple_vocab_16e6.txt.gz", "CLIP BPE vocabulary path.")

flags.DEFINE_integer("execute_length", 15, "Number of actions executed per prediction.")
flags.DEFINE_integer("prefix_length", 0, "Number of historical executed actions used for prefix conditioning.")
flags.DEFINE_bool("rtc", True, "Overlap inference with execution of committed future actions.")
flags.DEFINE_integer("rtc_prefix_length", 4, "Number of committed actions and inference lead steps for RTC.")
flags.DEFINE_integer("diffusion_steps", 10, "Number of diffusion sampling steps.")
flags.DEFINE_integer("policy_seed", 0, "Policy initialization and sampling seed.")

flags.DEFINE_integer("num_eval_episodes", 50, "Number of evaluation episodes.")
flags.DEFINE_integer("parallel_worlds", 0, "Number of parallel MJWarp worlds, 0 uses sequential CPU physics.")
flags.DEFINE_integer("max_steps", None, "Override the task timeout with a control-action budget.")
flags.DEFINE_float("timeout_seconds", None, "Override the task timeout in simulated seconds.")
flags.DEFINE_string("output_dir", None, "Directory for evaluation summary and videos.", required=True)
flags.DEFINE_integer("seed", 20260511, "Simulation scene seed.")
flags.DEFINE_string("randomization", None, "JSON reset request passed to the upstream randomizer.")

flags.DEFINE_enum("camera_backend", "mjwarp", ["mujoco", "mjwarp"], "Camera rendering backend.")
flags.DEFINE_integer("camera_height", 168, "Camera image height.")
flags.DEFINE_integer("camera_width", 224, "Camera image width.")
flags.DEFINE_bool("save_video", False, "Record evaluation videos.")
flags.DEFINE_integer("video_every_n_actions", 15, "Number of actions between recorded video frames.")

flags.mark_flags_as_mutual_exclusive(["max_steps", "timeout_seconds"], required=False)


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
        "protocol": "rtc" if args.rtc else "synchronous",
        "arm_reset": "upstream_batch_reset" if args.parallel_worlds else "home_each_trial",
        "config": {
            key: getattr(args, key)
            for key in (
                "seed",
                "policy_seed",
                "parallel_worlds",
                "execute_length",
                "prefix_length",
                "diffusion_steps",
            )
        },
        "resolved_physics": physics,
        "resolved_horizon": worlds[0]["horizon"],
        **aggregate(episodes),
    }
    if args.rtc:
        summary["config"]["rtc_prefix_length"] = args.rtc_prefix_length
    if args.randomization:
        summary["config"]["randomization"] = json.loads(args.randomization)
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, default=jsonable, indent=2) + "\n")
    temporary.replace(out / "summary.json")
    print(f"success_rate={summary['success_rate']}; wrote {out / 'summary.json'}", flush=True)
    return summary


def main(_: list[str]) -> None:
    """Load one policy, evaluate independent scenes, and write summary.json."""
    # Configure rendering and JAX memory before importing simulator and policy components.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import abc_sim
    from abc_minimal.sim_env import task_prompt

    from eval.abc_policy import DiTActor, DiTInferencePolicy

    # Prepare the output directory and record the repository state for this run.
    out = Path(FLAGS.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists() or any(out.glob("world_*.mp4")):
        raise FileExistsError(f"Evaluation outputs already exist in {out}")
    revision = repo_revision()

    if FLAGS.rtc and FLAGS.prefix_length:
        raise ValueError("Use --nortc for historical prefix_length conditioning")
    if FLAGS.rtc and FLAGS.rtc_prefix_length <= 0:
        raise ValueError("rtc_prefix_length must be positive; use --nortc to disable RTC")

    # Collect episode, scene randomization, and video settings.
    randomization = json.loads(FLAGS.randomization) if FLAGS.randomization else None
    if FLAGS.randomization and not isinstance(randomization, dict):
        raise ValueError("randomization must be a JSON object")
    config = EvaluationConfig(
        num_episodes=FLAGS.num_eval_episodes,
        seed=FLAGS.seed,
        randomization=randomization,
        video_every_n_actions=FLAGS.video_every_n_actions,
        rtc_prefix_length=FLAGS.rtc_prefix_length if FLAGS.rtc else 0,
        execute_length=FLAGS.execute_length,
    )

    # Load the inference policy and configure action execution and prefix carry.
    policy = DiTInferencePolicy(
        FLAGS.checkpoint,
        clip_checkpoint=FLAGS.clip_checkpoint,
        clip_bpe=FLAGS.clip_bpe,
        diffusion_steps=FLAGS.diffusion_steps,
        seed=FLAGS.policy_seed,
    )
    actor = DiTActor(policy, execute_length=FLAGS.execute_length, prefix_length=FLAGS.prefix_length)

    # Resolve the task name and prompt, then construct its simulation environment.
    spec = abc_sim.get_task_spec(FLAGS.task)
    FLAGS.task = spec.name
    FLAGS.prompt = FLAGS.prompt or policy.sim_prompt_map.get(spec.name) or task_prompt(spec.name)
    env = make_env(
        task=FLAGS.task,
        prompt=FLAGS.prompt,
        camera_keys=policy.model_config.camera_keys,
        parallel_worlds=FLAGS.parallel_worlds,
        camera_backend=FLAGS.camera_backend,
        height=FLAGS.camera_height,
        width=FLAGS.camera_width,
        max_steps=FLAGS.max_steps,
        timeout_seconds=FLAGS.timeout_seconds,
    )

    # Evaluate the requested episodes and release the environment even if evaluation fails.
    def progress_print_fn(start: int, chunk: int, active: int, size: int, infer_s: float) -> None:
        print(f"batch={start} chunk={chunk} active={active}/{size} infer_s={infer_s:.3f}", flush=True)

    try:
        protocol = "rtc" if FLAGS.rtc else "synchronous"
        print(f"task={FLAGS.task} prompt={FLAGS.prompt!r} protocol={protocol}")
        worlds = evaluate(
            actor,
            env,
            config,
            actor_seed=FLAGS.policy_seed,
            carry_init_fn=actor.initialize_carry if FLAGS.prefix_length else None,
            video_dir=out if FLAGS.save_video else None,
            cameras=policy.model_config.camera_keys,
            progress=progress_print_fn,
        )
        physics = env.physics
    finally:
        env.close()

    # Save episode scores with the resolved simulation settings.
    write_summary(out, FLAGS, policy, worlds, physics, revision)


if __name__ == "__main__":
    app.run(main)
