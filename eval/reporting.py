"""Evaluation provenance and atomic JSON result writing."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

from eval.common import jsonable
from eval.evaluation import aggregate


def write_summary(out, args, policy, worlds, physics):
    """Retain the existing result schema, including simulator source provenance."""
    import abc_sim
    import jax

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
        **aggregate(worlds),
    }
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, default=jsonable, indent=2) + "\n")
    temporary.replace(out / "summary.json")
    print(f"success_rate={summary['success_rate']}; wrote {out / 'summary.json'}", flush=True)
    return summary
