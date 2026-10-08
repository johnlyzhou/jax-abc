"""Prepare an explicit real-data subset with bounded staging and resumable outputs.

Parallel downloads feed independent conversion processes. Successful episodes are
validated, atomically installed in train_real/val_real, and removed from staging.
Progress and conversion settings stay beside the compact training data.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import multiprocessing
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

from huggingface_hub import get_token

from scripts.inventory_real_data import tree
from scripts.real_data import convert_job, download, validate


def atomic_json(path: Path, value: Any) -> None:
    """Replace a metadata file after writing a complete new snapshot."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def entry_key(entry: dict[str, Any]) -> str:
    """Use the source path on Hugging Face as an unambiguous episode identifier."""
    return entry["source"]["path"]


def fetch(entry: dict[str, Any], manifest: dict[str, Any], scratch: Path, credential: str) -> str:
    """Download an episode with bounded retries and size-verified resume."""
    directory = scratch / entry["split"] / entry["task"] / entry["source"]["path"].split("/")[-2]
    for item in (entry["source"], entry.get("annotation")):
        if not item:
            continue
        destination = directory / item["path"].rsplit("/", 1)[-1]
        if destination.exists() and destination.stat().st_size == item["size"]:
            continue
        for attempt in range(4):
            try:
                download(manifest["repo"], manifest["revision"], item, destination, credential)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    return str(directory / "episode.mcap")


def install(job: tuple[str, str, dict[str, Any], str]) -> dict[str, Any]:
    """Convert into a private directory, validate, and atomically publish an episode."""
    reference, source, entry, output = job
    key = hashlib.sha256(entry_key(entry).encode()).hexdigest()[:20]
    output = Path(output)
    temporary_root = output / ".converting" / key
    if temporary_root.exists():
        shutil.rmtree(temporary_root)
    result = convert_job((reference, source, entry["task"], str(temporary_root)))
    converted = Path(result["directory"])
    annotation = Path(source).with_name("annotation.mcap")
    if annotation.is_file():
        shutil.copy2(annotation, converted / "annotation.mcap")
    final = output / f"{entry['split']}_real" / converted.name
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise RuntimeError(f"Output collision; refusing to replace {final}")
    result.update(
        source_path=entry_key(entry), split=entry["split"], directory=str(final), raw_bytes=entry["raw_bytes"]
    )
    # Publish source metadata in the same atomic rename as the training files.
    atomic_json(converted / "conversion_record.json", result)
    converted.rename(final)
    temporary_root.rmdir()
    result["bytes"] = sum(path.stat().st_size for path in final.iterdir() if path.is_file())
    return result


def build_manifest(inventory: dict[str, Any], tasks: list[str], cache_directory: Path | None = None) -> dict[str, Any]:
    """Pin source paths and sizes for both released splits of selected tasks."""
    manifest = {"repo": inventory["repo"], "revision": inventory["revision"], "tasks": tasks, "episodes": []}
    api = f"https://huggingface.co/api/datasets/{manifest['repo']}"
    groups = []
    counts = {(r["split"], r["task"]): r["episodes"] for r in inventory["tasks"]}

    def read_entries(item: tuple[str, str]) -> list[dict[str, Any]]:
        split, task = item
        expected = counts.get((split, task), 0)
        if expected == 0:
            return []
        cache_path = None
        if cache_directory is not None:
            cache_path = cache_directory / split / f"{task}.json"
            if cache_path.is_file():
                saved = json.loads(cache_path.read_text())
                if saved["revision"] == manifest["revision"] and len(saved["episodes"]) == expected:
                    return saved["episodes"]
        files = list(tree(api, manifest["revision"], f"data/{split}/{task}", True))
        annotations = {
            f["path"].rsplit("/", 1)[0]: f
            for f in files
            if f["type"] == "file" and f["path"].endswith("/annotation.mcap")
        }
        episodes = sorted(
            (f for f in files if f["type"] == "file" and f["path"].endswith("/episode.mcap")),
            key=lambda f: f["path"],
        )
        if len(episodes) != expected:
            raise RuntimeError(f"Inventory count mismatch: {split}/{task}")
        entries = []
        for source in episodes:
            annotation = annotations.get(source["path"].rsplit("/", 1)[0])
            entries.append(
                {
                    "split": split,
                    "task": task,
                    "source": source,
                    "annotation": annotation,
                    "raw_bytes": source["size"] + (annotation or {}).get("size", 0),
                }
            )
        print("MANIFEST", split, task, len(entries), flush=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(cache_path, {"revision": manifest["revision"], "episodes": entries})
        return entries

    # Stage validation early so loader and split checks can run while training data prepares.
    for split in ("val", "train"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as readers:
            groups = [collections.deque(entries) for entries in readers.map(read_entries, ((split, t) for t in tasks))]
        # Round-robin tasks within each split to cover all tasks early.
        while any(groups):
            for group in groups:
                if group:
                    manifest["episodes"].append(group.popleft())
        groups = []
    manifest["source_bytes"] = sum(e["raw_bytes"] for e in manifest["episodes"])
    return manifest


def reuse_converted(source_root: Path, output: Path, manifest: dict[str, Any], recipe: dict[str, Any]) -> None:
    """Reuse compatible, validated episodes without copying their video bytes."""
    source_root = source_root.resolve()
    if source_root == output:
        raise ValueError("Reuse source must differ from the output directory")
    source_manifest = json.loads((source_root / "source_manifest.json").read_text())
    if (source_manifest["repo"], source_manifest["revision"]) != (manifest["repo"], manifest["revision"]):
        raise RuntimeError("Reuse source has a different dataset or revision")
    if json.loads((source_root / "preparation_config.json").read_text()) != recipe:
        raise RuntimeError("Reuse source has a different conversion recipe or normalization")
    sources = {entry_key(e): e for e in source_manifest["episodes"]}
    targets = {entry_key(e): e for e in manifest["episodes"]}
    count = 0
    for line in (source_root / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["source_path"]
        if key not in targets:
            continue

        def identity(entry: dict[str, Any]) -> tuple[Any, ...]:
            # Public HF metadata redacts LFS/Xet hashes for gated files;
            # authenticated metadata exposes them. Git object IDs stay stable.
            files = tuple(
                tuple(entry[name].get(field) for field in ("path", "size", "oid")) if entry[name] else None
                for name in ("source", "annotation")
            )
            return entry["split"], entry["task"], entry["raw_bytes"], files

        if identity(sources[key]) != identity(targets[key]):
            raise RuntimeError(f"Reuse source entry differs: {key}")
        source = Path(row["directory"])
        final = output / f"{row['split']}_real" / source.name
        if final.exists():
            saved = json.loads((final / "conversion_record.json").read_text())
            if saved["source_path"] != key:
                raise RuntimeError(f"Reuse collision: {final}")
            continue
        temporary = output / ".reusing" / hashlib.sha256(key.encode()).hexdigest()
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        # Save independent source metadata so updating it cannot change the subset.
        for path in source.iterdir():
            if path.name != "conversion_record.json":
                os.link(path, temporary / path.name)
        row.update(directory=str(final), reused_from=str(source))
        atomic_json(temporary / "conversion_record.json", row)
        final.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(final)
        row["bytes"] = sum(p.stat().st_size for p in final.iterdir() if p.is_file())
        with (output / "episodes.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        count += 1
    print("REUSED", count, "episodes", flush=True)


def main() -> None:
    """Feed a resumable conversion pool while bounding staged source bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="Default: all real tasks in the inventory.")
    parser.add_argument("--reuse-from", type=Path, help="Reuse a compatible converted subset on the same filesystem.")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Build manifest and reuse outputs without downloads."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--conversion-workers", type=int, default=16)
    parser.add_argument("--raw-budget-gb", type=float, default=50)
    parser.add_argument(
        "--min-free-gb", type=float, default=500, help="Stop admitting downloads below this free-space reserve."
    )
    args = parser.parse_args()
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    if min(args.download_workers, args.conversion_workers, args.raw_budget_gb) <= 0:
        parser.error("Worker counts and staging budget must be positive")
    output = args.output.resolve()
    scratch = args.scratch.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    lock = (output / "preparation.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another preparation process owns this output directory") from error
    inventory = json.loads(args.inventory.read_text())
    credential = get_token()
    if credential:
        os.environ.setdefault("HF_TOKEN", credential)
    if not inventory.get("complete") or set(inventory["scope"]["splits"]) != {"train", "val"}:
        raise RuntimeError("A complete real train/val inventory is required")
    available_tasks = {r["task"] for r in inventory["tasks"]}
    args.tasks = sorted(available_tasks) if args.tasks is None else args.tasks
    if len(set(args.tasks)) != len(args.tasks) or set(args.tasks) - available_tasks:
        raise RuntimeError("Task list contains duplicates or unknown tasks")
    manifest_path = output / "source_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest["revision"], manifest["tasks"]) != (inventory["revision"], args.tasks):
            raise RuntimeError("Existing subset has a different revision or task list")
    else:
        manifest = build_manifest(inventory, args.tasks, output / ".manifest_parts")
        atomic_json(manifest_path, manifest)
    budget = int(args.raw_budget_gb * 1e9)
    if any(e["raw_bytes"] > budget for e in manifest["episodes"]):
        raise RuntimeError("An episode exceeds the staging budget")
    normalization = output / "norm_stats.json"
    stats = args.norm_stats.read_bytes()
    if normalization.exists() and normalization.read_bytes() != stats:
        raise RuntimeError("Refusing to replace different normalization statistics")
    normalization.write_bytes(stats)
    preparation_config = {
        "variant": "reference",
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "normalization_sha256": hashlib.sha256(stats).hexdigest(),
    }
    config_path = output / "preparation_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != preparation_config:
        raise RuntimeError("Existing outputs used a different conversion recipe or normalization")
    atomic_json(config_path, preparation_config)
    if args.reuse_from is not None:
        reuse_converted(args.reuse_from, output, manifest, preparation_config)
    ledger = output / "episodes.jsonl"
    completed = {}
    if ledger.exists():
        # A killed writer may leave a partial final record; installed conversion metadata recovers it.
        content = ledger.read_bytes()
        if content and not content.endswith(b"\n"):
            content = content[: content.rfind(b"\n") + 1]
            ledger.write_bytes(content)
        for line in content.decode().splitlines():
            row = json.loads(line)
            if not Path(row["directory"]).is_dir():
                raise RuntimeError(f"Completed episode missing: {row['directory']}")
            completed[row["source_path"]] = row
    # Recover a fully installed episode if interrupted before its ledger append.
    for recovery_path in output.glob("*_real/episode_*/conversion_record.json"):
        row = json.loads(recovery_path.read_text())
        if row["source_path"] in completed:
            continue
        validate(Path(row["directory"]))
        row["bytes"] = sum(p.stat().st_size for p in Path(row["directory"]).iterdir() if p.is_file())
        completed[row["source_path"]] = row
        with ledger.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def staged_directory(entry: dict[str, Any]) -> Path:
        return scratch / entry["split"] / entry["task"] / entry["source"]["path"].split("/")[-2]

    for entry in manifest["episodes"]:
        if entry_key(entry) in completed and staged_directory(entry).exists():
            shutil.rmtree(staged_directory(entry))
    remaining = [e for e in manifest["episodes"] if entry_key(e) not in completed]
    reserved_keys = {entry_key(e) for e in remaining if staged_directory(e).exists()}
    pending = collections.deque(sorted(remaining, key=lambda e: entry_key(e) not in reserved_keys))
    ready = collections.deque()
    download_futures, conversion_futures = {}, {}
    failures = []
    reserved = sum(e["raw_bytes"] for e in remaining if entry_key(e) in reserved_keys)
    started = time.monotonic()
    last_status = 0
    initial_count = len(completed)

    def status() -> None:
        now = time.monotonic()
        elapsed = now - started
        value = {
            "updated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "revision": manifest["revision"],
            "tasks": args.tasks,
            "expected_episodes": len(manifest["episodes"]),
            "completed_episodes": len(completed),
            "failed_episodes": len(failures),
            "converted_bytes": sum(r["bytes"] for r in completed.values()),
            "reserved_raw_bytes": reserved,
            "raw_budget_bytes": budget,
            "active_downloads": len(download_futures),
            "active_conversions": len(conversion_futures),
            "downloaded_waiting": len(ready),
            "pending_downloads": len(pending),
            "elapsed_seconds_this_invocation": elapsed,
            "episodes_per_hour_this_invocation": (len(completed) - initial_count) / max(elapsed, 1) * 3600,
            "download_workers": args.download_workers,
            "conversion_workers": args.conversion_workers,
            "variant": "reference",
            "normalization_sha256": hashlib.sha256(stats).hexdigest(),
            "complete": len(completed) == len(manifest["episodes"]) and not failures,
            "failures": failures,
        }
        atomic_json(output / "status.json", value)
        print(
            "STATUS",
            len(completed),
            "/",
            len(manifest["episodes"]),
            "failed",
            len(failures),
            "raw_GB",
            round(reserved / 1e9, 2),
            "elapsed_s",
            round(elapsed),
            flush=True,
        )

    status()
    if args.prepare_only:
        print("PREPARED", output, flush=True)
        return
    if not credential:
        raise RuntimeError("No HF credential available")

    # Recover missing annotation files without downloading or re-encoding their episodes.
    def recover_annotation(entry: dict[str, Any]) -> None:
        annotation = entry.get("annotation")
        if entry_key(entry) not in completed or annotation is None:
            return
        directory = Path(completed[entry_key(entry)]["directory"])
        destination = directory / "annotation.mcap"
        if destination.is_file() and destination.stat().st_size == annotation["size"]:
            return
        temporary = destination.with_suffix(".mcap.tmp")
        download(manifest["repo"], manifest["revision"], annotation, temporary, credential)
        temporary.replace(destination)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as annotations:
        list(annotations.map(recover_annotation, (e for e in manifest["episodes"] if entry_key(e) in completed)))

    context = multiprocessing.get_context("spawn")
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as downloads,
        concurrent.futures.ProcessPoolExecutor(max_workers=args.conversion_workers, mp_context=context) as conversions,
        ledger.open("a", buffering=1) as progress,
    ):
        while pending or ready or download_futures or conversion_futures:
            while ready and len(conversion_futures) < args.conversion_workers:
                entry, source = ready.popleft()
                job = (str(args.reference.resolve()), source, entry, str(output))
                conversion_futures[conversions.submit(install, job)] = (entry, source)
            while pending and len(download_futures) < args.download_workers:
                if shutil.disk_usage(output).free < args.min_free_gb * 1e9:
                    status()
                    raise RuntimeError("Free disk space fell below the configured reserve; resume after freeing space")
                entry = pending[0]
                additional = 0 if entry_key(entry) in reserved_keys else entry["raw_bytes"]
                if reserved + additional > budget:
                    break
                pending.popleft()
                reserved += additional
                reserved_keys.add(entry_key(entry))
                download_futures[downloads.submit(fetch, entry, manifest, scratch, credential)] = entry
            futures = [*download_futures, *conversion_futures]
            if not futures and pending:
                raise RuntimeError("Staging budget blocked by failed inputs; inspect status.json")
            done, _ = concurrent.futures.wait(futures, timeout=1, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                if future in download_futures:
                    entry = download_futures.pop(future)
                    try:
                        ready.append((entry, future.result()))
                    except Exception as error:  # noqa: BLE001 -- record arbitrary per-episode worker errors.
                        failures.append({"source_path": entry_key(entry), "phase": "download", "error": repr(error)})
                else:
                    entry, source = conversion_futures.pop(future)
                    try:
                        row = future.result()
                        progress.write(json.dumps(row) + "\n")
                        completed[row["source_path"]] = row
                        shutil.rmtree(Path(source).parent)
                        reserved -= entry["raw_bytes"]
                        reserved_keys.discard(entry_key(entry))
                    except Exception as error:  # noqa: BLE001 -- preserve other successful worker outputs.
                        failures.append({"source_path": entry_key(entry), "phase": "conversion", "error": repr(error)})
            if time.monotonic() - last_status > 15:
                status()
                last_status = time.monotonic()
    status()
    if failures:
        raise RuntimeError(f"{len(failures)} episodes failed; successful outputs are preserved for resume")
    print("COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
