"""Inventory ABC source sizes through HF metadata without downloading episodes.

Example: python scripts/inventory_real_data.py --output cache/real_inventory.json
Use --task organize_the_condiment_bottles to inspect just one task.
Sizes describe source MCAPs, not the converted 224x224 training videos.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any


def read_json(url: str) -> tuple[dict[str, Any] | list[dict[str, Any]], str]:
    """Read public metadata, retrying transient errors with bounded backoff."""
    for attempt in range(10):
        try:
            credential = os.environ.get("HF_TOKEN")
            headers = {}
            if credential and urllib.parse.urlparse(url).hostname == "huggingface.co":
                headers["Authorization"] = f"Bearer {credential}"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response), response.headers.get("Link", "")
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 9:
                raise
            time.sleep(min(float(error.headers.get("Retry-After", 2**attempt)), 60))
        except (urllib.error.URLError, TimeoutError):
            if attempt == 9:
                raise
            time.sleep(min(2**attempt, 60))


def tree(base: str, revision: str, path: str, recursive: bool = False) -> Iterator[dict[str, Any]]:
    """Traverse every metadata page; never rely on the capped siblings list."""
    encoded = urllib.parse.quote(path, safe="/")
    url = f"{base}/tree/{revision}/{encoded}?limit=1000&recursive={str(recursive).lower()}"
    while url:
        entries, link = read_json(url)
        yield from entries
        url = next(
            (part.split("<", 1)[1].split(">", 1)[0] for part in link.split(",") if 'rel="next"' in part),
            None,
        )


def inventory_task(base: str, revision: str, split: str, task: str) -> dict[str, Any]:
    """Sum trajectory and annotation bytes for a split/task."""
    result = {
        "split": split,
        "task": task,
        "episodes": 0,
        "episode_bytes": 0,
        "annotations": 0,
        "annotation_bytes": 0,
        "other_bytes": 0,
    }
    for entry in tree(base, revision, f"data/{split}/{task}", recursive=True):
        if entry["type"] != "file":
            continue
        size = int(entry.get("size", 0))
        name = entry["path"].rsplit("/", 1)[-1]
        if name == "episode.mcap":
            result["episodes"] += 1
            result["episode_bytes"] += size
        elif name == "annotation.mcap":
            result["annotations"] += 1
            result["annotation_bytes"] += size
        else:
            result["other_bytes"] += size
    result["total_bytes"] = result["episode_bytes"] + result["annotation_bytes"] + result["other_bytes"]
    return result


def main() -> None:
    """Pin a revision, inventory requested pools, and write a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="XDOF/ABC-130k")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--task", action="append", help="Repeat for multiple tasks; default: all tasks.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("cache/real_inventory.json"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    api = f"https://huggingface.co/api/datasets/{args.repo}"
    info, _ = read_json(f"{api}/revision/{urllib.parse.quote(args.revision, safe='')}")
    revision = info["sha"]
    work = []
    for split in args.splits:
        split_tasks = {
            entry["path"].rsplit("/", 1)[-1]
            for entry in tree(api, revision, f"data/{split}")
            if entry["type"] == "directory"
        }
        selected = split_tasks if args.task is None else split_tasks.intersection(args.task)
        if args.task:
            missing = set(args.task) - split_tasks
            if missing:
                parser.error(f"Tasks missing in {split}: {', '.join(sorted(missing))}")
        work.extend((split, task) for task in sorted(selected))
    report = {
        "repo": args.repo,
        "revision": revision,
        "queried_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "repository_used_storage_bytes": info.get("usedStorage"),
        "scope": {"splits": args.splits, "tasks": args.task or "all"},
        "complete": False,
        "tasks": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    def run(item: tuple[str, str]) -> dict[str, Any]:
        split, task = item
        return inventory_task(api, revision, split, task)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run, item): item for item in work}
        save()
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            report["tasks"].append(row)
            report["tasks"].sort(key=lambda row: (row["split"], row["task"]))
            save()
            print(
                f"{len(report['tasks'])}/{len(work)} {row['split']}/{row['task']}: "
                f"{row['episodes']:,} episodes, {row['total_bytes'] / 1e9:.2f} GB",
                flush=True,
            )
    report["complete"] = True
    report["totals"] = {
        key: sum(row[key] for row in report["tasks"])
        for key in ("episodes", "episode_bytes", "annotations", "annotation_bytes", "other_bytes", "total_bytes")
    }
    save()
    print(f"Wrote {args.output} at revision {revision}")


if __name__ == "__main__":
    main()
