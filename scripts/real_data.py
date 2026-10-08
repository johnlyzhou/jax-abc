"""Download, convert, and validate compact ABC real-data episodes."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Any


def download(repo: str, revision: str, item: dict[str, Any], destination: Path, credential: str) -> None:
    """Download one gated file, checking its advertised byte count."""
    path = urllib.parse.quote(item["path"], safe="/")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {credential}"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if temporary.stat().st_size != item["size"]:
        raise RuntimeError(f"Downloaded size mismatch: {item['path']}")
    temporary.replace(destination)


def validate(directory: Path) -> dict[str, Any]:
    """Check metadata, float64 row count, and decoded video frame count."""
    metadata = json.loads((directory / "episode_metadata.json").read_text())
    steps = metadata["num_steps"]
    if (directory / "states_actions.bin").stat().st_size != steps * 28 * 8:
        raise RuntimeError(f"Invalid state/action size: {directory}")
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_read_frames,r_frame_rate",
        "-of",
        "json",
        str(directory / "combined_camera-images-rgb.mp4"),
    ]
    stream = json.loads(subprocess.check_output(command))["streams"][0]
    if (int(stream["nb_read_frames"]), stream["width"], stream["height"], stream["r_frame_rate"]) != (
        steps,
        224,
        672,
        "30/1",
    ) or metadata["cameras"] != ["top", "left", "right"]:
        raise RuntimeError(f"Unexpected video layout: {directory}: {stream}")
    packets = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_packets",
                "-show_entries",
                "packet=pts,dts,duration,flags",
                "-of",
                "json",
                str(directory / "combined_camera-images-rgb.mp4"),
            ]
        )
    )["packets"]
    if len(packets) != steps or not all(
        int(packet["pts"]) == index * 512
        and int(packet["dts"]) == index * 512
        and ("K" in packet["flags"]) == (index % 30 == 0)
        and "D" not in packet["flags"]
        for index, packet in enumerate(packets)
    ):
        raise RuntimeError(f"Unexpected packet timing or keyframes: {directory}")
    return metadata


def load_converter(path: str) -> ModuleType:
    """Load a pinned reference without modifying the installed ABC package."""
    name = "abc_conversion_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # Set packet duration so MP4 edit lists retain the final frame.
    module.X264_STRICT_FFMPEG_ARGS = [
        *module.X264_STRICT_FFMPEG_ARGS,
        "-bsf:v",
        f"setts=duration={module.TICKS_PER_FRAME}",
    ]
    return module


def convert_job(job: tuple[str, str, str, str]) -> dict[str, Any]:
    """Convert one episode in an isolated process and validate the result."""
    reference, source, task, output = job
    module = load_converter(reference)
    started = time.monotonic()
    episode = module.export_episode((source, task, output))
    if episode is None:
        raise RuntimeError(f"Conversion skipped {source}")
    seconds = time.monotonic() - started
    directory = Path(output) / episode
    metadata = validate(directory)
    return {
        "source": source,
        "task": task,
        "directory": str(directory),
        "num_steps": metadata["num_steps"],
        "conversion_seconds": seconds,
        "bytes": sum(p.stat().st_size for p in directory.iterdir() if p.is_file()),
    }
