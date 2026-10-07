import csv
import dataclasses
import glob
import json
import os
import secrets
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import absl.flags as flags
import ml_collections
import numpy as np
import wandb

RUN_METADATA_FILENAME = "run_metadata.json"


def jsonable(value: object) -> object:
    """Convert NumPy values, dataclasses, and paths for JSON output."""
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def repo_revision() -> dict[str, str | bool | None]:
    """Record the repository commit and whether it has local changes."""
    root = Path(__file__).resolve().parent.parent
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


class TrainingLoggers:
    """Own training log sinks, resumed history, and elapsed training time."""

    def __init__(self, run=None, train=None, validation=None, restore_directory=None):
        self.run = run
        self.train = train
        self.validation = validation
        self.restore_directory = restore_directory
        self.log_floor = int(run.step) if run is not None else 0
        self.previous_seconds = float(train.last_row.get("time/total_time", 0.0)) if train is not None else 0.0

    def start(self, step):
        """Start timing after initialization and checkpoint restoration."""
        self.first_time = self.last_time = time.monotonic()
        self.last_step = step
        if self.run is not None and self.log_floor > step + 1:
            print(f"Checkpoint step {step} trails W&B history; logging resumes at step {self.log_floor}.")

    def time_metrics(self, step):
        now = time.monotonic()
        metrics = {
            "time/epoch_time": (now - self.last_time) / (step - self.last_step),
            "time/total_time": self.previous_seconds + now - self.first_time,
        }
        self.last_time, self.last_step = now, step
        return metrics

    def log(self, metrics, step):
        """Write each metric family to CSV and send one combined W&B record."""
        for logger, prefixes in ((self.train, ("training/", "time/")), (self.validation, ("validation/",))):
            row = {key: value for key, value in metrics.items() if key.startswith(prefixes)}
            if logger is not None and row:
                logger.log(row, step=step)
        if self.run is not None and metrics and step >= self.log_floor:
            self.run.log(metrics, step=step)

    def close(self):
        for logger in (self.train, self.validation):
            if logger is not None:
                logger.close()
        if self.run is not None:
            self.run.finish()


def setup_training_logging(training_flags):
    """Configure logging and update flags with the selected experiment directory.

    Restoring a full TrainState checkpoint resumes the saved run by default, and continues writing to the same logs.
    """
    restore_directory = None
    if training_flags.restore_path is not None:
        training_flags.restore_path = os.path.expanduser(training_flags.restore_path)
        restore_directory = find_run_directory(training_flags.restore_path)
    if training_flags.test:
        return TrainingLoggers(restore_directory=restore_directory)

    resume = training_flags.restore_path is not None and training_flags.resume_wandb
    if resume:
        run_directory = restore_directory
    else:
        run_directory = (
            Path(training_flags.save_dir)
            / training_flags.project
            / training_flags.run_group
            / get_exp_name(training_flags.seed)
        )
    training_flags.save_dir = str(run_directory)
    run = setup_wandb(
        project=training_flags.project,
        group=training_flags.run_group,
        name=run_directory.name,
        mode=os.environ.get("WANDB_MODE", "online"),
        resume_from_restore_path=training_flags.restore_path if resume else None,
        run_directory=run_directory,
    )
    training_flags.project = run.project
    training_flags.run_group = run.group or training_flags.run_group

    # Save the flags for the restart separately from the original (in case they differ).
    with (run_directory / ("resume_flags.json" if resume else "flags.json")).open("w") as stream:
        json.dump(get_flag_dict(), stream)
    return TrainingLoggers(
        run=run,
        train=CsvLogger(run_directory / "train.csv", append=resume),
        validation=CsvLogger(run_directory / "validation.csv", append=resume),
        restore_directory=restore_directory,
    )


class CsvLogger:
    """CSV logger for logging metrics to a CSV file."""

    def __init__(self, path, *, append=False):
        self.path = path
        self.header = None
        self.file = None
        self.append = append
        self.last_step = -1
        self.last_row = {}
        if append and Path(path).is_file():
            # A killed writer may leave an incomplete final CSV record.
            with open(path, "rb+") as stream:
                content = stream.read()
                if content and not content.endswith(b"\n"):
                    stream.truncate(content.rfind(b"\n") + 1)
            with open(path, newline="") as stream:
                reader = csv.DictReader(stream)
                self.header = reader.fieldnames
                for row in reader:
                    if row.get("step"):
                        self.last_step = max(self.last_step, int(row["step"]))
                        self.last_row = row
        self.disallowed_types = (wandb.Image, wandb.Video, wandb.Histogram)

    def log(self, row, step):
        row["step"] = step
        if step <= self.last_step:
            return
        if self.file is None:
            self.file = open(self.path, "a" if self.append else "w")
            if self.header is None:
                self.header = [k for k, v in row.items() if not isinstance(v, self.disallowed_types)]
                self.file.write(",".join(self.header) + "\n")
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(",".join([str(filtered_row.get(k, "")) for k in self.header]) + "\n")
        else:
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(",".join([str(filtered_row.get(k, "")) for k in self.header]) + "\n")
        self.file.flush()
        self.last_step = step
        self.last_row = dict(row)

    def close(self):
        if self.file is not None:
            self.file.close()


def get_exp_name(seed):
    """Return the experiment name."""
    exp_name = ""
    exp_name += f"sd{seed:03d}_"
    if "SLURM_JOB_ID" in os.environ:
        exp_name += f"s_{os.environ['SLURM_JOB_ID']}."
    if "SLURM_PROCID" in os.environ:
        exp_name += f"{os.environ['SLURM_PROCID']}."
    exp_name += f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_name += f"_{secrets.token_hex(3)}"

    return exp_name


def get_flag_dict():
    """Return the dictionary of flags."""
    flag_dict = {k: getattr(flags.FLAGS, k) for k in flags.FLAGS if "." not in k}
    for k in flag_dict:
        if isinstance(flag_dict[k], ml_collections.ConfigDict):
            flag_dict[k] = flag_dict[k].to_dict()
    return flag_dict


def find_run_directory(restore_path):
    """Find the experiment directory containing metadata for a restore path."""
    if restore_path is None:
        raise ValueError("A restore path is required to resume a W&B run.")

    matched_paths = glob.glob(os.path.expanduser(os.fspath(restore_path)))
    if len(matched_paths) != 1:
        raise ValueError(f"Expected one restore path, found {len(matched_paths)}: {matched_paths}")

    candidate_path = Path(matched_paths[0]).resolve()
    if candidate_path.is_file():
        candidate_path = candidate_path.parent

    # Checkpoint directories may be nested below the experiment directory.
    for run_directory in (candidate_path, *candidate_path.parents):
        metadata_path = run_directory / RUN_METADATA_FILENAME
        flags_path = run_directory / "flags.json"
        if metadata_path.is_file() or flags_path.is_file():
            return run_directory

    raise FileNotFoundError(f"Could not find {RUN_METADATA_FILENAME} or flags.json above {candidate_path}.")


def save_wandb_run_metadata(run_directory, run):
    """Save the W&B identity needed to resume a run."""
    run_directory = Path(run_directory)
    run_directory.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": 1,
        "wandb_run_id": run.id,
        "entity": run.entity,
        "project": run.project,
        "group": run.group,
        "name": run.name,
    }
    metadata_path = run_directory / RUN_METADATA_FILENAME
    temporary_path = metadata_path.with_name(f".{metadata_path.name}.{secrets.token_hex(3)}.tmp")
    with temporary_path.open("w") as metadata_file:
        json.dump(metadata, metadata_file, indent=2, sort_keys=True)
        metadata_file.write("\n")
    os.replace(temporary_path, metadata_path)


def load_wandb_run_metadata(restore_path):
    """Load a saved W&B identity or uniquely recover one for a legacy run."""
    run_directory = find_run_directory(restore_path)
    metadata_path = run_directory / RUN_METADATA_FILENAME
    if metadata_path.is_file():
        with metadata_path.open() as metadata_file:
            metadata = json.load(metadata_file)
        required_fields = ("wandb_run_id", "entity", "project", "name")
        missing_fields = [field for field in required_fields if not metadata.get(field)]
        if missing_fields:
            raise ValueError(f"Missing fields in {metadata_path}: {missing_fields}")
        return metadata

    # Older runs can be identified by their saved project, group, and experiment directory name.
    flags_path = run_directory / "flags.json"
    with flags_path.open() as flags_file:
        saved_flags = json.load(flags_file)
    project = saved_flags.get("project")
    group = saved_flags.get("run_group")
    saved_run_directory = saved_flags.get("save_dir", str(run_directory))
    run_name = Path(saved_run_directory).name
    if not project or not run_name:
        raise ValueError(f"Legacy run metadata in {flags_path} does not identify a W&B project and run name.")

    api = wandb.Api()
    entity = os.environ.get("WANDB_ENTITY") or api.default_entity
    if not entity:
        raise ValueError("Could not determine the W&B entity. Set WANDB_ENTITY and retry.")
    candidate_runs = list(api.runs(f"{entity}/{project}", filters={"display_name": run_name}))
    if group is not None:
        candidate_runs = [run for run in candidate_runs if run.group == group]
    if len(candidate_runs) != 1:
        raise ValueError(
            f"Expected one legacy W&B run named {run_name!r} in {entity}/{project} with group {group!r}, "
            f"found {len(candidate_runs)}. Add {RUN_METADATA_FILENAME} to {run_directory} with the exact run identity."
        )

    run = candidate_runs[0]
    save_wandb_run_metadata(run_directory, run)
    return json.loads(metadata_path.read_text())


def setup_wandb(
    entity=None,
    project="project",
    group=None,
    name=None,
    mode="online",
    resume_from_restore_path=None,
    run_directory=None,
):
    """Create a run or strictly resume the identity saved beside its checkpoints."""
    run_metadata = None
    if resume_from_restore_path is not None:
        if mode != "online":
            raise ValueError("W&B resume requires online mode; use --noresume_wandb for a new offline run.")
        run_metadata = load_wandb_run_metadata(resume_from_restore_path)
        entity = run_metadata["entity"]
        project = run_metadata["project"]
        group = run_metadata.get("group")
        name = run_metadata["name"]
        print(f"Resuming W&B run {entity}/{project}/{run_metadata['wandb_run_id']}.")

    # Keep SDK files with the experiment so they survive process and /tmp cleanup.
    wandb_output_dir = tempfile.mkdtemp() if run_directory is None else os.fspath(run_directory)
    os.makedirs(wandb_output_dir, exist_ok=True)
    config = get_flag_dict()
    if run_metadata is not None:
        config.update(project=project, run_group=group)
    init_kwargs = dict(
        config=config,
        project=project,
        entity=entity,
        tags=[group] if group is not None else None,
        group=group,
        dir=wandb_output_dir,
        name=name,
        mode=mode,
        save_code=True,
    )
    if run_metadata is not None:
        init_kwargs.update(id=run_metadata["wandb_run_id"], resume="must", allow_val_change=True)
    run = wandb.init(**init_kwargs)
    if run_directory is not None:
        save_wandb_run_metadata(run_directory, run)
    return run
