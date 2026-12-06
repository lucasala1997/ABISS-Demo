"""The records of a run: the code's git state, the libraries, the hardware and the hashes of files
and model folders, which the generation and the benchmark write into their run manifests, and
the run's two logs, the usage log and the trace log, which the model adapters write.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any
import threading
import uuid

from db_datasets.column_descriptions import column_descriptions_sha256


logger = logging.getLogger(__name__)

# utils/run_records.py -> the repository root
CODE_DIR = Path(__file__).resolve().parents[1]

# Libraries whose versions can change model input, decoding or scoring
RECORDED_LIBRARIES = (
    "vllm", "torch", "transformers", "tokenizers", "flashinfer-python", "triton",
    "huggingface-hub", "jinja2", "pydantic", "sqlglot", "numpy",
    # The structured-output backend that decodes every copy into its format
    "xgrammar",
    # The tokenizer and chat template of a model that ships only Mistral's tekken.json,
    # which vLLM's "mistral" tokenizer mode reads (Mistral-Small-3.2)
    "mistral-common",
    # FlashInfer's optional prebuilt kernels. Where they are installed, vLLM uses them
    # instead of compiling its own, so they decide which kernels run (None when absent)
    "flashinfer-cubin", "flashinfer-jit-cache", "flashinfer-jit-cache-sm90a",
    # The SDKs that send a provider backend's requests, retry them and read the replies
    # (requirements-api.txt); vLLM also installs both. None when absent
    "openai", "anthropic",
)
# Files of a model folder that define its weights' configuration, sampling defaults and
# chat template. The safetensors index lists every weight tensor and the file that holds it.
RECORDED_MODEL_FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json",
    "chat_template.jinja", "chat_template.json", "model.safetensors.index.json",
    # Mistral's own tokenizer file, with its chat template, for "mistral" tokenizer mode
    "tekken.json",
)
# A Hugging Face hub commit hash
_HUB_COMMIT = re.compile(r"[0-9a-f]{40}")
def tracking_path_for(output_path: str) -> str:
    """Return the council tracking file that belongs to a result file."""
    return os.path.splitext(output_path)[0] + "_council_tracking.json"


def normalize_identifier(value: str) -> str:
    """A model or file as the run records it: its absolute path when it exists, else its name."""
    return os.path.abspath(value) if os.path.exists(value) else value


def file_sha256(path: str) -> str:
    """Hash a file in blocks, so that large databases do not need to fit in memory."""
    digest = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hashes(db: Any, db_ids: list[str], model_names: list[str]) -> dict[str, dict[str, Any]]:
    """The SHA-256 of a run's inputs, under the keys of the run settings.

    database_sha256 hashes each database file that the dataset's own path rule names (db.db_path), so
    the hash is of the file that the run opens. column_descriptions_sha256 hashes its column
    descriptions, which enter every prompt that shows the schema (None for a database without
    them). model_files_sha256 identifies each model by its configuration files (model_file_hashes).
    """
    return {
        "database_sha256": {db_id: file_sha256(db.db_path(db_id)) for db_id in db_ids},
        "column_descriptions_sha256": {db_id: column_descriptions_sha256(os.path.dirname(db.db_path(db_id)))
                                       for db_id in db_ids},
        "model_files_sha256": {name: model_file_hashes(name) for name in model_names},
    }


# The parts of an attempt's environment whose change a resume reports. Engine settings such as
# the GPU split are not compared, because the GPUs may change between attempts.
ENVIRONMENT_KEYS_TO_COMPARE = ("git", "library_versions", "sqlite_version")


def warn_on_environment_change(previous: dict[str, Any], current: dict[str, Any]) -> None:
    """Warn when a resume runs other code, libraries or SQLite than the previous attempt.

    Both attempts are in the run's record, so a reader can see that its outputs come from two
    versions.
    """
    changed = [
        key for key in ENVIRONMENT_KEYS_TO_COMPARE
        if key in previous and key in current and previous[key] != current[key]
    ]
    if changed:
        details = "; ".join(f"{key}: {previous[key]!r} against {current[key]!r}" for key in changed)
        logger.warning("The environment changed since the previous attempt of this run: %s", details)


def model_file_hashes(model_name: str) -> dict[str, Any]:
    """Identify a local model folder; empty for a hub id.

    The record maps each configuration file of RECORDED_MODEL_FILES to its sha256. It
    also holds "hub_commits" (the hub commits that the folder was downloaded from) when
    the folder tells them.
    """
    if not os.path.isdir(model_name):
        return {}
    record: dict[str, Any] = {}
    for file_name in RECORDED_MODEL_FILES:
        path = os.path.join(model_name, file_name)
        if os.path.isfile(path):
            record[file_name] = file_sha256(path)
    hub_commits = _hub_commits(model_name)
    if hub_commits:
        record["hub_commits"] = hub_commits
    return record


def _hub_commits(model_dir: str) -> list[str]:
    """Return the Hugging Face hub commits that a model folder was downloaded from, if it tells.

    A folder of the hub cache is named by its commit (.../snapshots/<commit>). A folder
    made with `huggingface-cli download --local-dir` keeps one metadata file per downloaded
    file, whose first line is the commit. More than one commit means a mixed folder.
    """
    commits: set[str] = set()
    resolved = Path(model_dir).resolve()
    if resolved.parent.name == "snapshots" and _HUB_COMMIT.fullmatch(resolved.name):
        commits.add(resolved.name)
    metadata_dir = resolved / ".cache" / "huggingface" / "download"
    if metadata_dir.is_dir():
        for metadata_file in metadata_dir.rglob("*.metadata"):
            try:
                first_line = metadata_file.read_text(encoding="utf-8").split("\n", 1)[0].strip()
            except (OSError, UnicodeDecodeError):
                continue
            if _HUB_COMMIT.fullmatch(first_line):
                commits.add(first_line)
    return sorted(commits)


def _run_command(command: list[str]) -> str | None:
    """Return a command's output, or None if it is unavailable or fails."""
    try:
        # A byte that is not UTF-8 (for example in a diff) is replaced, so that it cannot stop a run
        completed = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                   timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout


def _git_state(code_dir: Path) -> dict[str, Any]:
    """Commit and uncommitted changes of the code, with None for what git cannot tell."""
    git = ["git", "--no-optional-locks", "-C", str(code_dir)]
    commit = _run_command(git + ["rev-parse", "HEAD"])
    status = _run_command(git + ["status", "--porcelain"])
    diff = _run_command(git + ["diff", "HEAD"])
    return {
        "commit": commit.strip() if commit is not None else None,
        "dirty": bool(status.strip()) if status is not None else None,
        # Hash of the changes to tracked files; untracked files are not included
        "diff_sha256": sha256(diff.encode("utf-8")).hexdigest() if diff is not None else None,
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpus() -> list[str] | None:
    output = _run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if output is None:
        return None
    return [line.strip() for line in output.splitlines() if line.strip()]


def collect_environment(code_dir: Path = CODE_DIR) -> dict[str, Any]:
    """Describe the code, libraries and hardware of this attempt.

    Every part is optional: what cannot be read is recorded as None, and nothing that
    cannot be read stops a run.
    """
    return {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "command": sys.argv,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sqlite_version": sqlite3.sqlite_version,
        "library_versions": {name: _package_version(name) for name in RECORDED_LIBRARIES},
        "git": _git_state(code_dir),
        "gpus": _gpus(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def write_text_atomic(path: str, text: str) -> None:
    """Write a text file so that readers see either the old file or the complete new one."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=folder)
    try:
        # mkstemp makes the file readable by its owner only; give it the permissions that open() would give
        current_umask = os.umask(0)
        os.umask(current_umask)
        os.chmod(tmp_path, 0o666 & ~current_umask)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# Usage log: one JSON line per model load and per generation call, with
# token counts and times for the construction-cost estimate, and one end event per run
# attempt (see log_run_end). Nothing is written unless this environment variable names a file.
USAGE_LOG_ENV_VAR = "ABISS_USAGE_LOG"


# One append at a time in this process: the models of a council (ABISS_PARALLEL_MODELS) and the validation
# stages (ABISS_PARALLEL_STAGES) write their records from several threads, and a long write can reach the
# file in several pieces, which another thread's lines must not split
_APPEND_LOCK = threading.Lock()


def _append_json_lines(path: str, records: list[dict[str, Any]]) -> None:
    """Append records to a JSON-lines file in one write, and create its folder if needed."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = "".join(json.dumps(record, default=str) + "\n" for record in records)
    with _APPEND_LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(text)


def write_usage_record(record: dict[str, Any]) -> None:
    """Append one usage record as a JSON line, with a UTC time stamp and the process id.

    Does nothing when no usage log path is set.
    """
    path = os.environ.get(USAGE_LOG_ENV_VAR)
    if not path:
        return
    _append_json_lines(path, [{
        "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "pid": os.getpid(),
        **record,
    }])


# Trace log: one JSON line per answer of every model call, with the whole free
# output, reasoning included, and the copy as the engine wrote it. The records keep only
# the stated answer and the parsed copy, and point to their line by its trace id, so that
# the tracking files and checkpoints stay small. A full run may write gigabytes. The log only
# grows, so the lines of an attempt that stopped before its checkpoint stay in it, and no
# record points to them. Nothing is written unless this environment variable names a file.
TRACE_LOG_ENV_VAR = "ABISS_TRACE_LOG"


def trace_log_path() -> str | None:
    """The trace log's path, or None when no trace log is set, so that callers can skip building its records."""
    return os.environ.get(TRACE_LOG_ENV_VAR) or None


def write_trace_records(records: list[dict[str, Any]]) -> list[str]:
    """Append trace records as JSON lines in one write, each with a new trace id and a UTC time stamp.

    One write per batch keeps the file opens few, because a full campaign writes hundreds
    of thousands of lines.

    Returns:
        The records' trace ids, random hex strings, in order.

    Raises:
        ValueError: If no trace log path is set. Callers check trace_log_path first, so that
            no record ever points to a line that does not exist.
    """
    path = trace_log_path()
    if path is None:
        raise ValueError("No trace log path is set.")
    time_stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    trace_ids = [uuid.uuid4().hex for _ in records]
    _append_json_lines(path, [{"trace_id": trace_id, "time": time_stamp, **record}
                              for trace_id, record in zip(trace_ids, records)])
    return trace_ids


# How many characters of an error's message the end event keeps
_END_EVENT_ERROR_CHARS = 2000


@contextmanager
def log_run_end() -> Iterator[None]:
    """Write the end event of a run to the usage log when the block exits.

    The usage log records how each attempt of a run ended: "finished", or "stopped" with the
    error's type, its message cut to _END_EVENT_ERROR_CHARS characters and, for an error with a
    stage tag (models.model.NoValidAnswerError), that tag. The error then propagates unchanged.
    """
    try:
        yield
    # BaseException, so that an operator's interrupt is recorded too
    except BaseException as error:
        # A log that cannot be written must not replace the run's own error
        try:
            write_usage_record({
                "event": "end",
                "outcome": "stopped",
                "error_type": type(error).__name__,
                "error": str(error)[:_END_EVENT_ERROR_CHARS],
                "stage": getattr(error, "stage", None),
            })
        except OSError:
            logger.exception("Could not write the end event to the usage log")
        raise
    # A finished run must not fail on its log, or the launcher would report it as stopped
    try:
        write_usage_record({"event": "end", "outcome": "finished", "error_type": None, "error": None, "stage": None})
    except OSError:
        logger.exception("Could not write the end event to the usage log")
