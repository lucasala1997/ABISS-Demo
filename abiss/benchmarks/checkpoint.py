"""The benchmark's checkpoint: one rolling file per run, from which a stopped run resumes.

The file is intermediate_latest.json in the run's intermediate folder, replaced after each
system's classification, each system's answers of a step, each chunk of the simulated
user's answers and the evaluation (see BenchmarkCheckpointState for the phases). A resume
must match the run's protocol (check_resume_metadata), and it logs a warning when the code,
the libraries or the input files changed (utils.run_records.warn_on_environment_change).
"""
from dataclasses import dataclass, field
import json
import logging
import os
from typing import Any

from utils.model_configs import model_folder_name
from utils.run_records import write_text_atomic


logger = logging.getLogger(__name__)

# The format version of the checkpoints. A resume refuses a checkpoint of another version,
# because its fields and its council state would not match this code.
CHECKPOINT_FORMAT_VERSION = 14

LATEST_CHECKPOINT_FILENAME = "intermediate_latest.json"


@dataclass
class BenchmarkCheckpointState:
    """One checkpoint of a benchmark run.

    The phases, in the order of a run:
    - "during_classification": the first systems_done systems have classified, and only they
      are in systems;
    - "after_classification": every system has classified;
    - "during_system_step": the first systems_done systems have answered the step;
    - "after_system_step": every system has answered the step, and the simulated user has not started;
    - "during_user_step": the simulated user has answered the chunks before next_user_chunk_start;
    - "after_step": the step is complete;
    - "evaluated": EX and the feedback grading are done, and each system's entry also holds its
      "feedback_votes", so that a stop while the result files are written grades nothing
      again.
    """
    format_version: int
    run_metadata: dict[str, Any]
    phase: str
    step: int | None
    next_user_chunk_start: int
    systems: dict[str, dict[str, Any]]
    user_council_state: dict[str, Any] | None = None
    # Environment of every attempt of this run, oldest first
    attempts: list[dict[str, Any]] = field(default_factory=list)
    # How many systems, in their order, finished the phase's own work: set in the phases
    # "during_classification" and "during_system_step", None in the others
    systems_done: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "run_metadata": self.run_metadata,
            "phase": self.phase,
            "step": self.step,
            "next_user_chunk_start": self.next_user_chunk_start,
            "systems": self.systems,
            "user_council_state": self.user_council_state,
            "attempts": self.attempts,
            "systems_done": self.systems_done,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchmarkCheckpointState":
        if d.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format version: {d.get('format_version')} "
                f"(expected {CHECKPOINT_FORMAT_VERSION})."
            )
        return cls(
            format_version=d["format_version"],
            run_metadata=d["run_metadata"],
            phase=d["phase"],
            step=d["step"],
            next_user_chunk_start=d["next_user_chunk_start"],
            systems=d["systems"],
            user_council_state=d["user_council_state"],
            attempts=d["attempts"],
            systems_done=d["systems_done"],
        )


def latest_checkpoint_phase(folder: str) -> str | None:
    """The phase of the folder's rolling checkpoint, or None when the folder holds none.

    The phase "evaluated" is saved only in the rolling checkpoint. do_interaction.py reads it
    before any model loads, to learn whether a resume only writes the result files again.
    Only the phase is read here: Benchmark.run validates the checkpoint.
    """
    path = os.path.join(folder, LATEST_CHECKPOINT_FILENAME)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).get("phase")


def has_checkpoint(folder: str) -> bool:
    """Whether the folder holds a checkpoint of some run."""
    return os.path.isfile(os.path.join(folder, LATEST_CHECKPOINT_FILENAME))


def read_checkpoint(folder: str) -> tuple[str, BenchmarkCheckpointState] | None:
    """The run's checkpoint with its path, or None when the folder holds none."""
    latest_path = os.path.join(folder, LATEST_CHECKPOINT_FILENAME)
    if not os.path.isfile(latest_path):
        return None
    with open(latest_path, 'r') as f:
        data = json.load(f)
    return latest_path, BenchmarkCheckpointState.from_dict(data)


def write_checkpoint(folder: str, checkpoint: BenchmarkCheckpointState) -> None:
    """Replace the run's checkpoint, so that a stopped run can resume from it."""
    latest_path = os.path.join(folder, LATEST_CHECKPOINT_FILENAME)
    write_text_atomic(latest_path, json.dumps(checkpoint.to_dict(), indent=4))
    logger.info("Updated the checkpoint: %s", latest_path)


# Run settings that a resume records but does not compare: where the inputs lie and the
# hashes of their files. A resume after a move to another folder, or after a change of a
# database file, continues with a warning, and the result file records the new values.
# questions_sha256 still pins the questions themselves.
RECORDED_ONLY_KEYS = frozenset({"db_root_path", "question_paths", "question_file_sha256", "database_sha256",
                                "column_descriptions_sha256", "model_files_sha256", "large_references"})


def protocol(metadata: dict[str, Any]) -> dict[str, Any]:
    """The run settings that a resume must match, with each model reduced to its folder name."""
    settings = {key: value for key, value in metadata.items() if key not in RECORDED_ONLY_KEYS}
    for key in ("system_models", "council_models", "feedback_models"):
        if key in settings:
            settings[key] = [model_folder_name(model) for model in settings[key]]
    for key in ("system_sampling", "council_sampling"):
        if settings.get(key):
            settings[key] = [{**record, "model": model_folder_name(record["model"])} for record in settings[key]]
    if "system_class" in settings:
        settings["system_class"] = settings["system_class"]["spec"]
    return settings


def check_resume_metadata(saved: dict[str, Any], current: dict[str, Any], checkpoint_path: str) -> None:
    """Refuse a resume whose protocol differs from the checkpoint's, and warn about changed input records.

    Raises:
        ValueError: If a run setting outside RECORDED_ONLY_KEYS differs; the error names the
            first five settings with their saved and current values.
    """
    saved_protocol, current_protocol = protocol(saved), protocol(current)
    changed_records = sorted(key for key in set(saved) | set(current) if saved.get(key) != current.get(key)
                             and saved_protocol.get(key) == current_protocol.get(key))
    if changed_records:
        logger.warning("Since the previous attempt of this run, these input records changed: %s",
                       ", ".join(changed_records))
    saved, current = saved_protocol, current_protocol
    mismatch_keys = sorted(
        key for key in set(saved) | set(current)
        if saved.get(key) != current.get(key)
    )
    if not mismatch_keys:
        return

    mismatch_preview = ", ".join(mismatch_keys[:5])
    if len(mismatch_keys) > 5:
        mismatch_preview += ", ..."
    raise ValueError(
        f"Checkpoint metadata mismatch for resume at '{checkpoint_path}'. "
        f"Mismatched fields: {mismatch_preview}. Saved and current values: "
        + "; ".join(f"{key}: saved {json.dumps(saved.get(key), default=str)[:300]}, "
                    f"now {json.dumps(current.get(key), default=str)[:300]}" for key in mismatch_keys[:5])
    )
