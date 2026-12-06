"""Checkpoint utilities for resuming the generation pipeline.

Each checkpoint file holds the questions after one step together with the tracking of
all validation stages up to that step, written in one atomic replace, so the two can
never disagree after a crash. A model's generation checkpoint also holds the model's
writer answers with their tries. The run folder also holds a manifest with the run
settings, and a resume with other settings is refused. The settings include the hashes
of the model files. The manifest also lists the environment of every attempt (code,
libraries and hardware).
"""

from dataclasses import asdict
import json
import logging
import os
from typing import Any

from dataset_dataclasses.question import Question, question_from_dict
from dataset_dataclasses.council_tracking import GenerationAnswerRecord, StageResult
from utils.run_records import warn_on_environment_change, write_text_atomic

logger = logging.getLogger(__name__)

# The format of the checkpoints and of their records. A resume of a folder with another
# version is refused, so raise it whenever a change alters what a checkpoint holds or what
# a stage decides.
CHECKPOINT_FORMAT_VERSION = 11
MANIFEST_FILENAME = "generation_manifest.json"


def write_json_atomic(path: str, data: Any) -> None:
    """Write JSON so that readers see either the old file or the complete new one."""
    write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=4))


def _normalize(settings: dict) -> dict:
    """Return the settings as they read back from JSON, so that saved and new settings compare equal."""
    return json.loads(json.dumps(settings, ensure_ascii=False, default=str))


def prepare_run_folder(folder: str, settings: dict, resume: bool,
                       attempt_info: dict[str, Any] | None = None) -> None:
    """Record the run settings in the folder, or check them before a resume.

    Args:
        attempt_info: The environment of this attempt, appended to the manifest's
            list of attempts. A resume warns when its code, libraries or SQLite differ from
            the previous attempt's. None records nothing, for callers without an environment.

    Raises:
        ValueError: when resuming with settings that differ from the recorded ones, or
            when a new run would write into a folder that already holds a run.
    """
    os.makedirs(folder, exist_ok=True)
    normalized = _normalize(settings)
    manifest_path = os.path.join(folder, MANIFEST_FILENAME)
    if os.path.isfile(manifest_path):
        if not resume:
            raise ValueError(
                f"{folder} already holds a generation run. Use --resume to continue it, "
                f"or give a new intermediate results folder."
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"{manifest_path}: unsupported checkpoint format {manifest.get('format_version')}.")
        recorded = manifest["settings"]
        if recorded != normalized:
            differing = sorted(key for key in set(recorded) | set(normalized)
                               if recorded.get(key) != normalized.get(key))
            raise ValueError(
                f"Refusing to resume: the settings differ from those recorded in {manifest_path} "
                f"for {differing}. Use the original settings or a new folder."
            )
        if attempt_info is not None:
            attempt = _normalize(attempt_info)
            if manifest["attempts"]:
                warn_on_environment_change(manifest["attempts"][-1], attempt)
            manifest["attempts"] = manifest["attempts"] + [attempt]
            write_json_atomic(manifest_path, manifest)
        return

    if resume:
        logger.warning("--resume: %s holds no generation run, so this run starts from the beginning.", folder)
    write_json_atomic(manifest_path, {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "settings": normalized,
        "attempts": [_normalize(attempt_info)] if attempt_info is not None else [],
    })


def load_manifest(folder: str) -> dict[str, Any] | None:
    """Return the run manifest of an intermediate folder (settings and attempts), or None if it has none."""
    manifest_path = os.path.join(folder, MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        return None
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _checkpoint_path(folder: str, label: str) -> str:
    return os.path.join(folder, f"intermediate_{label}.json")


def has_checkpoint(folder: str, label: str) -> bool:
    """Return whether the folder holds the checkpoint of a step."""
    return os.path.isfile(_checkpoint_path(folder, label))


def save_checkpoint(folder: str, label: str,
                    questions: list[Question], tracking: list[StageResult],
                    generation_answers: list[GenerationAnswerRecord] | None = None) -> None:
    """Save the questions and the tracking of the stages so far, together and atomically.

    Args:
        generation_answers: A model's writer answers, for its generation checkpoint.
    """
    write_json_atomic(_checkpoint_path(folder, label), {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "label": label,
        "questions": [q.to_dict() for q in questions],
        "tracking": [asdict(s) for s in tracking],
        "generation_answers": [asdict(a) for a in generation_answers or []],
    })


def load_checkpoint(folder: str | None, label: str
                    ) -> tuple[list[Question], list[StageResult], list[GenerationAnswerRecord]] | None:
    """Load the questions, the tracking and the writer answers of a checkpoint, or None if it does not exist."""
    if folder is None:
        return None
    path = _checkpoint_path(folder, label)
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = [question_from_dict(d) for d in data["questions"]]
    tracking = [StageResult.from_dict(s) for s in data["tracking"]]
    generation_answers = [GenerationAnswerRecord.from_dict(a) for a in data["generation_answers"]]
    logger.info("Resumed from checkpoint '%s' (%d questions)", label, len(questions))
    return questions, tracking, generation_answers
