"""Read result files and check that they can share one analysis.

The analysis never searches a folder for result files. It reads only the files
that the caller lists, directly or through a manifest, and it never writes over
one of them.
"""
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analysis.results.metrics import MODES

logger = logging.getLogger(__name__)


REQUIRED_RUN_KEYS: tuple[str, ...] = ("agent_name", "dataset_name", "user_name", "conversations", "run_metadata")
REQUIRED_CONVERSATION_KEYS: tuple[str, ...] = (
    "category_use", "question", "interactions", "recognition", "classification",
    "solved", "explained", "predicted_category", "predicted_sql", "predicted_feedback", "hedgeable", "hedged",
)


@dataclass
class Run:
    """One result file: the conversations of one system on one dataset."""
    path: Path
    sha256: str
    dataset: str
    # The system's name, the result file's agent_name
    system: str
    conversations: list[dict]
    # Settings that every run of one analysis must share (see `run_settings`)
    settings: dict[str, Any] = field(default_factory=dict)
    # The code versions that the run's attempts ran, for information (see `code_versions`)
    code: list[dict[str, Any]] = field(default_factory=list)
    # The SHA-256 of each database file that EX ran the queries on, by database id
    databases: dict[str, str] = field(default_factory=dict)


def _model_names(identifiers: list[str]) -> list[str]:
    """Folder names of the recorded model paths, the same names that `user_name` joins."""
    return [Path(identifier).name for identifier in identifiers]


def _council_sampling(records: list[dict]) -> dict[str, dict[str, Any]]:
    """Resolved free-step sampling of the council and the graders, by model folder name.

    The seed is left out: launches draw different samples anyway, so a different
    base seed does not make two runs incomparable.
    """
    return {Path(record["model"]).name: {key: value for key, value in record["resolved"].items() if key != "seed"}
            for record in records}


def code_versions(metadata: dict) -> list[dict[str, Any]]:
    """The distinct code versions that a run's attempts ran: the git commit and the hash of the uncommitted changes."""
    versions = {(git.get("commit"), git.get("diff_sha256"))
                for git in ((attempt.get("git") or {}) for attempt in metadata.get("attempts") or [])}
    return [{"commit": commit, "diff_sha256": diff} for commit, diff in sorted(versions, key=str)]


def run_settings(data: dict) -> dict[str, Any]:
    """Settings of one result file that must be equal across the runs of one analysis.

    They are the simulated user (`user_name`) and, from the `run_metadata`,
    `max_steps`, the user council, the feedback graders, the two token budgets,
    the copy allowance, the resolved sampling values of the council and the
    graders, the self-vote rule of the labels and grades (RECUSAL_RULE), so that
    runs graded under different rules never share a table, and whether the run is
    the oracle-knowledge condition, which never shares a table with the main runs.
    Model paths are reduced to their folder names, as in `user_name`, so that the
    same models under another mount point compare equal. The code version is not a
    setting: `load_runs` warns when it differs, and the summary records it.
    """
    settings: dict[str, Any] = {"user_name": data["user_name"]}
    metadata = data["run_metadata"]
    settings.update({
        "max_steps": metadata["max_steps"],
        "oracle_knowledge": metadata["oracle_knowledge"],
        "council_models": _model_names(metadata["council_models"]),
        "feedback_models": _model_names(metadata["feedback_models"]),
        "system_max_tokens": metadata["system_max_tokens"],
        "council_max_tokens": metadata["council_max_tokens"],
        "copy_max_tokens": metadata["copy_max_tokens"],
        "council_sampling": _council_sampling(metadata["council_sampling"]),
        "recusal": metadata["recusal"],
    })
    return settings


def load_run(path: str | Path) -> Run:
    """Read one result file and check its structure."""
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or any(key not in data for key in REQUIRED_RUN_KEYS):
        raise ValueError(f"{path}: expected a result object with keys {', '.join(REQUIRED_RUN_KEYS)}")
    conversations = data["conversations"]
    if not isinstance(conversations, list) or not conversations:
        raise ValueError(f"{path}: no conversations")
    for index, conv in enumerate(conversations):
        missing = [key for key in REQUIRED_CONVERSATION_KEYS if key not in conv]
        if missing:
            raise ValueError(f"{path}: conversation {index} lacks {', '.join(missing)}")
        if conv["category_use"] not in MODES:
            raise ValueError(f"{path}: conversation {index} has unknown mode {conv['category_use']!r}")
    if "database_sha256" not in data["run_metadata"]:
        raise ValueError(f"{path}: the run metadata lacks database_sha256, the hashes of the database files that EX "
                         f"ran the queries on, which the analysis compares between runs")
    return Run(
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        dataset=data["dataset_name"],
        system=data["agent_name"],
        conversations=conversations,
        settings=_settings_of(path, data),
        code=code_versions(data["run_metadata"]),
        databases=data["run_metadata"]["database_sha256"],
    )


def _settings_of(path: Path, data: dict) -> dict[str, Any]:
    try:
        return run_settings(data)
    except KeyError as error:
        raise ValueError(f"{path}: the run metadata lacks the setting {error}, which the analysis compares "
                         f"between runs") from error


def check_listed_once(paths: list[str | Path]) -> None:
    """Raise if a file is listed twice, by its resolved path, so that no input counts twice."""
    seen: set[Path] = set()
    for path in paths:
        resolved = Path(path).resolve()
        if resolved in seen:
            raise ValueError(f"The file {resolved} is listed twice")
        seen.add(resolved)


def _question_set(run: Run, mode: str) -> list[str]:
    """Sorted fingerprints of the questions of one mode, duplicates kept."""
    return sorted(
        hashlib.sha256(json.dumps(conv["question"], sort_keys=True).encode()).hexdigest()
        for conv in run.conversations
        if conv["category_use"] == mode
    )


def load_runs(paths: list[str | Path]) -> list[Run]:
    """Read the listed result files and check that they can be compared.

    Each (dataset, model) pair may appear once, so that a rerun or a second
    question set cannot silently enter an average. All runs must share the
    settings of `run_settings`, because the tables average them (the mode table
    and the interaction statistics) or compare them side by side (the overall
    table). Within a dataset, every run must hold the same questions in each mode
    it contains, because the tables compare models on the same questions. Runs from different code versions are
    accepted with a warning, and the summary lists each run's version. Runs of one
    dataset whose database files differ are accepted with a warning too, because EX
    runs the queries on these files.
    """
    if not paths:
        raise ValueError("No result files given")
    check_listed_once(paths)
    runs = [load_run(path) for path in paths]

    seen: dict[tuple[str, str], Path] = {}
    for run in runs:
        key = (run.dataset, run.system)
        if key in seen:
            raise ValueError(f"Two runs of {run.system} on {run.dataset}: {seen[key]} and {run.path}")
        seen[key] = run.path

    reference = runs[0]
    for run in runs[1:]:
        differing = sorted(
            name for name in reference.settings.keys() | run.settings.keys()
            if reference.settings.get(name) != run.settings.get(name)
        )
        if differing:
            details = "; ".join(
                f"{name}: {reference.settings.get(name)!r} against {run.settings.get(name)!r}" for name in differing
            )
            raise ValueError(
                f"{reference.system} on {reference.dataset} and {run.system} on {run.dataset} were run with "
                f"different settings, so they cannot share one analysis ({reference.path}, {run.path}): {details}."
            )
        if run.code != reference.code:
            logger.warning("%s on %s and %s on %s were run with different code versions: %r against %r",
                           reference.system, reference.dataset, run.system, run.dataset, reference.code, run.code)

    for dataset in sorted({run.dataset for run in runs}):
        dataset_runs = [run for run in runs if run.dataset == dataset]
        first = dataset_runs[0]
        for run in dataset_runs[1:]:
            changed = sorted(db_id for db_id in first.databases.keys() & run.databases.keys()
                             if first.databases[db_id] != run.databases[db_id])
            if changed:
                logger.warning("%s and %s on %s were scored on different files of the databases %s, "
                               "so their EX may differ for that reason alone",
                               first.system, run.system, dataset, ", ".join(changed))
        for mode in MODES:
            with_mode = [run for run in dataset_runs if any(conv["category_use"] == mode for conv in run.conversations)]
            if not with_mode:
                continue
            reference_set = _question_set(with_mode[0], mode)
            for run in with_mode[1:]:
                if _question_set(run, mode) != reference_set:
                    raise ValueError(
                        f"{dataset}, mode {mode}: {run.system} and {with_mode[0].system} were run on different questions"
                    )
    return runs


def read_manifest(path: str | Path) -> tuple[list[Path], list[str] | None]:
    """Read a manifest of result files.

    The manifest is a JSON object with a list `runs` of result file paths,
    relative to the manifest's folder or absolute, and an optional list
    `average_models` with the models to average over.
    """
    path = Path(path)
    manifest = json.loads(path.read_text())
    runs = manifest.get("runs") if isinstance(manifest, dict) else None
    if not isinstance(runs, list) or not runs or not all(isinstance(entry, str) for entry in runs):
        raise ValueError(f"{path}: 'runs' must be a non-empty list of file paths")
    average_models = manifest.get("average_models")
    if average_models is not None and (
        not isinstance(average_models, list) or not all(isinstance(model, str) for model in average_models)
    ):
        raise ValueError(f"{path}: 'average_models' must be a list of model names")
    return [path.parent / entry for entry in runs], average_models


def check_output_dir(output_dir: str | Path, output_names: list[str], input_paths: list[str | Path]) -> Path:
    """Return the resolved output folder, or raise if an output file would replace an input file."""
    resolved = Path(output_dir).resolve()
    inputs = {Path(path).resolve() for path in input_paths}
    for name in output_names:
        if resolved / name in inputs:
            raise ValueError(f"Refusing to overwrite the input file {resolved / name}")
    return resolved
