"""Checks and records around one benchmark run, used by do_interaction.py.

The checks run before any model is loaded, so that a wrong path or a broken input
stops the run in seconds instead of after hours of GPU time. The records describe the
code, libraries, hardware and input files of each run.
"""
from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

from dataset_dataclasses.benchmark import Results
from dataset_dataclasses.council_tracking import BenchmarkTrackingReport
from dataset_dataclasses.question import Question, group_id_of, question_from_dict
from db_datasets.db_dataset import QUERY_CACHE_MAX_ROWS, DBDataset
from db_datasets.sql_clock import reads_the_clock
from utils.model_configs import model_folder_name
from utils.run_records import tracking_path_for, write_text_atomic


logger = logging.getLogger(__name__)


# Longest list of problems printed in one error message
_MAX_LISTED_PROBLEMS = 100


def check_output_paths(output_paths: list[str], overwrite: bool) -> None:
    """Refuse result and tracking files that would collide or replace earlier files.

    Two systems of one run may not share a file, and an existing file is
    replaced only with an explicit overwrite.
    """
    paths = [path for output_path in output_paths for path in (output_path, tracking_path_for(output_path))]
    resolved = [Path(path).resolve() for path in paths]
    duplicates = sorted({str(path) for path in resolved if resolved.count(path) > 1})
    if duplicates:
        raise ValueError(f"Several outputs of this run would be written to the same file: {duplicates}")
    existing = [path for path in paths if os.path.exists(path)]
    if existing and not overwrite:
        raise ValueError(
            f"Output files already exist: {existing}. Choose new output paths, "
            f"or pass --overwrite to replace them."
        )


def load_questions(path: str) -> list[Question]:
    """Load a question file strictly and list every record that does not load."""
    with open(path, "r", encoding="utf-8") as f:
        raw_questions = json.load(f)
    questions: list[Question] = []
    problems: list[str] = []
    for index, record in enumerate(raw_questions):
        try:
            questions.append(question_from_dict(record))
        except (KeyError, TypeError, ValueError, AssertionError) as e:
            problems.append(f"record {index}: {type(e).__name__}: {e}")
    if problems:
        raise ValueError(
            f"{len(problems)} of {len(raw_questions)} question records in '{path}' do not load:\n"
            + _format_problems(problems)
        )
    return questions


def load_question_files(paths: list[str]) -> list[Question]:
    """Load the question files of one dataset strictly and merge them in the given order.

    A dataset can come from several question files, and each question may appear in only one of
    them. So a question found in two files is an error: same database and same question text, the
    duplicate rule of Stage 1, or the same ambiguity_group_id. Within one file the two meanings of
    a question share their text, which is fine.

    Raises:
        ValueError: If a file does not load (see load_questions), or with every question
            and ambiguity group that appears in more than one file.
    """
    questions: list[Question] = []
    first_file_by_text: dict[tuple[str, str], str] = {}
    first_file_by_group: dict[str, str] = {}
    problems: list[str] = []
    for path in paths:
        file_questions = load_questions(path)
        texts = {(q.db_id, q.question) for q in file_questions}
        groups = {group_id_of(q) for q in file_questions} - {None}
        for db_id, text in sorted(texts):
            if (db_id, text) in first_file_by_text:
                problems.append(f"{db_id}: {text[:80]!r} is in '{first_file_by_text[(db_id, text)]}' and '{path}'")
            else:
                first_file_by_text[(db_id, text)] = path
        for group in sorted(groups):
            if group in first_file_by_group:
                problems.append(f"ambiguity group {group} is in '{first_file_by_group[group]}' and '{path}'")
            else:
                first_file_by_group[group] = path
        questions.extend(file_questions)
    if problems:
        raise ValueError(f"{len(problems)} questions appear in more than one question file, so the files "
                         f"cannot be merged:\n" + _format_problems(problems))
    return questions


def leave_out_clock_references(questions: list[Question]) -> tuple[list[Question], list[str]]:
    """Leave out every draw unit that holds a reference that reads the clock.

    A reference whose rows change with the day cannot be a stable answer key. A unit is a
    single question, or the two meanings of an ambiguous question, which share an
    ambiguity_group_id and which utils/balancing.py draws together; a pair is left out whole
    when either meaning reads the clock (reads_the_clock). do_interaction.py calls this when
    it loads the questions, before balancing and before the oracle filter, so that every mode
    of the benchmark evaluates the same pool. A warning names what is left out.

    Returns:
        The kept questions, in their order, and the sorted identifiers of the questions left
        out, partners included. A question without a question_id is named by its database and text.
    """
    def name_of(question: Question) -> str:
        return question.question_id if question.question_id is not None else f"{question.db_id}: {question.question!r}"

    clock = [question for question in questions if question.sql is not None and reads_the_clock(question.sql)]
    clock_pairs = {group_id_of(question) for question in clock} - {None}
    left_out = {id(question) for question in clock} | {
        id(question) for question in questions if group_id_of(question) in clock_pairs}
    kept = [question for question in questions if id(question) not in left_out]
    excluded = sorted(name_of(question) for question in questions if id(question) in left_out)
    if excluded:
        units = len(clock_pairs) + sum(1 for question in clock if group_id_of(question) is None)
        logger.warning("Left out %d draw units (%d questions) whose reference reads the current date or time: %s",
                       units, len(excluded), ", ".join(excluded))
    return kept, excluded


@dataclass(frozen=True)
class ReferenceCheck:
    """What check_databases_and_references records for the run metadata.

    Attributes:
        large_references: Each reference that returns more than QUERY_CACHE_MAX_ROWS rows, as
            {"question_id": ..., "rows": ...}, in the order of the questions. Such a reference
            is never cached, so it runs again at every comparison of EX.
    """
    large_references: list[dict[str, Any]]


def check_databases_and_references(db: DBDataset, questions: list[Question]) -> ReferenceCheck:
    """Check every database file and every reference SQL of the questions before a run.

    Every database that a question uses must exist. Every solvable question must have a
    reference SQL, and every reference SQL must run within the dataset's time limit (the
    limit that scoring uses) and return at least one row. The successful results stay in
    the dataset's query cache, which scoring reuses. A reference that returns more than
    QUERY_CACHE_MAX_ROWS rows is not refused, but a warning lists it with its row count, and
    the result records it. A reference that reads the clock is not refused
    here: leave_out_clock_references leaves it out before balancing.

    do_interaction.py runs the check on the questions that the run evaluates, after balancing.

    Returns:
        The large references, for the run metadata.

    Raises:
        ValueError: With the list of every problem found.
    """
    problems: list[str] = []
    large_references: list[dict[str, Any]] = []
    found: set[str] = set()
    for db_id in sorted({question.db_id for question in questions}):
        # The dataset's own path rule, so that the check sees the file that the run opens
        db_path = db.db_path(db_id)
        if os.path.isfile(db_path):
            found.add(db_id)
        else:
            problems.append(f"{db_id}: database file not found at '{db_path}'")

    for question in questions:
        if question.db_id not in found:
            continue
        label = f"{question.db_id}: {question.question[:80]!r}"
        if question.sql is None:
            if question.category.is_solvable():
                problems.append(f"{label}: solvable question without reference SQL")
            continue
        execution = db.execute_query_detailed(question.db_id, question.sql)
        if execution.timed_out:
            problems.append(f"{label}: reference SQL timed out after {db.max_execution_time} s")
        elif not execution.ok:
            problems.append(f"{label}: reference SQL fails: {execution.error}")
        elif not execution.rows:
            problems.append(f"{label}: reference SQL returns no rows")
        elif len(execution.rows) > QUERY_CACHE_MAX_ROWS:
            large_references.append({"question_id": question.question_id, "rows": len(execution.rows)})

    if problems:
        raise ValueError(
            f"{len(problems)} problems with the databases or reference SQL of {len(questions)} questions:\n"
            + _format_problems(problems)
        )
    if large_references:
        logger.warning("%d reference SQL queries return more than %d rows, so they are never cached and are slow "
                       "to score: %s", len(large_references), QUERY_CACHE_MAX_ROWS,
                       ", ".join(f"{entry['question_id']} ({entry['rows']} rows)" for entry in large_references))
    return ReferenceCheck(large_references=large_references)


def check_model_paths(model_names: list[str]) -> None:
    """Raise if a model given as an absolute path has no folder there.

    This catches a mistyped council model at startup instead of when it is first loaded,
    which can be hours into a run. Relative names and hub ids are left to vLLM.
    """
    missing = [name for name in model_names if os.path.isabs(name) and not os.path.isdir(name)]
    if missing:
        raise ValueError(f"Model folders not found: {sorted(set(missing))}")


def system_names_for(system_models: list[str], system_names: list[str] | None) -> list[str]:
    """Return the name of each tested system: the given --system_names, or else its model's folder name.

    The name is the system's agent_name, the name in its result file. The council flags its
    own votes on a system by the system's model, never by this name (is_tested_system), so two
    systems on one model may carry two names.

    Raises:
        ValueError: If the names are not one per model, if a name is empty or has spaces at
            its ends, or if two systems share a name, because the analysis tells systems apart
            by their names.
    """
    if system_names is None:
        names = [model_folder_name(model) for model in system_models]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"Two --system_models entries have the same folder name {repeated}, which would be "
                             f"both systems' name; give each system its own name with --system_names.")
        return names
    if len(system_names) != len(system_models):
        raise ValueError(f"--system_names must give one name per --system_models entry "
                         f"({len(system_names)} names, {len(system_models)} models).")
    bad = [name for name in system_names if not name.strip() or name != name.strip()]
    if bad:
        raise ValueError(f"--system_names holds an empty name or a name with spaces at its ends: {bad}")
    repeated = sorted({name for name in system_names if system_names.count(name) > 1})
    if repeated:
        raise ValueError(f"--system_names gives two systems the same name: {repeated}")
    return list(system_names)


def write_outputs(output_paths: list[str],
                  all_results: list[tuple[Results, BenchmarkTrackingReport]],
                  overwrite: bool) -> None:
    """Write each system's result file and council tracking file.

    The paths are checked again, because a file may have appeared during a long run.
    Every payload is serialized before the first file is written, so a serialization
    error leaves no output at all, and each file is replaced atomically, so an
    interrupted write never leaves a truncated file. The result file holds Results, and
    the tracking file BenchmarkTrackingReport.

    Raises:
        ValueError: If the paths are not one per system, or if a path is refused by
            check_output_paths.
    """
    if len(output_paths) != len(all_results):
        raise ValueError(f"{len(output_paths)} output paths for {len(all_results)} systems")
    check_output_paths(output_paths, overwrite)
    files: list[tuple[str, str]] = []
    for output_path, (results, report) in zip(output_paths, all_results):
        files.append((output_path, json.dumps(results.to_dict(), indent=4)))
        files.append((tracking_path_for(output_path), json.dumps(asdict(report), indent=2, ensure_ascii=False)))
    for path, text in files:
        write_text_atomic(path, text)


def _format_problems(problems: list[str]) -> str:
    listed = "\n".join(f"  {problem}" for problem in problems[:_MAX_LISTED_PROBLEMS])
    if len(problems) > _MAX_LISTED_PROBLEMS:
        listed += f"\n  ... and {len(problems) - _MAX_LISTED_PROBLEMS} more"
    return listed
