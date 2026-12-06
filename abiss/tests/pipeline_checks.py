"""Checks of what a generation run and a benchmark run write, shared by the CPU pipeline tests and the GPU suite.

The CPU tests run the entry points with fake models (tests/test_pipeline.py), the GPU suite
with real ones (tests/gpu/test_runs.py). Both call the same checks, so the checks that a
GPU run relies on are themselves tested on every CPU run. Each check raises AssertionError
with a message that names what is wrong.
"""
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from benchmarks.run_setup import check_databases_and_references, leave_out_clock_references, load_question_files, load_questions
from utils.run_records import tracking_path_for
from dataset_dataclasses.benchmark import Results
from dataset_dataclasses.council_tracking import (
    BenchmarkTrackingReport, GenerationTrackingReport, EVENT_GROUP_PARTNER_REMOVED, StageResult,
)
from dataset_dataclasses.question import Question, EXPECTED_GROUP_SIZE, group_id_of, is_ambiguous
from db_datasets.db_dataset import DBDataset
from generators.checkpoint import load_checkpoint, load_manifest
from generators.generator import Generator
from utils.balancing import BALANCE_SEED, balance_questions, category_key_from_dataclass, group_key_from_dataclass
from utils.model_configs import model_folder_name
from generators.sql_difficulty import classify_sql_difficulty
from validators.duplicate_removal import DuplicateRemoval

# The fields that Question.__eq__ leaves out, compared one by one
_FIELDS_OUTSIDE_EQUALITY: tuple[str, ...] = ("question_id", "generator_model", "requested_difficulty",
                                             "ambiguity_group_id")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@dataclass
class Checkpoint:
    """The questions and the stage records after one step of the validation."""
    label: str
    questions: list[Question]
    stages: list[StageResult]


@dataclass
class GenerationRun:
    """What one generation run wrote: its kept questions, its tracking file, its manifest and its checkpoints.

    checkpoints starts with the generated questions ("initial") and then holds one entry per
    validation step, in the order of Generator.validation_steps.
    """
    kept: list[Question]
    report: GenerationTrackingReport
    manifest: dict[str, Any]
    checkpoints: list[Checkpoint]
    steps: list[tuple[str, tuple]]  # (checkpoint label, question types that it checks) of each validation step


def validation_steps(db: DBDataset) -> list[tuple[str, tuple]]:
    """The checkpoint label and the question types of each validation step, in order."""
    generator = Generator(db=db, writer_models=[], council_models=[], competitor_categories=[], n_samples=1, seed=0,
                          intermediate_results_folder=None)
    return [(label, routes) for _, label, routes in generator.validation_steps]


def load_generation_run(output_path: str, run_folder: str, db: DBDataset) -> GenerationRun:
    """Load a finished generation run from its question file and its intermediate folder."""
    manifest = load_manifest(run_folder)
    assert manifest is not None, f"{run_folder} holds no run manifest."
    steps = validation_steps(db)
    checkpoints = []
    for label in ["initial"] + [label for label, _ in steps]:
        loaded = load_checkpoint(run_folder, label)
        assert loaded is not None, f"The run folder has no checkpoint '{label}'."
        questions, stages, _ = loaded
        checkpoints.append(Checkpoint(label, questions, stages))
    return GenerationRun(kept=load_questions(output_path), report=GenerationTrackingReport.load(tracking_path_for(output_path)),
                         manifest=manifest, checkpoints=checkpoints, steps=steps)


def routed_questions(questions: list[Question], routes: tuple) -> list[Question]:
    """The questions that a validation step checks: those of its question types, or all when it names none."""
    return [q for route in routes for q in questions if route(q)] if routes else list(questions)


def removed_by(stage: StageResult) -> int:
    """How many questions a stage removed: its failed checks and the partners that their groups lost."""
    return stage.validities.count(False) + sum(event.event == EVENT_GROUP_PARTNER_REMOVED for event in stage.events)


def check_output_is_the_last_checkpoint(run: GenerationRun, output_path: str) -> None:
    """The question file loads strictly, holds what it was written from, and equals the run's last checkpoint."""
    with open(output_path, encoding="utf-8") as f:
        assert [q.to_dict() for q in run.kept] == json.load(f), "The question file does not load back as written."
    last = run.checkpoints[-1].questions
    assert run.kept == last, "The question file differs from the questions of the last validation step."
    for name in _FIELDS_OUTSIDE_EQUALITY:
        assert [getattr(q, name, None) for q in run.kept] == [getattr(q, name, None) for q in last], \
            f"The question file's {name} values differ from those of the last validation step."


def check_question_ids_and_writer_answers(run: GenerationRun) -> None:
    """Every kept question has a unique id from a writer's question answer; every solvable one has SQL from an SQL answer."""
    ids = [q.question_id for q in run.kept]
    assert None not in ids, "A kept question has no id."
    assert len(set(ids)) == len(ids), f"Repeated question ids: {[i for i, n in Counter(ids).items() if n > 1]}"
    written = {step: {qid for answer in run.report.generation_answers if answer.step == step
                      for qid in answer.question_ids} for step in ("question", "sql")}
    assert set(ids) <= written["question"], \
        f"Kept questions without a question answer: {sorted(set(ids) - written['question'])}"
    for q in run.kept:
        if q.category.is_solvable():
            assert q.sql is not None, f"The solvable question {q.question_id} has no SQL."
            assert q.question_id in written["sql"], f"The SQL of {q.question_id} has no SQL answer."


def check_difficulty_labels(run: GenerationRun) -> None:
    """A solvable question's difficulty is measured from its SQL; an unsolvable one keeps the requested difficulty."""
    for q in run.kept:
        assert q.requested_difficulty is not None, f"{q.question_id} has no requested difficulty."
        if q.category.is_solvable():
            assert q.question_difficulty == classify_sql_difficulty(q.sql), \
                f"{q.question_id}: difficulty {q.question_difficulty} differs from its SQL's level."
        else:
            assert q.sql is None, f"The unsolvable question {q.question_id} has SQL."
            assert q.question_difficulty == q.requested_difficulty, \
                f"{q.question_id}: the unsolvable question's difficulty differs from the requested one."


def check_ambiguity_groups(run: GenerationRun) -> None:
    """Exactly the ambiguous solvable questions are in groups, and each group holds two meanings of one question."""
    groups: dict[str, list[Question]] = defaultdict(list)
    for q in run.kept:
        in_group = q.category.is_solvable() and not q.category.is_answerable()
        assert (group_id_of(q) is not None) == in_group, f"{q.question_id}: wrong group membership."
        if in_group:
            groups[group_id_of(q)].append(q)
    for group_id, members in groups.items():
        assert len(members) == EXPECTED_GROUP_SIZE, f"Group {group_id} has {len(members)} members."
        assert len({m.question for m in members}) == 1, f"The meanings of group {group_id} have different texts."
        hidden = [m.hidden_knowledge for m in members]  # type: ignore[union-attr]
        assert len(set(hidden)) == len(hidden), f"The meanings of group {group_id} share their hidden knowledge."


def check_stage_counts(run: GenerationRun) -> None:
    """Each stage removes exactly its failed checks and the partners of their groups, and the counts add up.

    The questions generated are those of the writers' question answers. The stage records
    only grow from one checkpoint to the next.
    """
    generated = sum(len(answer.question_ids) for answer in run.report.generation_answers if answer.step == "question")
    assert len(run.checkpoints[0].questions) == generated, "The validation did not start from the generated questions."
    total_removed = 0
    for before, after in zip(run.checkpoints, run.checkpoints[1:]):
        assert after.stages[:len(before.stages)] == before.stages, f"Step '{after.label}' changed earlier records."
        removed = sum(removed_by(stage) for stage in after.stages[len(before.stages):])
        assert len(before.questions) - len(after.questions) == removed, \
            f"Step '{after.label}' removed {len(before.questions) - len(after.questions)} questions, its records say {removed}."
        total_removed += removed
    assert generated - total_removed == len(run.kept), "Generated minus removed questions differs from the kept ones."


def check_stage_routing(run: GenerationRun) -> None:
    """Each validation step checks exactly the question types that it is routed to, and records a stage when it checks any."""
    for (label, routes), before, after in zip(run.steps, run.checkpoints, run.checkpoints[1:]):
        expected = routed_questions(before.questions, routes)
        new_stages = after.stages[len(before.stages):]
        if not expected:
            assert not new_stages, f"Step '{label}' recorded a stage without questions to check."
            continue
        [stage] = new_stages
        assert len(stage.validities) == len(expected), \
            f"Step '{label}' checked {len(stage.validities)} questions, {len(expected)} are routed to it."
        if stage.question_votes:
            assert Counter(v.question_id for v in stage.question_votes) == Counter(q.question_id for q in expected), \
                f"Step '{label}' voted on other questions than those routed to it."


def check_writer_flags(run: GenerationRun) -> None:
    """Every council vote says whether its model wrote the question: True exactly for the writer's folder name."""
    writer_of = {q.question_id: q.generator_model for q in run.checkpoints[0].questions}
    for stage in run.report.stages:
        ballots = [(qv.question_id, qv.votes) for qv in stage.question_votes]
        ballots += [(judgment.question_id, judgment.judge_votes) for judgment in stage.attempt_judgments]
        for question_id, votes in ballots:
            writer = writer_of[question_id]
            for vote in votes:
                assert vote.wrote_question is not None, f"{stage.stage_name}: a vote on {question_id} has no writer flag."
                assert vote.wrote_question == (model_folder_name(vote.model_name) == writer), \
                    f"{stage.stage_name}: the writer flag of {vote.model_name} on {question_id} is wrong."


def check_manifest_and_stage_order(run: GenerationRun, council: list[str] | None = None) -> None:
    """The tracking file keeps the run's manifest, and its stages are those of the last checkpoint.

    The manifest also records what a run must be traceable by: the code and library versions
    of each attempt, the hash of each database file and of each model's files.
    """
    assert run.report.run_manifest == run.manifest, "The tracking file's manifest differs from the run folder's."
    settings = run.manifest["settings"]
    assert run.report.stages == run.checkpoints[-1].stages, "The tracking file's stages differ from the last checkpoint."
    assert set(settings["database_sha256"]) == set(settings["db_ids"]), "A database of the run has no recorded hash."
    if council is not None:
        assert settings["validator_models"] == list(council), "The recorded council differs from the run's."
        assert set(settings["model_files_sha256"]) == set(council), "A council model has no recorded file hashes."
    assert run.manifest["attempts"], "The manifest records no attempt."
    for attempt in run.manifest["attempts"]:
        assert attempt["git"] and attempt["library_versions"], "An attempt lacks its code or library versions."


def check_references_and_repeats(run: GenerationRun, db: DBDataset) -> None:
    """Every kept reference SQL runs and returns rows, and no kept question repeats another."""
    check_databases_and_references(db, run.kept)
    assert all(DuplicateRemoval().validate(run.kept).validities), "A kept question repeats another kept question."


def check_generation_outputs(output_path: str, run_folder: str, db: DBDataset,
                             council: list[str] | None = None) -> GenerationRun:
    """Run every generation check on a finished run and return the loaded run."""
    run = load_generation_run(output_path, run_folder, db)
    check_output_is_the_last_checkpoint(run, output_path)
    check_question_ids_and_writer_answers(run)
    check_difficulty_labels(run)
    check_ambiguity_groups(run)
    check_stage_counts(run)
    check_stage_routing(run)
    check_writer_flags(run)
    check_manifest_and_stage_order(run, council)
    check_references_and_repeats(run, db)
    return run


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkRun:
    """One system's result file and tracking file."""
    path: str
    results: Results
    tracking: BenchmarkTrackingReport


def _fingerprint(question: dict) -> str:
    return json.dumps(question, sort_keys=True)


def expected_benchmark_questions(run_metadata: dict) -> list[Question]:
    """The questions that the benchmark must run, rebuilt from its metadata in do_interaction.py's order: the files,
    the databases, the units without a clock reference, the balancing and, in the oracle condition, the ambiguous meanings."""
    db_ids = set(run_metadata["db_ids"])
    questions = [q for q in load_question_files(run_metadata["question_paths"]) if q.db_id in db_ids]
    questions, excluded = leave_out_clock_references(questions)
    assert excluded == run_metadata["excluded_clock_references"], \
        f"the run left out {run_metadata['excluded_clock_references']}, the question files give {excluded}"
    if run_metadata["balanced"]:
        key = category_key_from_dataclass if run_metadata["balance_by"] == "category" else group_key_from_dataclass
        questions = balance_questions(questions, key, seed=BALANCE_SEED, cap=run_metadata["balance_cap"])
    if run_metadata.get("oracle_knowledge"):
        questions = [q for q in questions if is_ambiguous(q)]
    return questions


def check_conversation(conversation, max_steps: int, where: str = "") -> None:
    """One conversation: clarifications, then one final turn, and the evaluators' flags that fit its question."""
    def check(condition: bool, problem: str) -> None:
        assert condition, f"{where}: {problem}"
    turns = conversation.interactions
    check(1 <= len(turns) <= max_steps + 1, f"{len(turns)} turns")
    for turn in turns[:-1]:
        check(turn.system_response.system_question is not None, "a turn before the last is not a clarification")
        check(turn.relevance is not None and turn.user_response is not None, "a clarification has no label or answer")
    final = turns[-1].system_response
    check(final.system_question is None, "the last turn asks a question")
    check((conversation.predicted_sql, conversation.predicted_feedback) == (final.system_sql, final.system_feedback),
          "the prediction differs from the last turn")
    predicted_use = conversation.category_use.value == "predicted" and conversation.predicted_category is not None
    check((conversation.recognition is not None) == predicted_use, "recognition is set outside the predicted use")
    check((conversation.classification is not None) == predicted_use, "classification is set outside the predicted use")
    if conversation.question.category.is_solvable():
        check(conversation.solved in (True, False), "a solvable question has no solved flag")
        check(conversation.explained is (None if conversation.predicted_feedback is None else False),
              "a solvable question has a wrong explained flag")
    else:
        check(conversation.solved is (None if conversation.predicted_sql is None else False),
              "an unanswerable question has a wrong solved flag")
        check(conversation.explained in (True, False), "an unanswerable question has no explained flag")


def check_benchmark_outputs(result_paths: list[str]) -> list[BenchmarkRun]:
    """Check each system's result file and tracking file, and return them loaded.

    Every question that the run's settings select appears once in every category use, every
    conversation ends with one final turn, the evaluators set the flags that fit each
    question, every clarification has its council labels, every graded feedback its grades,
    and the metadata records what the run must be traceable by.
    """
    runs = []
    for path in result_paths:
        with open(path, encoding="utf-8") as f:
            results = Results.from_dict(json.load(f))
        with open(tracking_path_for(path), encoding="utf-8") as f:
            tracking = BenchmarkTrackingReport.from_dict(json.load(f))
        metadata = results.run_metadata or {}
        for key in ("recusal", "question_file_sha256", "database_sha256", "model_files_sha256", "attempts"):
            assert metadata.get(key), f"{path}: the run metadata lacks {key}."

        expected = sorted(_fingerprint(q.to_dict()) for q in expected_benchmark_questions(metadata))
        conversations = results.conversations
        assert len(conversations) == len(expected) * len(metadata["category_uses"]), \
            f"{path}: {len(conversations)} conversations for {len(expected)} questions and {len(metadata['category_uses'])} uses."
        for use in metadata["category_uses"]:
            questions = sorted(_fingerprint(c.question.to_dict()) for c in conversations if c.category_use.value == use)
            assert questions == expected, f"{path}: the questions of use '{use}' differ from the selected ones."

        clarifications = set()
        for index, conversation in enumerate(conversations):
            check_conversation(conversation, metadata["max_steps"], f"{path}, conversation {index}")
            clarifications |= {(index, step) for step in range(len(conversation.interactions) - 1)}
        labelled = [(votes.question_index, votes.interaction_step) for votes in tracking.relevancy_votes]
        assert sorted(labelled) == sorted(clarifications), f"{path}: the labels do not match the clarifications."
        graded = {i for i, c in enumerate(conversations)
                  if not c.question.category.is_solvable() and c.predicted_feedback is not None}
        assert sorted(votes.question_index for votes in tracking.feedback_votes) == sorted(graded), \
            f"{path}: the feedback grades do not match the graded conversations."
        runs.append(BenchmarkRun(path, results, tracking))
    return runs


# ---------------------------------------------------------------------------
# Logs of a real run
# ---------------------------------------------------------------------------

def _read_json_lines(path: str | None) -> list[dict]:
    if not path or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _trace_ids(value: Any) -> set[str]:
    """Every trace id in a JSON value, at any depth."""
    if isinstance(value, dict):
        found = {value["trace_id"]} if isinstance(value.get("trace_id"), str) else set()
        return found.union(*(_trace_ids(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_trace_ids(v) for v in value))
    return set()


def check_trace_ids(record_paths: list[str], trace_log: str) -> None:
    """Every trace id in the record files names a line of the trace log."""
    logged = {line["trace_id"] for line in _read_json_lines(trace_log)}
    for path in record_paths:
        with open(path, encoding="utf-8") as f:
            missing = _trace_ids(json.load(f)) - logged
        assert not missing, f"{path}: {len(missing)} trace ids are not in the trace log, for example {sorted(missing)[:3]}."
