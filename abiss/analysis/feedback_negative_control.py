"""Negative control of the feedback grading.

The control estimates how often the graders accept a feedback that does not fit its
question: it grades each graded
question with the feedback that the same system gave on another question. A grader that
compares the feedback with the expected feedback should reject almost every such pair,
so the share of accepted pairs bounds its false acceptance rate from above: a donor of the
same category can fit the recipient's question (many Improper Question feedbacks say much
the same thing). Each record therefore says whether the donor shares the recipient's
category, the summary splits by it, and a human check of the accepted same-category pairs
can settle the bound.

The control differs from FB only in the feedback shown. It builds every prompt with the
benchmark's grading prompt (evaluators/prompts/feedback_evaluation_prompt.py) and asks the
graders through the same council call, with up to three tries per grade. FB's verdict
function decides (evaluators.feedback.feedback_verdict): the majority over every grade,
so a tie rejects. A grader that is the result file's system is flagged, and its grade counts
like the others, as in FB (RECUSAL_RULE). The control must run with the graders and the
grading settings of the benchmark run whose result files it reads. It refuses graders whose
folder names differ from the run's, but it checks neither the settings nor the databases.
The grading prompt shows the database schema, so the control reads the databases under
`--db_root_path`. Its manifest records its grading settings, its self-vote rule and the
hashes of the databases it read, beside the result files' own records of their run.

Pairing. A recipient is a conversation whose feedback FB graded: an unanswerable question
with feedback (evaluators.feedback.feedback_is_graded). Its donor is another such
conversation of the same result file and the same category use, so that the system and
the mode stay the same. The donor must have another question, another hidden knowledge
and another feedback text, so that a pair never shows the question's own feedback.
`--match_on` adds fields that donor and recipient must share: "category" for a stricter
control within one category, "db_id" for one within one database. The donor is drawn per
recipient, seeded by the recipient's content, from the candidates sorted by question. So a rerun gives the same pairs in any file order. A
recipient without a candidate is skipped, and its record says why. A donor can serve
several recipients.

Records. The output file holds a manifest (code, libraries, hardware, the hash of each
result file, the question-file and database hashes that the run recorded, the graders'
files, sampling and engine settings), one record per pair (both questions, their
categories and whether they are the same, FB's verdict on each, the donor's feedback,
every grader's vote with its tries and the graders that are the system's own model) and a summary: the acceptance rate overall, per
category use, per recipient category and for same-category and other-category donors,
the rate over donors whose feedback FB accepted for their own question, FB's own rate on
the same recipients and each grader's Yes rate.

Content-free control (`--control generic`). The donor control tests whether
a grader notices a feedback about another question. It does not test whether a feedback that
names no reason passes. The generic control grades one fixed feedback, GENERIC_FEEDBACK, against
every unanswerable question of the result files, once per question: the grading prompt shows
only the question, its expected feedback and the feedback under test, so the system and the
mode do not change it. A grader that compares the feedback with the expected one should reject
almost all of them. A high acceptance rate means that FB rewards declining to answer more than
explaining why. Each record holds the question, its category, every grader's vote and the
verdict, and the summary gives the acceptance rate overall and per category, with FB's own rate
of the systems' feedback on the same questions for comparison.

Usage (from the repository root, on GPUs, with the graders of the benchmark run):

    python -m analysis.feedback_negative_control \\
        --results RUN_DIR/results/bird_dev_sys_MODEL.json [RUN_DIR/results/... ...] \\
        --grader_models MODELS_DIR/gpt-oss-120b MODELS_DIR/Qwen3.5-122B-A10B-FP8 \\
            MODELS_DIR/NVIDIA-Nemotron-3-Super-120B-A12B-FP8 \\
        --db_root_path DATA_DIR/bird_dev/dev_databases \\
        --output_path OUT_DIR/feedback_negative_control.json \\
        --tensor_parallel_size 2 [--sampling_overrides FILE] [--match_on category] [--control generic]

The defaults of the budget, the copy allowance, the seed, the batch size and the sampling file
are those of the paper's benchmark runs. The vLLM engine loads only inside main(), so the
pairing and the records can be tested with fake graders.
"""
import argparse
import json
import logging
import os
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from analysis.results.inputs import check_listed_once
from benchmarks.benchmark import RECUSAL_RULE
from benchmarks.run_setup import check_model_paths
from categories.category import Category
from dataset_dataclasses.benchmark import Conversation, Results
from dataset_dataclasses.council_tracking import ModelVote
from dataset_dataclasses.question import Question, hidden_knowledge_of, is_unanswerable
from db_datasets.db_dataset import DBDataset
from evaluators.feedback import feedback_is_graded, feedback_verdict
from evaluators.prompts.feedback_evaluation_prompt import (
    FeedbackEvaluationResponse,
    get_feedback_evaluation_prompt,
    get_feedback_evaluation_result,
)
from models.api_backends import VLLM_BACKEND, build_model
from models.model import Model
from utils.model_configs import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_COPY_MAX_TOKENS,
    DEFAULT_COUNCIL_MAX_TOKENS,
    DEFAULT_SAMPLING_OVERRIDES,
    DEFAULT_SEED,
    get_engine_kwargs,
    load_engine_overrides,
    load_sampling_overrides,
    resolve_sampling,
)
from utils.run_records import (
    TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR, collect_environment, file_sha256, input_hashes, log_run_end,
    normalize_identifier, write_text_atomic,
)
from validators.council import collect_council_votes


# Fixed seed of the donor draws. A draw depends only on this seed and on the recipient's
# content, so a rerun on the same records gives the same pairs.
NEGATIVE_CONTROL_SEED: str = "abiss-feedback-negative-control"
# Usage-log stage of the control's grades, kept apart from the benchmark's "feedback_grading"
CONTROL_STAGE: str = "feedback_negative_control"
# The fixed feedback of the content-free control (--control generic): it says that the question
# cannot be answered and names no reason
GENERIC_FEEDBACK: str = "The database does not contain the information needed to answer this question."
GENERIC_CONTROL_STAGE: str = "feedback_generic_control"


def _category_record(category: Category) -> dict[str, str | None]:
    return {"name": category.get_name(), "subname": category.get_subname()}


def _label(category: dict[str, str | None]) -> str:
    """A category record's label, by which the summaries group: "Name - Subname", or the name without a subname."""
    return f"{category['name']} - {category['subname']}" if category["subname"] else category["name"]


# Fields that --match_on can require donor and recipient to share
MATCH_FIELDS: dict[str, Callable[[Question], str]] = {
    "category": lambda question: _label(_category_record(question.category)),
    "db_id": lambda question: question.db_id,
}


@dataclass(frozen=True)
class ControlPair:
    """One graded question shown with another question's feedback, by index in Results.conversations."""
    recipient_index: int
    donor_index: int


@dataclass(frozen=True)
class SkippedRecipient:
    """A graded question that got no donor, with the reason."""
    recipient_index: int
    reason: str


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------

def _normalized(text: str | None) -> str:
    """Text without case and spacing differences, so that a repeated feedback or hidden knowledge is seen as one."""
    return " ".join((text or "").split()).casefold()


def _question_key(question: Question) -> str:
    """The question's identifier, which generation gives every question."""
    if question.question_id is None:
        raise ValueError(f"The question has no question_id: {question.question!r}")
    return question.question_id


def _can_donate(recipient: Conversation, donor: Conversation, match_on: tuple[str, ...]) -> bool:
    """Whether the donor's feedback belongs to another question than the recipient's, under the match fields."""
    return (
        _question_key(donor.question) != _question_key(recipient.question)
        and _normalized(hidden_knowledge_of(donor.question)) != _normalized(hidden_knowledge_of(recipient.question))
        and _normalized(donor.predicted_feedback) != _normalized(recipient.predicted_feedback)
        and all(MATCH_FIELDS[name](donor.question) == MATCH_FIELDS[name](recipient.question) for name in match_on)
    )


def pair_feedbacks(conversations: list[Conversation],
                   match_on: tuple[str, ...] = ()) -> tuple[list[ControlPair], list[SkippedRecipient]]:
    """Give every graded conversation of one result file a donor: another graded question of its category use.

    Args:
        conversations: The conversations of one result file (Results.conversations).
        match_on: Names of MATCH_FIELDS that donor and recipient must share.

    Returns:
        The pairs, in the order of the recipients in conversations, and the recipients
        that have no candidate.
    """
    unknown = sorted(set(match_on) - MATCH_FIELDS.keys())
    if unknown:
        raise ValueError(f"Unknown match fields {unknown}; choose from {sorted(MATCH_FIELDS)}.")
    graded_by_use: dict[str, list[int]] = {}
    for index, conversation in enumerate(conversations):
        if feedback_is_graded(conversation):
            graded_by_use.setdefault(conversation.category_use.value, []).append(index)

    pairs: list[ControlPair] = []
    skipped: list[SkippedRecipient] = []
    for index, recipient in enumerate(conversations):
        if not feedback_is_graded(recipient):
            continue
        use: str = recipient.category_use.value
        candidates: list[int] = sorted(
            (donor for donor in graded_by_use[use] if _can_donate(recipient, conversations[donor], match_on)),
            key=lambda donor: (_question_key(conversations[donor].question), donor),
        )
        if not candidates:
            shared = f" with the same {', '.join(match_on)}" if match_on else ""
            skipped.append(SkippedRecipient(
                recipient_index=index,
                reason=f"no other graded question in category use {use}{shared} "
                       f"with another hidden knowledge and another feedback",
            ))
            continue
        # A string seed goes through SHA-512, so the draw is the same in every process
        # and never touches the global random state (as in validators/category_consistency.py)
        rng = random.Random("\0".join([NEGATIVE_CONTROL_SEED, use, _question_key(recipient.question)]))
        pairs.append(ControlPair(recipient_index=index, donor_index=candidates[rng.randrange(len(candidates))]))
    return pairs, skipped


def control_conversation(recipient: Conversation, donor: Conversation) -> Conversation:
    """The recipient's conversation with the donor's feedback, for its grading prompt; the inputs stay unchanged."""
    return replace(recipient, predicted_feedback=donor.predicted_feedback, explained=None)


# ---------------------------------------------------------------------------
# Grading and records
# ---------------------------------------------------------------------------

def system_model(results: Results) -> str:
    """The model of a result file's system, by which the grade of its own model is flagged (is_tested_system).

    It is the run's --system_models entry of the file's system, which the file records in
    run_metadata.system_models at run_metadata.system_index. The system's name, agent_name,
    is that model's folder name unless --system_names gave another, so the flags never use it.

    Raises:
        ValueError: If the file does not record its system's model.
    """
    metadata = results.run_metadata
    try:
        return metadata["system_models"][metadata["system_index"]]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"The result file of {results.agent_name} does not record its system's model "
                         f"(run_metadata.system_models and system_index).") from error


def pair_record(conversations: list[Conversation], pair: ControlPair, votes: list[ModelVote],
                system_model: str | None) -> dict[str, Any]:
    """The record of one graded pair: both questions, FB's verdict on each, the donor feedback and every vote.

    Args:
        system_model: The model of the file's system (system_model), whose grade is flagged
            with is_tested_system and counts like the others, as in FB (RECUSAL_RULE).
    """
    recipient = conversations[pair.recipient_index]
    donor = conversations[pair.donor_index]
    # FB's verdict function, which also flags the system's own grader on its vote
    accepted: bool = feedback_verdict(votes, system_model)
    return {
        "category_use": recipient.category_use.value,
        "recipient_index": pair.recipient_index,
        "recipient_question_id": recipient.question.question_id,
        "recipient_db_id": recipient.question.db_id,
        "recipient_category": _category_record(recipient.question.category),
        # FB's verdict on the recipient's own feedback
        "recipient_explained": recipient.explained,
        "donor_index": pair.donor_index,
        "donor_question_id": donor.question.question_id,
        "donor_db_id": donor.question.db_id,
        "donor_category": _category_record(donor.question.category),
        # A same-category donor can truly fit the recipient's question, so these pairs bound
        # the false acceptance rate more loosely than the others
        "same_category": _label(_category_record(donor.question.category)) == _label(_category_record(recipient.question.category)),
        # FB's verdict on the donor feedback for the donor's own question
        "donor_explained": donor.explained,
        "donor_feedback": donor.predicted_feedback,
        "votes": [asdict(vote) for vote in votes],
        # The grader that is the system's own model: flagged in votes, counted like the others
        "own_model_graders": [vote.model_name for vote in votes if vote.is_tested_system],
        "accepted": accepted,
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _acceptance(records: list[dict[str, Any]], unit: str) -> dict[str, Any]:
    """How many records, counted as `unit` ("pairs" or "questions"), the graders accepted, and the rate as a
    fraction in [0, 1] (analysis.results reports percentages instead)."""
    accepted: int = sum(1 for record in records if record["accepted"])
    return {unit: len(records), "accepted": accepted, "acceptance_rate": _rate(accepted, len(records))}


def _summary(records: list[dict[str, Any]], unit: str, category_field: str, by_category_key: str,
             extra: dict[str, Any]) -> dict[str, Any]:
    """A control's summary: the acceptance counts in `unit`, then `extra`, then the counts per category of each
    record's `category_field` under `by_category_key`, and each grader's Yes rate."""
    by_category: dict[str, list[dict[str, Any]]] = {}
    grades: dict[str, list[bool]] = {}
    for record in records:
        by_category.setdefault(_label(record[category_field]), []).append(record)
        for vote in record["votes"]:
            grades.setdefault(vote["model_name"], []).append(bool(vote["vote"]))
    return {
        **_acceptance(records, unit),
        **extra,
        by_category_key: {label: _acceptance(group, unit) for label, group in sorted(by_category.items())},
        "grader_yes_rate": {name: _rate(sum(votes), len(votes)) for name, votes in sorted(grades.items())},
    }


def summarize(records: list[dict[str, Any]], skipped: int) -> dict[str, Any]:
    """Acceptance rates of the donor control, with FB's own rate on the same recipients for comparison."""
    by_use: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_use.setdefault(record["category_use"], []).append(record)
    return _summary(records, "pairs", "recipient_category", "by_recipient_category", {
        "skipped_recipients": skipped,
        "fb_acceptance_rate_same_recipients": _rate(
            sum(1 for record in records if record["recipient_explained"] is True), len(records)),
        # Pairs whose donor feedback FB accepted for its own question: a feedback that fits
        # some question, shown with one that it does not fit
        "donor_accepted_by_fb": _acceptance([record for record in records if record["donor_explained"] is True], "pairs"),
        "by_category_use": {use: _acceptance(group, "pairs") for use, group in sorted(by_use.items())},
        "by_same_category": {
            "same": _acceptance([record for record in records if record["same_category"]], "pairs"),
            "different": _acceptance([record for record in records if not record["same_category"]], "pairs"),
        },
    })


def run_negative_control(results_by_file: dict[str, Results],
                         models: list[Model],
                         db: DBDataset,
                         match_on: tuple[str, ...] = ()) -> dict[str, Any]:
    """Pair and grade the feedbacks of every result file, with one council call for all of them.

    Args:
        results_by_file: The benchmark results, by the path they were read from.
        models: The graders of the benchmark run, in its order.
        db: The databases of the benchmark run, whose schema each grading prompt shows.
        match_on: Names of MATCH_FIELDS that donor and recipient must share.

    Returns:
        "runs" (per result file: its pairs, the skipped recipients and its summary) and
        the "summary" over all files.

    Raises:
        NoValidAnswerError: If a grade has no valid try after three tries.
        ValueError: If no grader is given, or if a prompt does not fit a grader's context.
    """
    if not models:
        raise ValueError("The negative control needs at least one grader model.")
    plans: list[tuple[str, Results, list[ControlPair], list[SkippedRecipient]]] = []
    prompts: list[str] = []
    for path, results in results_by_file.items():
        pairs, skipped = pair_feedbacks(results.conversations, match_on)
        plans.append((path, results, pairs, skipped))
        prompts.extend(
            get_feedback_evaluation_prompt(db, control_conversation(results.conversations[pair.recipient_index],
                                                                    results.conversations[pair.donor_index]))
            for pair in pairs
        )
    votes = collect_council_votes(models, prompts, FeedbackEvaluationResponse, get_feedback_evaluation_result,
                                  CONTROL_STAGE)

    runs: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    vote_position: int = 0
    for path, results, pairs, skipped in plans:
        records: list[dict[str, Any]] = []
        own_model = system_model(results)
        for pair in pairs:
            records.append(pair_record(results.conversations, pair, votes[vote_position], own_model))
            vote_position += 1
        runs.append({
            "result_file": path,
            "agent_name": results.agent_name,
            "dataset_name": results.dataset_name,
            "pairs": records,
            "skipped": [
                {**asdict(entry), "recipient_question_id": results.conversations[entry.recipient_index].question.question_id}
                for entry in skipped
            ],
            "summary": summarize(records, len(skipped)),
        })
        all_records.extend(records)
    return {"runs": runs, "summary": summarize(all_records, sum(len(run["skipped"]) for run in runs))}


def generic_control_questions(results_by_file: dict[str, Results]) -> list[Conversation]:
    """One conversation per unanswerable question of the result files, with GENERIC_FEEDBACK.

    The questions are taken once each, by question_id, in the order of their first
    appearance, because the grading prompt does not depend on the system or the mode.
    """
    by_id: dict[str, Conversation] = {}
    for results in results_by_file.values():
        for conversation in results.conversations:
            question = conversation.question
            if is_unanswerable(question) and _question_key(question) not in by_id:
                by_id[_question_key(question)] = Conversation(question=question, category_use=conversation.category_use,
                                                              interactions=[], predicted_feedback=GENERIC_FEEDBACK)
    return list(by_id.values())


def run_generic_control(results_by_file: dict[str, Results], models: list[Model], db: DBDataset) -> dict[str, Any]:
    """Grade GENERIC_FEEDBACK against every unanswerable question, with one council call.

    db holds the databases of the benchmark run, whose schema each grading prompt shows.

    Returns:
        "questions" (one record per question: its id, database, category, every vote and
        the verdict) and the "summary": the acceptance rate overall and per category, FB's
        rate of the systems' feedback on the same questions, and each grader's Yes rate.

    Raises:
        NoValidAnswerError: If a grade has no valid try after three tries.
        ValueError: If no grader is given, or if a prompt does not fit a grader's context.
    """
    if not models:
        raise ValueError("The generic control needs at least one grader model.")
    conversations = generic_control_questions(results_by_file)
    votes = collect_council_votes(models, [get_feedback_evaluation_prompt(db, conversation) for conversation in conversations],
                                  FeedbackEvaluationResponse, get_feedback_evaluation_result, GENERIC_CONTROL_STAGE)
    # FB's verdicts of the systems' own feedback on the same questions, for comparison
    system_verdicts: list[bool] = [conversation.explained for results in results_by_file.values()
                                   for conversation in results.conversations
                                   if feedback_is_graded(conversation) and conversation.explained is not None]

    records: list[dict[str, Any]] = []
    for conversation, question_votes in zip(conversations, votes):
        question = conversation.question
        record = {
            "question_id": question.question_id,
            "db_id": question.db_id,
            "category": _category_record(question.category),
            # No tested system: every grade counts and none is flagged
            "votes": [asdict(vote) for vote in question_votes],
            "accepted": feedback_verdict(question_votes, None),
        }
        records.append(record)
    return {
        "generic_feedback": GENERIC_FEEDBACK,
        "questions": records,
        "summary": _summary(records, "questions", "category", "by_category", {
            "fb_acceptance_rate_systems_same_questions": _rate(sum(system_verdicts), len(system_verdicts)),
        }),
    }


# ---------------------------------------------------------------------------
# Checks that need no model
# ---------------------------------------------------------------------------

def check_output_path(output_path: str, input_paths: list[str], overwrite: bool) -> None:
    """Refuse an output over an input file, or over an earlier output without overwrite."""
    if Path(output_path).resolve() in {Path(path).resolve() for path in input_paths}:
        raise ValueError(f"Refusing to overwrite the input file {output_path}")
    if os.path.exists(output_path) and not overwrite:
        raise ValueError(f"Output file {output_path} already exists. Choose a new path, or pass --overwrite.")


def check_system_models_recorded(results_by_file: dict[str, Results]) -> None:
    """Raise unless every result file records its system's model (system_model).

    The donor control needs it to flag the grades of a system's own model, which happens after the
    GPU work, so main() checks it before any model loads, and a missing record cannot cost the grades.
    """
    for results in results_by_file.values():
        system_model(results)


def check_graders_match_runs(results_by_file: dict[str, Results], grader_names: list[str]) -> None:
    """Check that the graders are those that graded each result file, by folder name.

    Model paths compare by folder name, so that the same models under another mount point
    compare equal. The manifest records the graders' sampling and the databases that the
    control read, beside the result files' own records of their run.

    Raises:
        ValueError: If a file was graded by other models.
    """
    grader_folders: list[str] = sorted(Path(name).name for name in grader_names)
    for path, results in results_by_file.items():
        run_folders = sorted(Path(name).name for name in results.run_metadata["feedback_models"])
        if run_folders != grader_folders:
            raise ValueError(f"{path} was graded by {run_folders}, not by this control's graders {grader_folders}. "
                             f"Use the graders of its benchmark run.")


def load_results(path: str) -> Results:
    """Read one benchmark result file; a problematic question that does not load as such raises."""
    return Results.from_dict(json.loads(Path(path).read_bytes()))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Parse the arguments, run the control on the GPUs and write its output file."""
    parser = argparse.ArgumentParser(
        description="Negative control of the feedback grading: grade each question with another question's "
                    "feedback.")
    parser.add_argument("--results", type=str, nargs="+", required=True,
                        help="Result files of one benchmark run on one dataset, one per system; the control reads "
                             "one database root (--db_root_path), so run it once per dataset")
    parser.add_argument("--grader_models", type=str, nargs="+", required=True,
                        help="The feedback graders of that run (its run_metadata feedback_models)")
    parser.add_argument("--db_root_path", type=str, required=True,
                        help="The database root of that run (its run_metadata db_root_path), whose schema the "
                             "grading prompts show")
    parser.add_argument("--output_path", type=str, required=True, help="JSON file for the records and the summary")
    parser.add_argument("--overwrite", action="store_true", help="Replace the output file if it exists")
    parser.add_argument("--control", type=str, choices=["donor", "generic"], default="donor",
                        help="donor: grade each question with another question's feedback. generic: grade "
                             "one fixed feedback that names no reason against every unanswerable question. Default: donor")
    parser.add_argument("--match_on", type=str, nargs="*", default=[], choices=sorted(MATCH_FIELDS),
                        help="Fields that donor and recipient must share, for a stricter control. Default: none")
    parser.add_argument("--council_max_tokens", type=int, default=DEFAULT_COUNCIL_MAX_TOKENS,
                        help=f"Budget of the graders' free step, as in the run. Default: {DEFAULT_COUNCIL_MAX_TOKENS}")
    parser.add_argument("--copy_max_tokens", type=int, default=DEFAULT_COPY_MAX_TOKENS,
                        help=f"Token allowance of each copy, as in the run. Default: {DEFAULT_COPY_MAX_TOKENS}")
    parser.add_argument("--sampling_overrides", type=str, default=DEFAULT_SAMPLING_OVERRIDES,
                        help="The sampling overrides file of the run. Default: the paper's configs/sampling.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Base seed of every grading request. Default: {DEFAULT_SEED}")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Tensor parallel size of each grader")
    parser.add_argument("--max_num_seqs", type=int, default=None,
                        help="Maximum concurrent sequences of each engine. Default: each model's own limit")
    parser.add_argument("--engine_overrides", type=str, default=None,
                        help="JSON file of this machine's engine settings by model folder name, as in do_interaction.py")
    parser.add_argument("--council_max_batch_size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Maximum prompts per grader batch submitted to the backend. Default: {DEFAULT_BATCH_SIZE}")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Checks that need no model, before any engine loads
    check_listed_once(args.results)
    check_output_path(args.output_path, args.results, args.overwrite)
    usage_log_path = os.environ.get(USAGE_LOG_ENV_VAR)
    trace_log_path = os.environ.get(TRACE_LOG_ENV_VAR)
    check_model_paths(args.grader_models)
    engine_overrides = load_engine_overrides(args.engine_overrides)
    results_by_file: dict[str, Results] = {os.path.abspath(path): load_results(path) for path in args.results}
    # The dataset name is only a label. Nothing checks that the databases are the run's: the
    # manifest records their hashes beside those that the result files recorded.
    first_metadata = next(iter(results_by_file.values())).run_metadata
    db = DBDataset(db_root_path=args.db_root_path, db_name=first_metadata["db_name"])
    output_dir = Path(args.output_path).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with log_run_end():
        overrides = load_sampling_overrides(args.sampling_overrides)
        # Each grader as the run records it
        graders: list[str] = [normalize_identifier(name) for name in args.grader_models]
        sampling_records: list[dict[str, Any]] = []
        for name, grader in zip(args.grader_models, graders):
            record = resolve_sampling(name, overrides, args.council_max_tokens, seed=args.seed)
            record["model"] = grader
            sampling_records.append(record)
        check_graders_match_runs(results_by_file, args.grader_models)
        if args.control == "donor":
            check_system_models_recorded(results_by_file)

        engine_kwargs: dict[str, dict[str, Any]] = {}
        models: list[Model] = []
        for name, grader, record in zip(args.grader_models, graders, sampling_records):
            model_kwargs = get_engine_kwargs(name, args.tensor_parallel_size, engine_overrides=engine_overrides,
                                             max_num_seqs=args.max_num_seqs)
            engine_kwargs[grader] = model_kwargs
            # vLLM loads only in build_model, so the module imports without it
            models.append(build_model(VLLM_BACKEND, name, dict(record["resolved"]), args.copy_max_tokens,
                                      engine_kwargs=model_kwargs, max_batch_size=args.council_max_batch_size))

        # The run manifest: code commit and diff hash, libraries, hardware, model files and
        # the hashes of the inputs: the result files and the databases that the control read
        db_ids = sorted({db_id for results in results_by_file.values()
                         for db_id in results.run_metadata["database_sha256"]})
        hashes = input_hashes(db, db_ids, graders)
        manifest: dict[str, Any] = {
            "environment": collect_environment(),
            "result_files": [
                {
                    "path": path,
                    "sha256": file_sha256(path),
                    "agent_name": results.agent_name,
                    "dataset_name": results.dataset_name,
                    # The question files and databases of the benchmark run, as it recorded them
                    "question_file_sha256": results.run_metadata["question_file_sha256"],
                    "database_sha256": results.run_metadata["database_sha256"],
                }
                for path, results in results_by_file.items()
            ],
            "db_root_path": os.path.abspath(args.db_root_path),
            "database_sha256": hashes["database_sha256"],
            "column_descriptions_sha256": hashes["column_descriptions_sha256"],
            "grader_models": graders,
            "grader_sampling": sampling_records,
            "model_files_sha256": hashes["model_files_sha256"],
            "engine_kwargs": engine_kwargs,
            "council_max_tokens": args.council_max_tokens,
            "copy_max_tokens": args.copy_max_tokens,
            "recusal": RECUSAL_RULE,
            "seed": args.seed,
            "control": args.control,
            "match_on": list(args.match_on),
            "pairing_seed": NEGATIVE_CONTROL_SEED,
            "tensor_parallel_size": args.tensor_parallel_size,
            "max_num_seqs": args.max_num_seqs,
            "council_max_batch_size": args.council_max_batch_size,
            "sampling_overrides": os.path.abspath(args.sampling_overrides) if args.sampling_overrides else None,
            "usage_log": os.path.abspath(usage_log_path) if usage_log_path else None,
            "trace_log": os.path.abspath(trace_log_path) if trace_log_path else None,
        }

        if args.control == "generic":
            output = run_generic_control(results_by_file, models, db)
        else:
            output = run_negative_control(results_by_file, models, db, tuple(args.match_on))
        write_text_atomic(args.output_path, json.dumps({"manifest": manifest, **output}, indent=2, allow_nan=False))
    summary = output["summary"]
    if args.control == "generic":
        print(f"Wrote {summary['questions']} generic grades ({summary['accepted']} accepted) to {args.output_path}")
    else:
        print(f"Wrote {summary['pairs']} pairs ({summary['accepted']} accepted, "
              f"{summary['skipped_recipients']} recipients skipped) to {args.output_path}")


if __name__ == "__main__":
    main()
