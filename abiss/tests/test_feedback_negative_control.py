"""Tests of the negative control of the feedback grading (analysis/feedback_negative_control.py).

The control grades each graded question with the feedback that the same system gave on another
question, with the benchmark's grading prompt and verdict, to bound how often the graders accept
a feedback that does not fit. It counts the grades as the benchmark run did, and it refuses
graders or settings other than the run's.
"""
import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from analysis.feedback_negative_control import (
    GENERIC_FEEDBACK,
    check_graders_match_runs,
    check_system_models_recorded,
    check_output_path,
    control_conversation,
    pair_feedbacks,
    run_generic_control,
    run_negative_control,
    summarize,
)
from categories import ImproperQuestionCategory, MissingExternalKnowledgeCategory, MissingSchemaEntitiesCategory
from dataset_dataclasses.benchmark import CategoryUse, Conversation
from evaluators.prompts.feedback_evaluation_prompt import get_feedback_evaluation_prompt
from tests.helpers.benchmark import FakeGrader, graded_conversation, make_results
from tests.helpers.prompts import STUB_DB
from tests.helpers.users import answerable_user_turn, user_turn
from benchmarks.benchmark import RECUSAL_RULE


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------

def _mixed_conversations() -> list[Conversation]:
    """Three graded conversations in each of two modes, and three that FB does not grade."""
    conversations = [graded_conversation(f"q{i}", CategoryUse.GROUND_TRUTH) for i in range(3)]
    conversations += [graded_conversation(f"q{i}", CategoryUse.NO_TAXONOMY) for i in range(3)]
    conversations.append(replace(answerable_user_turn("Which order?"), predicted_feedback="I cannot answer this."))
    conversations.append(replace(user_turn("Which period?"), predicted_feedback="The question is ambiguous."))
    conversations.append(replace(graded_conversation("q9"), predicted_feedback=None))
    return conversations


def test_each_graded_feedback_is_paired_with_another_questions_feedback():
    conversations = _mixed_conversations()
    pairs, skipped = pair_feedbacks(conversations)

    assert skipped == []
    assert [pair.recipient_index for pair in pairs] == [0, 1, 2, 3, 4, 5]
    for pair in pairs:
        recipient, donor = conversations[pair.recipient_index], conversations[pair.donor_index]
        assert donor.category_use == recipient.category_use
        assert donor.question.question_id != recipient.question.question_id
        assert donor.question.hidden_knowledge != recipient.question.hidden_knowledge
        assert donor.predicted_feedback != recipient.predicted_feedback
        assert pair.donor_index < 6


def test_pairing_is_reproducible():
    conversations = [graded_conversation(f"q{i}") for i in range(12)]

    def donors_by_question(conversation_list: list[Conversation]) -> dict[str, str]:
        pairs, _ = pair_feedbacks(conversation_list)
        return {conversation_list[pair.recipient_index].question.question_id:
                conversation_list[pair.donor_index].question.question_id for pair in pairs}

    random.seed(1)
    state = random.getstate()
    first = donors_by_question(conversations)
    assert random.getstate() == state
    random.seed(2)
    assert donors_by_question(list(reversed(conversations))) == first
    # The draw is not a fixed rule such as "the next question"
    assert len(set(first.values())) > 1


def test_match_on_category_keeps_donors_in_the_recipients_category():
    conversations = [graded_conversation(f"e{i}", category=MissingExternalKnowledgeCategory()) for i in range(3)]
    conversations += [graded_conversation(f"m{i}", category=MissingSchemaEntitiesCategory()) for i in range(2)]
    conversations.append(graded_conversation("lone", category=ImproperQuestionCategory()))

    pairs, skipped = pair_feedbacks(conversations, match_on=("category",))

    for pair in pairs:
        assert conversations[pair.donor_index].question.category == conversations[pair.recipient_index].question.category
    assert len(pairs) == 5
    assert [entry.recipient_index for entry in skipped] == [5]
    assert "category" in skipped[0].reason
    # Without the match field, the lone question gets a donor of another category
    pairs_any, skipped_any = pair_feedbacks(conversations)
    assert skipped_any == [] and len(pairs_any) == 6
    with pytest.raises(ValueError, match="style"):
        pair_feedbacks(conversations, match_on=("style",))


def test_donor_with_the_same_hidden_knowledge_or_feedback_is_not_used():
    recipient = graded_conversation("r", hidden_knowledge="The rate is missing.", feedback="No exchange rate is stored.")
    same_knowledge = graded_conversation("a", hidden_knowledge="the rate  is MISSING.")
    same_feedback = graded_conversation("b", feedback="No exchange rate is stored. ")
    same_question = graded_conversation("r", hidden_knowledge="Another fact.", feedback="Another reason.")
    conversations = [recipient, same_knowledge, same_feedback, same_question]

    pairs, skipped = pair_feedbacks(conversations)

    assert 0 in [entry.recipient_index for entry in skipped]
    assert all(pair.recipient_index != 0 for pair in pairs)
    # With a valid candidate added, the recipient gets that one
    conversations.append(graded_conversation("c"))
    pairs, _ = pair_feedbacks(conversations)
    assert [pair.donor_index for pair in pairs if pair.recipient_index == 0] == [4]


# ---------------------------------------------------------------------------
# Grading and records
# ---------------------------------------------------------------------------

def test_control_grades_with_the_benchmark_prompt_and_records_every_vote():
    conversations = [graded_conversation("q0", explained=True), graded_conversation("q1", explained=False),
                     graded_conversation("q2", category=ImproperQuestionCategory(), explained=True)]
    results = make_results(conversations)
    before = [json.dumps(conversation.to_dict(), sort_keys=True) for conversation in conversations]
    pairs, _ = pair_feedbacks(conversations)
    expected_prompts = [
        get_feedback_evaluation_prompt(STUB_DB, control_conversation(conversations[pair.recipient_index],
                                                                     conversations[pair.donor_index]))
        for pair in pairs
    ]
    # Grader a: a failed copy on the second pair, then Yes on its retry. Grader b: Yes, No, Yes.
    first = FakeGrader("a", [["No", None, "Yes"], ["Yes"]])
    second = FakeGrader("b", [["Yes", "No", "Yes"]])

    output = run_negative_control({"run.json": results}, [first, second], STUB_DB)

    assert first.calls[0] == expected_prompts and second.calls == [expected_prompts]
    assert first.calls[1] == [expected_prompts[1]]
    # Each prompt shows the recipient's question with the donor's feedback
    for prompt, pair in zip(expected_prompts, pairs):
        assert conversations[pair.recipient_index].question.question in prompt
        assert conversations[pair.donor_index].predicted_feedback in prompt
        assert conversations[pair.recipient_index].predicted_feedback not in prompt
    records = output["runs"][0]["pairs"]
    assert [record["recipient_question_id"] for record in records] == ["q0", "q1", "q2"]
    assert [record["donor_question_id"] for record in records] == [
        conversations[pair.donor_index].question.question_id for pair in pairs]
    assert [[vote["vote"] for vote in record["votes"]] for record in records] == [
        [False, True], [True, False], [True, True]]
    # The benchmark's majority rule: Yes must outnumber No, so a tie rejects
    assert [record["accepted"] for record in records] == [False, False, True]
    assert [len(vote["tries"]) for vote in records[1]["votes"]] == [2, 1]
    assert records[2]["recipient_category"] == {"name": ImproperQuestionCategory().get_name(), "subname": None}
    # q0 and q1 share their category, q2 has another one, so q2's pair and the pair of
    # whichever question q2 donates to are the only cross-category pairs
    assert [record["same_category"] for record in records] == [
        conversations[pair.donor_index].question.category == conversations[pair.recipient_index].question.category
        for pair in pairs]
    assert records[2]["same_category"] is False
    assert [record["recipient_explained"] for record in records] == [True, False, True]
    assert records[0]["donor_feedback"] == conversations[pairs[0].donor_index].predicted_feedback
    assert records[0]["donor_explained"] == conversations[pairs[0].donor_index].explained
    # The input conversations are unchanged, and the output is valid JSON
    assert [json.dumps(conversation.to_dict(), sort_keys=True) for conversation in conversations] == before
    json.dumps(output, allow_nan=False)
    assert (output["summary"]["pairs"], output["summary"]["accepted"]) == (3, 1)
    assert output["runs"][0]["agent_name"] == "sys"


# The tested system as the benchmark names it, and the graders by their paths
SYSTEM: str = "Qwen3.5"
GRADERS: list[str] = ["/models/gpt-oss-120b", "/models/Qwen3.5", "/models/Nemotron"]


@pytest.mark.parametrize("agent", [SYSTEM, "my-agent"], ids=["named-by-model", "named-by-system-names"])
def test_the_control_counts_the_grades_as_the_run_did(agent):
    """As in FB, the system's own grader is flagged and its grade counts like the others.

    The flag follows the system's recorded model, also when --system_names gave the system
    another name.
    """
    # GPT-OSS and the system's own model accept, Nemotron rejects: two to one
    graders = [FakeGrader(GRADERS[0], [["Yes", "Yes"]]), FakeGrader(GRADERS[1], [["Yes", "Yes"]]),
               FakeGrader(GRADERS[2], [["No", "No"]])]
    results = make_results([graded_conversation("q0"), graded_conversation("q1")], agent=agent,
                       run_metadata={"recusal": RECUSAL_RULE, "system_models": ["/other/models/Nemotron",
                                                                                f"/models/{SYSTEM}"],
                                     "system_index": 1})
    output = run_negative_control({"run.json": results}, graders, STUB_DB)

    records = output["runs"][0]["pairs"]
    assert len(records) == 2
    for record in records:
        assert record["accepted"] is True
        assert record["own_model_graders"] == [GRADERS[1]]
        assert [vote["is_tested_system"] for vote in record["votes"]] == [False, True, False]
    # The graders' Yes rates stay over every grade, for the self-preference numbers
    assert output["summary"]["grader_yes_rate"][GRADERS[1]] == 1.0


def test_control_without_a_grader_is_refused():
    # With no grader every pair would be rejected, and the control would report a false 0% acceptance
    with pytest.raises(ValueError, match="grader"):
        run_negative_control({"run.json": make_results([graded_conversation("q0"), graded_conversation("q1")])}, [], STUB_DB)


def _record(use: str, category: str, accepted: bool, recipient_explained: bool | None,
            donor_explained: bool | None, votes: list[tuple[str, bool]], same_category: bool = False) -> dict:
    return {"category_use": use, "recipient_category": {"name": category, "subname": None},
            "accepted": accepted, "recipient_explained": recipient_explained, "donor_explained": donor_explained,
            "same_category": same_category, "votes": [{"model_name": name, "vote": vote} for name, vote in votes]}


def test_summary_counts_and_rates():
    records = [
        _record("ground_truth", "Improper Question", True, True, True, [("a", True), ("b", True)],
                same_category=True),
        _record("ground_truth", "Missing External Knowledge", False, True, False, [("a", False), ("b", True)]),
        _record("predicted", "Improper Question", False, False, True, [("a", False), ("b", False)]),
        _record("predicted", "Improper Question", False, True, None, [("a", False), ("b", False)]),
    ]
    summary = summarize(records, skipped=2)

    assert (summary["pairs"], summary["accepted"], summary["acceptance_rate"]) == (4, 1, 0.25)
    assert summary["skipped_recipients"] == 2
    assert summary["fb_acceptance_rate_same_recipients"] == 0.75
    assert summary["donor_accepted_by_fb"] == {"pairs": 2, "accepted": 1, "acceptance_rate": 0.5}
    assert summary["by_category_use"]["predicted"] == {"pairs": 2, "accepted": 0, "acceptance_rate": 0.0}
    assert summary["by_recipient_category"]["Improper Question"]["pairs"] == 3
    assert summary["grader_yes_rate"] == {"a": 0.25, "b": 0.5}
    assert summary["by_same_category"] == {"same": {"pairs": 1, "accepted": 1, "acceptance_rate": 1.0},
                                           "different": {"pairs": 3, "accepted": 0, "acceptance_rate": 0.0}}
    empty = summarize([], skipped=0)
    assert empty["acceptance_rate"] is None and empty["fb_acceptance_rate_same_recipients"] is None


# ---------------------------------------------------------------------------
# Checks that need no model
# ---------------------------------------------------------------------------

def test_graders_must_be_the_runs_graders():
    metadata = {"feedback_models": ["/models/gpt-oss-120b", "/models/Qwen3.5-122B-A10B-FP8"]}
    # The same models under another mount point are fine
    graders = ["/mnt/other/Qwen3.5-122B-A10B-FP8", "/mnt/other/gpt-oss-120b"]
    results = {"run.json": make_results([], run_metadata=metadata)}
    check_graders_match_runs(results, graders)
    with pytest.raises(ValueError, match="not by this control's graders"):
        check_graders_match_runs(results, graders[:1])


def test_output_path_checks(tmp_path: Path):
    existing = tmp_path / "control.json"
    existing.write_text("{}")
    with pytest.raises(ValueError, match="already exists"):
        check_output_path(str(existing), [], overwrite=False)
    check_output_path(str(existing), [], overwrite=True)
    with pytest.raises(ValueError, match="input file"):
        check_output_path(str(existing), [str(existing)], overwrite=True)
    check_output_path(str(tmp_path / "new.json"), [str(existing)], overwrite=False)


def test_generic_control_grades_one_fixed_feedback_once_per_unanswerable_question():
    # Two systems' files share q0; each file has one more question. The grading prompt does not
    # depend on the system, so each question is graded once, with the generic feedback.
    first = make_results([graded_conversation("q0", explained=True), graded_conversation("q1", explained=False)], agent="a")
    second = make_results([graded_conversation("q0", explained=True), graded_conversation("q2", category=ImproperQuestionCategory(),
                                                                explained=True)], agent="b")
    grader = FakeGrader("g", [["Yes", "No", "Yes"]])
    output = run_generic_control({"a.json": first, "b.json": second}, [grader], STUB_DB)
    [prompts] = grader.calls
    assert len(prompts) == 3 and all(GENERIC_FEEDBACK in prompt for prompt in prompts)
    assert all("The database has no table for fact" not in prompt for prompt in prompts)
    records = output["questions"]
    assert [record["question_id"] for record in records] == ["q0", "q1", "q2"]
    assert [record["accepted"] for record in records] == [True, False, True]
    summary = output["summary"]
    assert (summary["questions"], summary["accepted"]) == (3, 2)
    # FB's rate of the systems' own feedback on the same questions: three of four accepted
    assert summary["fb_acceptance_rate_systems_same_questions"] == 0.75
    json.dumps(output, allow_nan=False)


def test_the_generic_control_builds_the_grading_prompt_with_the_schema():
    """The generic control builds its prompts with the benchmark's grading prompt, which shows the run's
    database schema, as the donor control does (test_control_grades_with_the_benchmark_prompt_and_records_every_vote)."""
    generic = FakeGrader("a", [["Yes", "No"]])
    run_generic_control({"run.json": make_results([graded_conversation("q0"), graded_conversation("q1")])}, [generic], STUB_DB)
    for prompt in generic.calls[0]:
        assert "## Database Schema\n" + STUB_DB.get_schema_prompt("db", rows=5) + "\n\n## Context\n" in prompt


def test_the_donor_control_needs_each_files_system_model_before_any_model_loads():
    """The donor control flags the grades of a system's own model after the GPU work; a file that does not record
    that model must stop the control before the GPU work, not lose the grades after it."""
    recorded = {"system_models": ["/models/sys"], "system_index": 0}
    check_system_models_recorded({"run.json": make_results([], run_metadata=recorded)})
    with pytest.raises(ValueError, match="does not record its system's model"):
        check_system_models_recorded({"run.json": make_results([], run_metadata={})})
