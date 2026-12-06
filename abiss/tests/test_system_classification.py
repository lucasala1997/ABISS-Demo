"""Tests for the tested systems' category classification.

The copy of a classification can only give one of the taxonomy's labels, each label maps to
exactly one category, and an answer without a valid label stops the run instead of falling
back to a default category. A refused answer is the system declining the question: it counts as
a wrong classification, and only the question's Predicted-mode conversation ends at once as failed.
A system that does not classify takes part only in the Taxonomy-Only and Taxonomy-Free modes.
"""
import pytest

from agents.prompts.system_category_prompt import category_label, get_category_classification_response_model
from agents.system_llm import SystemLLM
from analysis.results.metrics import mode_metrics
from benchmarks.benchmark import Benchmark
from categories import (AnswerableWithEvidenceCategory, ImproperQuestionCategory, LexicalVaguenessCategory,
                        get_all_categories)
from dataset_dataclasses.benchmark import CategoryUse, SystemResponse
from evaluators.classification import Classification
from evaluators.feedback import Feedback
from evaluators.recognition import Recognition
from models.model import ConstrainedAnswer, TokenCounts
from tests.helpers.models import FakeModel
from tests.helpers.benchmark import (AnsweringUser, DummyDBDataset, FakeGrader, ScriptedSystem, make_question,
                                     make_unanswerable)
from tests.helpers.prompts import STUB_DB


_TOKENS = TokenCounts(free_input_tokens=10, free_cached_input_tokens=0, free_output_tokens=5,
                      copy_input_tokens=16, copy_cached_input_tokens=15, copy_output_tokens=3)


# A scripted label that stands for a provider's refusal, as the API backends report it
REFUSED = "<refused>"


class _ScriptedModel(FakeModel):
    """A fake adapter that answers each call with the next scripted list of labels; None is a failed copy, and
    REFUSED a refusal.

    Answer i of a call points to the trace line "trace-i".
    """

    def __init__(self, scripted_labels: list[list[str | None]]):
        super().__init__("fake-system")
        self.scripted_labels = scripted_labels

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        labels = self.scripted_labels.pop(0)
        assert len(labels) == len(prompts)
        return [ConstrainedAnswer(response=None, status="copy_failed", free_answer="Hard to say.", forced_closure=False,
                                  trace_id=f"trace-{i}")
                if label is None else
                ConstrainedAnswer(response=None, status="copy_failed", free_answer="refusal (bio)", forced_closure=False,
                                  trace_id=f"trace-{i}", finish_reason="refusal")
                if label == REFUSED else
                ConstrainedAnswer(response=constraint(category=label), status="copied",
                                  free_answer=f"This is **{label}**.", forced_closure=False, tokens=_TOKENS,
                                  trace_id=f"trace-{i}")
                for i, (label, constraint) in enumerate(zip(labels, constraints))]


def test_schema_allows_exactly_the_unique_category_labels():
    categories = get_all_categories()
    labels = [category_label(category) for category in categories]
    assert len(set(labels)) == len(categories)
    response_model = get_category_classification_response_model(categories)
    # The copy into the format is decoded with this schema, so it can only give one of these labels
    assert response_model.model_json_schema()["properties"]["category"]["enum"] == labels
    # A taxonomy in which two categories share a label could not map an answer to one category
    with pytest.raises(ValueError, match="unique"):
        get_category_classification_response_model([LexicalVaguenessCategory(), LexicalVaguenessCategory()])


def test_record_keeps_the_free_answer_and_the_token_counts():
    # The record shows what the model said in its own words, its token counts and the id of its
    # line in the trace log; the copied label is the predicted category, which the record does not repeat
    model = _ScriptedModel([["Lexical Vagueness", "Answerable (With Evidence)"]])
    system = SystemLLM("sys", model, DummyDBDataset(), get_all_categories(), max_steps=3)  # type: ignore[arg-type]

    categories = system.get_category([make_question("q1"), make_question("q2")])

    assert categories == [LexicalVaguenessCategory(), AnswerableWithEvidenceCategory()]
    assert system.last_classification_records[0] == {
        "status": "copied", "forced_closure": False, "free_answer": "This is **Lexical Vagueness**.",
        "tokens": {"free_input_tokens": 10, "free_cached_input_tokens": 0, "free_output_tokens": 5,
                   "copy_input_tokens": 16, "copy_cached_input_tokens": 15, "copy_output_tokens": 3},
        "trace_id": "trace-0", "finish_reason": None,
    }


def test_unusable_answer_stops_the_run_without_a_default():
    model = _ScriptedModel([["Lexical Vagueness", None]])
    system = SystemLLM("sys", model, DummyDBDataset(), get_all_categories(), max_steps=3)  # type: ignore[arg-type]

    # No checkpoint holds the failed answer yet, so the error names it
    with pytest.raises(ValueError, match="no category for 1 of 2") as error:
        system.get_category([make_question("q1"), make_question("q2")])

    assert "Hard to say." in str(error.value) and "trace-1" in str(error.value)
    assert system.last_classification_records[1] == {"status": "copy_failed", "forced_closure": False,
                                                      "free_answer": "Hard to say.", "tokens": None,
                                                      "trace_id": "trace-1", "finish_reason": None}


def test_a_refused_classification_gives_no_category_and_keeps_its_record():
    # A refusal is the system declining the question, so the run goes on, and the record shows the refusal
    model = _ScriptedModel([["Lexical Vagueness", REFUSED, "Answerable (With Evidence)"]])
    system = SystemLLM("sys", model, DummyDBDataset(), get_all_categories(), max_steps=3)  # type: ignore[arg-type]

    categories = system.get_category([make_question("q1"), make_question("q2"), make_question("q3")])

    assert categories == [LexicalVaguenessCategory(), None, AnswerableWithEvidenceCategory()]
    assert system.last_classification_records[1] == {"status": "copy_failed", "forced_closure": False,
                                                      "free_answer": "refusal (bio)", "tokens": None,
                                                      "trace_id": "trace-1", "finish_reason": "refusal"}


def test_a_refusal_next_to_another_failed_answer_still_stops_the_run():
    model = _ScriptedModel([[REFUSED, None]])
    system = SystemLLM("sys", model, DummyDBDataset(), get_all_categories(), max_steps=3)  # type: ignore[arg-type]

    # Only a refusal is declined; any other answer without a category is a broken setup, and the error names it alone
    with pytest.raises(ValueError, match="no category for 1 of 2") as error:
        system.get_category([make_question("q1"), make_question("q2")])

    assert "trace-1" in str(error.value) and "trace-0" not in str(error.value)


def test_a_declined_classification_ends_only_its_predicted_conversation(caplog):
    declined = make_unanswerable("q2", ImproperQuestionCategory(), "It asks for an opinion.")
    feedback = SystemResponse(system_feedback="The question asks for an opinion.")
    system = ScriptedSystem("sys", {0: feedback}, max_steps=0,
                            predict=lambda view: None if view.question == declined.question else AnswerableWithEvidenceCategory())
    benchmark = Benchmark(DummyDBDataset(), [system], AnsweringUser(), 0, list(CategoryUse))  # type: ignore[arg-type]
    # The three modes that run give one feedback on the declined question, which the graders judge once
    benchmark.evaluators = [Recognition(), Classification(), Feedback(STUB_DB, [FakeGrader("grader", [["Yes"]])])]  # type: ignore[arg-type]

    [(results, _)] = benchmark.run([make_question("q1"), declined])

    assert "declined to classify 1 of 2 questions" in caplog.text
    by_mode = {conversation.category_use: conversation for conversation in results.conversations
               if conversation.question.question == declined.question}
    refused = by_mode.pop(CategoryUse.PREDICTED)
    # The Predicted mode has no category to show, so its conversation ended with one failed turn, before any step
    assert refused.predicted_category is None and refused.is_finished()
    assert [turn.system_response.check_results["one_action"]["passed"] for turn in refused.interactions] == [False]
    assert (refused.predicted_sql, refused.predicted_feedback) == (None, None)
    asked = {(use, text) for _, call in system.calls for use, text, _ in call}
    assert {use for use, text in asked if text == declined.question} == set(by_mode)
    # The other three modes ran as usual, with no category and no Rec. or Cls.
    assert all(conversation.predicted_feedback == feedback.system_feedback and conversation.predicted_category is None
               and (conversation.recognition, conversation.classification) == (None, None)
               for conversation in by_mode.values())
    # The declined classification counts as wrong, and its conversation as a failure
    assert (refused.recognition, refused.classification, refused.explained) == (False, False, False)
    metrics = mode_metrics([conversation.to_dict() for conversation in results.conversations], "predicted")
    assert [metrics[key]["numerator"] for key in ("rec", "cls", "fb")] == [1, 1, 0]
    assert [metrics[key]["denominator"] for key in ("rec", "cls", "fb")] == [2, 2, 2]


def test_a_system_without_classification_runs_only_the_taxonomy_modes():
    def run(category_uses: list[CategoryUse]):
        system = ScriptedSystem("no-classifier", {0: SystemResponse(system_sql="SELECT 1")}, max_steps=0, predict=None)
        benchmark = Benchmark(DummyDBDataset(), [system], AnsweringUser(), 0, category_uses)  # type: ignore[arg-type]
        benchmark.evaluators = []
        [(results, _)] = benchmark.run([make_question("q1")])
        return results

    results = run(list(CategoryUse))
    assert [conversation.category_use for conversation in results.conversations] == [
        CategoryUse.NO_CATEGORY, CategoryUse.NO_TAXONOMY]
    assert all(conversation.predicted_category is None for conversation in results.conversations)
    # A run that asks such a system only for the Ground Truth and Predicted modes has nothing to run
    with pytest.raises(ValueError, match="does not support classification"):
        run([CategoryUse.GROUND_TRUTH, CategoryUse.PREDICTED])
