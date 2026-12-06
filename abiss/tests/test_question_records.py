"""Tests for the question record that generation writes and the benchmark reads: each category loads as
its record class, its optional fields (the requested difficulty, the writer, the question id and the
ambiguity group) survive a round trip, and a record without them, or with fields that contradict its
category, is refused, also inside a checkpoint's conversation."""
import pytest

from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_external_knowledge import MissingExternalKnowledgeCategory
from dataset_dataclasses.question import (
    Question, QuestionUnanswerable, QuestionStyle, QuestionDifficulty, is_ambiguous, is_unanswerable, question_from_dict,
)
from dataset_dataclasses.benchmark import CategoryUse, Conversation
from tests.helpers.benchmark import AMBIGUOUS, ANSWERABLE, UNANSWERABLE, question_record


def ambiguous_question() -> QuestionUnanswerable:
    return QuestionUnanswerable(
        db_id="test_db", question="List recent courses", evidence=None,
        sql="SELECT name FROM courses WHERE year >= 2024", category=LexicalVaguenessCategory(),
        question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE,
        hidden_knowledge="Recent means from 2024 on.", is_solvable=True, ambiguity_group_id="group-1",
        requested_difficulty=QuestionDifficulty.MODERATE, generator_model="gpt-oss-120b",
        question_id="q_0123456789abcdef_1",
    )


def answerable_question() -> Question:
    return Question(
        db_id="test_db", question="List courses", evidence=None, sql="SELECT name FROM courses",
        category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
        question_difficulty=QuestionDifficulty.SIMPLE, requested_difficulty=QuestionDifficulty.SIMPLE,
        generator_model="qwen", question_id="q_fedcba9876543210_0",
    )


OPTIONAL_FIELDS: tuple[str, ...] = ("requested_difficulty", "generator_model", "question_id")


@pytest.mark.parametrize("question", [ambiguous_question(), answerable_question()], ids=["ambiguous", "answerable"])
def test_optional_fields_survive_a_round_trip(question):
    # Equality ignores the optional fields, so each is compared on its own
    restored = question_from_dict(question.to_dict())
    assert restored == question
    assert all(getattr(restored, name) == getattr(question, name) for name in OPTIONAL_FIELDS)
    assert getattr(restored, "ambiguity_group_id", None) == getattr(question, "ambiguity_group_id", None)


@pytest.mark.parametrize("key", [*OPTIONAL_FIELDS, "ambiguity_group_id"])
def test_record_without_its_metadata_fields_is_refused(key):
    # A question file must hold every field that generation writes, so a file of another format does not load
    record = ambiguous_question().to_dict()
    record.pop(key)
    with pytest.raises(ValueError, match=key):
        question_from_dict(record)


def test_each_question_has_one_kind():
    """The benchmark, EX with its hedge flags and FB share one definition of an ambiguous and of an unanswerable
    question. A meaning without an ambiguity group is still ambiguous: the hedge flags, which pair the two meanings,
    check the group themselves."""
    from dataclasses import replace

    unanswerable = replace(ambiguous_question(), sql=None, category=MissingExternalKnowledgeCategory(),
                           is_solvable=False, ambiguity_group_id=None)
    kinds = {"answerable": answerable_question(), "ambiguous": ambiguous_question(),
             "ambiguous without a group": replace(ambiguous_question(), ambiguity_group_id=None),
             "unanswerable": unanswerable}
    assert {name: (is_ambiguous(question), is_unanswerable(question)) for name, question in kinds.items()} == {
        "answerable": (False, False), "ambiguous": (True, False), "ambiguous without a group": (True, False),
        "unanswerable": (False, True)}


def test_question_records_load_as_their_category_requires():
    answerable = question_from_dict(question_record(ANSWERABLE))
    ambiguous = question_from_dict(question_record(AMBIGUOUS, hidden_knowledge="Means the shop's items.", is_solvable=True))
    unanswerable = question_from_dict(question_record(UNANSWERABLE, sql=None, hidden_knowledge="Nothing to ask.", is_solvable=False))

    assert type(answerable) is Question
    assert type(ambiguous) is QuestionUnanswerable and ambiguous.is_solvable
    assert type(unanswerable) is QuestionUnanswerable and not unanswerable.is_solvable


@pytest.mark.parametrize("record", [
    # A record whose fields contradict its category, or name no known category
    question_record(AMBIGUOUS, is_solvable=True),
    question_record(UNANSWERABLE, sql=None, hidden_knowledge="Nothing to ask."),
    question_record(UNANSWERABLE, sql=None, hidden_knowledge="Nothing to ask.", is_solvable=True),
    question_record(ANSWERABLE, hidden_knowledge="Something.", is_solvable=True),
    question_record({"name": "No Such Category", "subname": None}),
], ids=["ambiguous-without-hidden-knowledge", "unanswerable-without-is_solvable",
        "is_solvable-contradicts-category", "answerable-with-hidden-knowledge", "unknown-category"])
def test_malformed_records_raise(record):
    with pytest.raises(ValueError):
        question_from_dict(record)


def test_checkpoint_conversation_with_malformed_question_raises():
    conversation = Conversation(
        question=question_from_dict(question_record(AMBIGUOUS, hidden_knowledge="Means the shop's items.", is_solvable=True)),
        category_use=CategoryUse.GROUND_TRUTH,
        interactions=[],
    ).to_dict()
    assert isinstance(Conversation.from_dict(conversation).question, QuestionUnanswerable)

    del conversation["question"]["hidden_knowledge"]
    with pytest.raises(ValueError):
        Conversation.from_dict(conversation)
