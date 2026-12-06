"""Fake council and writer models, small question builders and scripted answers for the generation and validation tests.

The fakes answer from scripts or from the prompt text, so the tests need no model.
"""
from collections.abc import Callable
from enum import Enum
import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel

from categories.answerable_with_evidence import AnswerableWithEvidenceCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from db_datasets.db_dataset import DBDataset
from generators.prompts.sql_prompt import SQLGenerationResponse
from models.model import ConstrainedAnswer, Model
from tests.helpers.models import FakeModel
from validators.prompts.category_conformance_prompt import CategoryConformanceResponse
from validators.prompts.category_consistency_prompt import CategoryConsistencyResponse
from validators.prompts.feedback_quality_check_prompt import FeedbackQualityCheckResponse
from validators.prompts.sql_judge_prompt import GTSatisfactionResponse
from validators.prompts.style_conformance_prompt import StyleConformanceResponse


def write_one_model(generator, model: Model, db_ids: list[str], categories: list, styles: list[QuestionStyle],
                    difficulties: list[QuestionDifficulty]):
    """Phase 1 and Phase 2 of one writer, as Generator.generate runs them: the questions and the writer answers."""
    questions, answers = generator.write_questions(model, db_ids, categories, styles, difficulties)
    return generator.write_sql(model, questions, answers)


# answer(call_number, conversation_text, constraint) -> the copy, or None for a failed copy
Answer = Callable[[int, str, type[BaseModel]], BaseModel | None]


class ScriptedModel(FakeModel):
    """A fake council model whose copies come from a function; it records every conversation and retry index."""

    def __init__(self, name: str, answer: Answer):
        super().__init__(name)
        self.answer = answer
        self.calls: list[list[str]] = []  # conversation texts per call
        self.retry_indices: list[int] = []  # retry index per call

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        call_number = len(self.calls)
        texts = ["\n".join(m["content"] for m in conversation)
                 for conversation in self.as_conversations(prompts)]
        self.calls.append(texts)
        self.retry_indices.append(retry_index)
        answers = []
        for text, constraint in zip(texts, constraints):
            response = self.answer(call_number, text, constraint)
            answers.append(ConstrainedAnswer(response=response, status="copied" if response is not None else "copy_failed",
                                             free_answer=None, forced_closure=False))
        return answers


# Generation records the writer of every question. The helpers' questions name a writer that is
# on no test council, so that every council model counts, unless a test sets the writer itself.
OUTSIDE_WRITER: str = "writer-outside-the-council"


def question(text: str = "Which items are there?", sql: str | None = "SELECT name FROM items") -> Question:
    return Question(db_id="shop", question=text, evidence="Items are in the items table.", sql=sql,
                    category=AnswerableWithEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                    question_difficulty=QuestionDifficulty.SIMPLE, generator_model=OUTSIDE_WRITER)


def interpretation(sql: str, hidden: str, group: str, text: str = "Which items are expensive?") -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question=text, evidence=None, sql=sql,
                                category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=hidden,
                                is_solvable=True, ambiguity_group_id=group, generator_model=OUTSIDE_WRITER)


def stage9_judge(prefer_own: bool, own_name: str = "Lexical Vagueness") -> Answer:
    """Stage 9 judge that picks the question's own category, or the competitor, wherever the prompt shows it.

    The judge reads the order from the prompt, because each comparison draws which category
    it shows first. own_name is the own category's label as the prompt writes it
    (Category.get_label).
    """
    def answer(call, text, constraint):
        own_is_a = f"## Category A\n**Category:** {own_name}\n" in text
        return CategoryConsistencyResponse(answer="A" if own_is_a == prefer_own else "B")
    return answer


def sql_answer(*sqls: str) -> Answer:
    """Challenger that writes sqls[0] at the first call and sqls[1] at a later call."""
    def answer(call, text, constraint):
        return SQLGenerationResponse(sql=sqls[min(call, len(sqls) - 1)])
    return answer


def comparison_without_result(db: DBDataset, monkeypatch) -> None:
    """Make every comparison reach its work limit, as wide results can, so that it has no result."""
    monkeypatch.setattr(db, "_compare_results_relaxed", lambda *args, **kwargs: None)


def copied(response: BaseModel) -> ConstrainedAnswer:
    return ConstrainedAnswer(response=response, status="copied", free_answer=None, forced_closure=False)


FAILED_COPY = ConstrainedAnswer(response=None, status="copy_failed", free_answer=None, forced_closure=False)


def fake_field_value(annotation: Any, text: str, number: int) -> Any:
    """A value of an output field's annotated type: text for a string, number for a number.

    It covers the types that an output class of a category can use: str, int, float, bool,
    a Literal (its first value), an Enum (its first member), a nested Pydantic model, a list
    of any of these, and an optional one.

    Raises:
        TypeError: For another type, naming it, so that a new output class whose field the fake
            writer cannot fill fails with this message instead of a validation error.
    """
    origin = get_origin(annotation)
    if origin is Annotated:
        return fake_field_value(get_args(annotation)[0], text, number)
    if origin in (Union, types.UnionType):
        options = [option for option in get_args(annotation) if option is not type(None)]
        return fake_field_value(options[0], text, number)
    if origin is Literal:
        return get_args(annotation)[0]
    if origin is list:
        [item] = get_args(annotation) or (str,)
        return [fake_field_value(item, text, number)]
    if annotation is str:
        return text
    if annotation is bool:
        return True
    if annotation is int:
        return number
    if annotation is float:
        return float(number)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return next(iter(annotation))
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation(**{name: fake_field_value(field.annotation, f"{name} {number}.", number)
                             for name, field in annotation.model_fields.items()})
    raise TypeError(f"The fake writer cannot fill an output field of type {annotation!r}. Add the type to "
                    f"fake_field_value in tests/helpers/generation.py.")


class FakeGeneratorModel(FakeModel):
    """Writes n distinct candidates per prompt, and SQL that names the texts of its prompt.

    Every text field gets a unique text, "<field name> <counter>.", and a field of another
    type a value of its type (see fake_field_value). Each SQL is the given
    query followed by a comment with the generated texts that its prompt holds, in the
    order they were written, so a test can tell which question an SQL was written for.
    first_prompt_tries[stage] lists how the first prompt of that stage fares at each try:
    "copy_failed" (no copy) or "empty" (every text field empty); a try past the list
    answers normally. failing_sample limits those outcomes to one sample of that prompt.
    crash makes every call raise, as a stopped engine does. Every prompt is recorded by
    stage in prompts.
    """

    def __init__(self, sql: str, n: int, first_prompt_tries: dict[str, list[str]] | None = None,
                 failing_sample: int | None = None, crash: bool = False):
        super().__init__("/models/fake-gen", sampling_kwargs={"n": n, "seed": 42})
        self.sql = sql
        self.counter = 0
        self.calls = 0
        self.first_prompt_tries: dict[str, list[str]] = first_prompt_tries or {}
        self.failing_sample = failing_sample
        self.crash = crash
        self.texts: list[str] = []  # every non-empty text written, in order
        self.prompts: dict[str, list[str]] = {}  # every prompt of each stage, retries included
        self.first_prompts: dict[str, str] = {}  # the first prompt of each stage
        self.retry_indices: dict[str, list[int]] = {}  # retry index of each call, by stage

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        if self.crash:
            raise RuntimeError("the engine stopped")
        stage = self._log_tag or ""
        self.prompts.setdefault(stage, []).extend(prompts)
        self.first_prompts.setdefault(stage, prompts[0])
        self.retry_indices.setdefault(stage, []).append(retry_index)
        tries = self.first_prompt_tries.get(stage, [])
        outcome = tries[retry_index] if retry_index < len(tries) else "answer"
        samples = [sample_index] if sample_index is not None else list(range((self.sampling_kwargs or {}).get("n", 1)))
        self.calls += 1
        answers: list[ConstrainedAnswer] = []
        for prompt, constraint in zip(prompts, constraints):
            for sample in samples:
                self.counter += 1
                fails_here = prompt == self.first_prompts[stage] and self.failing_sample in (None, sample)
                fares = outcome if fails_here else "answer"
                if fares == "copy_failed":
                    answers.append(FAILED_COPY)
                elif constraint is SQLGenerationResponse:
                    named = " | ".join(text for text in self.texts if text in prompt)
                    answers.append(copied(SQLGenerationResponse(sql="" if fares == "empty" else f"{self.sql} /* {named} */")))
                else:
                    fields = {name: fake_field_value(field.annotation, "" if fares == "empty" else f"{name} {self.counter}.",
                                                     self.counter)
                              for name, field in constraint.model_fields.items()}
                    self.texts.extend(value for value in fields.values() if isinstance(value, str) and value)
                    answers.append(copied(constraint(**fields)))
        return answers


class ScriptedCouncil(FakeModel):
    """A fake council: accepts every question, writes a challenger SQL that never matches,
    except in Stage 6 for the prompts in REACHED_SQL, rejects every Stage 7
    attempt, and in Stage 9 picks the category named in OWN_CATEGORIES wherever the prompt
    shows it, because each comparison draws which category it shows first."""

    # The label lines of the categories of the validation-pipeline candidates. Each is the
    # only one of its type there, so preferring it means preferring the question's own category.
    OWN_CATEGORIES = ("**Category:** Lexical Vagueness\n", "**Category:** Missing Schema Elements (Missing Entities or Attributes)\n")
    # The SQL written in Stage 6 when the prompt holds the key: the reference
    # of each question that the validation-pipeline tests keep, found by its hidden knowledge or text
    REACHED_SQL: dict[str, str] = {
        "**Hidden Knowledge:** Above 5.\n": "SELECT name FROM items WHERE price > 5",
        "**Hidden Knowledge:** Above 8.\n": "SELECT name FROM items WHERE price > 8",
        "## Question\n**Natural Language Question:** List the item names.\n": "SELECT name FROM items",
    }

    def __init__(self):
        super().__init__("council")
        self.calls = 0

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        texts = ["\n".join(m["content"] for m in conversation)
                 for conversation in self.as_conversations(prompts)]
        return [copied(response) for response in self._responses(texts, constraints)]

    def _responses(self, texts, constraints) -> list[BaseModel]:
        self.calls += 1
        answers: list[BaseModel] = []
        for text, constraint in zip(texts, constraints):
            if constraint is SQLGenerationResponse:
                reached = [sql for key, sql in self.REACHED_SQL.items() if key in text]
                in_sufficiency = self._log_tag == "information_sufficiency"
                # Outside Stage 6 a query that runs, returns rows and reads a table, but matches no
                # reference (a constant such as SELECT 1 reads no table, so it is no SQL)
                answers.append(SQLGenerationResponse(sql=reached[0] if in_sufficiency and reached else "SELECT id FROM items"))
            elif constraint is GTSatisfactionResponse:
                accept = self._log_tag != "unsolvability_verification"
                answers.append(GTSatisfactionResponse(answer="Yes" if accept else "No"))
            elif constraint is CategoryConformanceResponse:
                answers.append(CategoryConformanceResponse(belongs_to_category="Yes"))
            elif constraint is FeedbackQualityCheckResponse:
                answers.append(FeedbackQualityCheckResponse(is_valid="Yes"))
            elif constraint is CategoryConsistencyResponse:
                category_b = text.split("## Category B\n", 1)[1]
                answers.append(CategoryConsistencyResponse(answer="B" if category_b.startswith(self.OWN_CATEGORIES) else "A"))
            else:
                assert constraint is StyleConformanceResponse
                answers.append(StyleConformanceResponse(style_matches="Yes"))
        return answers


class PathNamedCouncil(ScriptedCouncil):
    """ScriptedCouncil under a model path, with its own table of the SQL that it writes in Stage 6."""

    def __init__(self, name: str, reached_sql: dict[str, str]):
        super().__init__()
        self.model_name = name
        self.REACHED_SQL = reached_sql
