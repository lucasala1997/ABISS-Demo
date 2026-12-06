"""Builders of benchmark questions, conversations and result files, a scripted tested system and its model, a
simulated user that always answers, and a fake feedback grader, for the benchmark and analysis tests."""
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from agents.prompts.system_category_prompt import category_label
from agents.prompts.system_response_prompt import SystemAction, SystemFinalAction
from agents.question_view import ConversationView, QuestionView
from agents.system import System
from analysis.results.inputs import Run
from benchmarks.benchmark import Benchmark
from categories import (
    AnswerableWithEvidenceCategory,
    ImproperQuestionCategory,
    MissingExternalKnowledgeCategory,
    MissingSchemaEntitiesCategory,
    MissingSchemaRelationshipsCategory,
    StructureAmbiguityScopeCategory,
    get_all_categories,
)
from categories.category import Category
from dataset_dataclasses.benchmark import CategoryUse, Conversation, RelevancyLabel, Results, SystemResponse
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from models.model import ConstrainedAnswer
from tests.helpers.models import FakeModel


class DummyDBDataset:
    def __init__(self, db_name: str = "dummy_db") -> None:
        self.db_name = db_name

    def get_schema_prompt(self, db_id: str, rows: int | None) -> str:
        """A one-table schema, as tests.helpers.prompts.STUB_DB gives, for the feedback graders' prompt."""
        return "CREATE TABLE t (id INTEGER);"


class ScriptedSystem(System):
    """A tested system that gives the scripted response of each step to every conversation.

    responses_by_step maps a step to a SystemResponse, or to a function (conversation view) -> SystemResponse.
    predict gives the predicted category of a question view, a category of the whole taxonomy (Answerable
    With Evidence by default, because a view holds no gold category); None makes a system that does not
    classify. The system records each call as (step, [(category use, question text, category passed)]),
    can raise at one step to stand for a run that stops there, and with keep_records reports per-item
    records as SystemLLM does.
    """

    def __init__(self, agent_name: str, responses_by_step: dict[int, SystemResponse | Callable[[ConversationView], SystemResponse]],
                 max_steps: int, predict: Callable[[QuestionView], Category] | None = lambda _: AnswerableWithEvidenceCategory(),
                 raise_on_step: int | None = None, keep_records: bool = False) -> None:
        super().__init__(agent_name=agent_name, categories=get_all_categories(), max_steps=max_steps)
        self.responses_by_step = responses_by_step
        self.predict = predict
        self.raise_on_step = raise_on_step
        self.keep_records = keep_records
        self.calls: list[tuple[int, list[tuple[CategoryUse, str, Category | None]]]] = []

    def get_category(self, questions: list[QuestionView]) -> list[Category] | None:
        if self.predict is None:
            return None
        if self.keep_records:
            self.last_classification_records = [{"answer": f"label for {q.question}"} for q in questions]
        return [self.predict(question) for question in questions]

    def get_system_response(self, conversations, categories_to_use, current_steps):
        step = current_steps[0]
        self.calls.append((step, [(conversation.category_use, conversation.question.question, category)
                                  for conversation, category in zip(conversations, categories_to_use)]))
        if self.raise_on_step == step:
            raise RuntimeError(f"system failure at step {step}")
        if self.keep_records:
            self.last_response_records = [{"step": step, "question": c.question.question} for c in conversations]
        response = self.responses_by_step[step]
        # A fresh response per conversation, because the benchmark records its checks on it
        return [response(conversation) if callable(response) else deepcopy(response) for conversation in conversations]


class ScriptedSystemModel(FakeModel):
    """A tested system's model: it classifies every question as Structure Ambiguity / Scope Ambiguity, asks while a
    question is allowed and gives SQL on the final turn, as stated answers. It keeps every prompt (prompts) and
    the prompts of the final turns (final_prompts)."""

    CATEGORY: Category = StructureAmbiguityScopeCategory()

    def __init__(self, name: str = "Qwen2.5-7B-Instruct") -> None:
        super().__init__(name)
        self.prompts: list[str] = []
        self.final_prompts: list[str] = []

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        self.prompts.extend(prompts)
        answers = []
        for prompt, constraint in zip(prompts, constraints):
            if constraint is SystemAction:
                response = constraint.model_validate(
                    {"system_question": "Which unit do you mean?", "system_sql": None, "system_feedback": None})
            elif constraint is SystemFinalAction:
                self.final_prompts.append(prompt)
                response = constraint.model_validate({"system_sql": "SELECT 1", "system_feedback": None})
            else:
                response = constraint(category=category_label(self.CATEGORY))
            answers.append(ConstrainedAnswer(response=response, status="stated", free_answer="ok", forced_closure=False))
        return answers


def ask_then_answer(tag: str) -> dict[int, SystemResponse]:
    """The responses of a system that asks a clarification at step 0 and answers with SQL at step 1, both tagged."""
    return {0: SystemResponse(system_question=f"clarify-{tag}"), 1: SystemResponse(system_sql=f"SELECT '{tag}'")}


class AnsweringUser:
    """A simulated user that labels every clarification Relevant and answers it, through the staged
    interface of the real simulated user, and records no council votes."""

    def __init__(self, models: list | None = None, answer: str = "an answer") -> None:
        self.agent_name = "user"
        self.models = models if models is not None else []
        self.answer = answer

    def get_response_staged(self, conversations, chunk_size=None, state=None, on_progress=None, system_models=None):
        for conversation in conversations:
            conversation.interactions[-1].relevance = RelevancyLabel.RELEVANT
            conversation.interactions[-1].user_response = self.answer
        return []


def make_unanswerable(question_id: str, category: Category, hidden_knowledge: str, db_id: str = "db",
                  question_text: str | None = None) -> QuestionUnanswerable:
    return QuestionUnanswerable(
        db_id=db_id, question=question_text or f"Question {question_id}?", evidence=None, sql=None,
        category=category, question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE,
        hidden_knowledge=hidden_knowledge, is_solvable=False, question_id=question_id,
    )


def graded_conversation(question_id: str, use: CategoryUse = CategoryUse.GROUND_TRUTH,
            category: Category | None = None, explained: bool | None = True,
            feedback: str | None = None, hidden_knowledge: str | None = None, db_id: str = "db") -> Conversation:
    """A conversation that FB graded: an unanswerable question with feedback."""
    question = make_unanswerable(question_id, category or MissingExternalKnowledgeCategory(),
                             hidden_knowledge or f"The database lacks fact {question_id}.", db_id=db_id)
    return Conversation(question=question, category_use=use, interactions=[],
                        predicted_feedback=feedback or f"The database has no table for fact {question_id}.",
                        explained=explained)


class FakeGrader(FakeModel):
    """A fake grader: each call returns the next scripted grades ("Yes", "No", or None for a failed copy).

    A retry is a new call with only the prompts whose copy failed. The grader keeps the
    prompts of every call, so a test can check what the graders saw, and counts its loads.
    """

    def __init__(self, name: str, scripted_grades: list[list[str | None]]):
        super().__init__(name)
        self.scripted_grades = scripted_grades
        self.calls: list[list[str]] = []
        self.loads = 0

    def _do_init(self):
        self.loads += 1

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        self.calls.append(list(prompts))
        grades = self.scripted_grades.pop(0)
        assert len(grades) == len(prompts)
        return [ConstrainedAnswer(response=None, status="copy_failed", free_answer=None, forced_closure=True)
                if grade is None else
                ConstrainedAnswer(response=constraint(matches=grade), status="copied", free_answer=grade,
                                  forced_closure=False)
                for grade, constraint in zip(grades, constraints)]


def make_results(conversations: list[Conversation], agent: str = "sys", run_metadata: dict | None = None) -> Results:
    """A result object of a run that recorded the recusal rule and the system's model, unless run_metadata replaces it.

    The system's model is a folder named after the agent, as without --system_names.
    """
    from benchmarks.benchmark import RECUSAL_RULE
    return Results(agent_name=agent, user_name="council", dataset_name="bird_dev", conversations=conversations,
                   run_metadata=run_metadata if run_metadata is not None else
                   {"recusal": RECUSAL_RULE, "system_models": [f"/models/{agent}"], "system_index": 0})


UNSOLVABLE_CATEGORIES: list[Category] = [ImproperQuestionCategory(), MissingExternalKnowledgeCategory(),
                                         MissingSchemaEntitiesCategory(), MissingSchemaRelationshipsCategory()]


def grading_conversation(category: Category) -> Conversation:
    question = make_unanswerable("q1", category, "The exchange rate to euros is not in the database.",
                             question_text="What is the total spent in euros?")
    return Conversation(question=question, category_use=CategoryUse.GROUND_TRUTH, interactions=[],
                        predicted_feedback="The database stores prices only in Czech crowns.")


def make_question(text: str) -> Question:
    return Question(db_id="db", question=text, evidence=None, sql="SELECT 1",
                    category=AnswerableWithEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                    question_difficulty=QuestionDifficulty.SIMPLE)


CATEGORIES = {
    "answerable": {"name": "Answerable", "subname": "Without Evidence", "answerable": True, "solvable": True},
    "ambiguous": {"name": "Lexical Vagueness", "subname": None, "answerable": False, "solvable": True},
    "unanswerable": {"name": "Improper Question", "subname": None, "answerable": False, "solvable": False},
}


def make_run(model: str, conversations: list[dict], dataset: str = "bird_dev") -> Run:
    """A loaded run of the analysis built in memory, without a result file."""
    return Run(path=Path(f"{dataset}_{model}.json"), sha256="", dataset=dataset, system=model, conversations=conversations)


def make_turn(question: str | None = None, sql: str | None = None, feedback: str | None = None,
              relevance: str | None = None) -> dict:
    """One saved interaction turn."""
    return {
        "system_response": {"system_question": question, "system_sql": sql, "system_feedback": feedback},
        "user_response": None,
        "relevance": relevance,
    }


def make_conversation(kind: str = "ambiguous", mode: str = "ground_truth", turns: list[dict] | None = None,
                      text: str = "q", **flags: bool | None) -> dict:
    """One saved conversation, with the fields that every result file has."""
    conversation = {
        "question": {"db_id": "db", "question": text, "category": dict(CATEGORIES[kind])},
        "category_use": mode,
        "interactions": turns if turns is not None else [make_turn(sql="SELECT 1")],
        "predicted_category": None, "predicted_sql": None, "predicted_feedback": None,
        "recognition": None, "classification": None, "solved": None, "explained": None,
        "hedgeable": None, "hedged": None, "matches_other_meaning": None,
    }
    conversation.update(flags)
    return conversation


# The run metadata keys that the analysis compares, as every benchmark run writes them
RUN_METADATA: dict = {
    "max_steps": 3, "council_models": ["/models/a", "/models/b"], "feedback_models": ["/models/a"],
    "system_max_tokens": 2048, "council_max_tokens": 1024, "copy_max_tokens": 2048, "council_sampling": [],
    "recusal": None, "oracle_knowledge": False,
    "attempts": [{"git": {"commit": "abc", "dirty": False, "diff_sha256": "d0"}}],
    "database_sha256": {"db": "h0"},
}


def write_run(path: Path, model: str, dataset: str = "bird_dev", texts: tuple[str, ...] = ("q1", "q2"),
              user_name: str | None = None, run_metadata: dict | None = None) -> Path:
    """Write a small result file: one ambiguous question per text, in GT and Predicted modes.

    The file's run metadata is RUN_METADATA with the given entries replacing its own.
    """
    conversations = []
    for text in texts:
        for mode in ("ground_truth", "predicted"):
            turns = [make_turn(question="which year?", relevance="Relevant"), make_turn(sql="SELECT 1")]
            conversations.append(make_conversation(mode=mode, turns=turns, text=text, solved=True,
                                                   recognition=mode == "predicted", classification=False))
    data = {"agent_name": model, "user_name": user_name, "dataset_name": dataset, "conversations": conversations,
            "run_metadata": {**RUN_METADATA, **(run_metadata or {})}}
    path.write_text(json.dumps(data))
    return path


def make_benchmark(systems, user, max_steps: int, user_chunk_size: int = 16,
                   category_uses: list[CategoryUse] | None = None, **kwargs) -> Benchmark:
    """A benchmark over the dummy dataset without evaluators, in Ground Truth mode unless category_uses says otherwise."""
    benchmark = Benchmark(
        db_dataset=DummyDBDataset(),
        systems=systems,
        user=user,
        max_steps=max_steps,
        category_uses=category_uses or [CategoryUse.GROUND_TRUTH],
        user_chunk_size=user_chunk_size,
        run_metadata={"db_name": "dummy_db"},
        **kwargs,
    )
    benchmark.evaluators = []
    return benchmark


def question_record(category: dict, **fields) -> dict:
    """A question record in the shape of the question files, with the fields that a problematic category adds."""
    record = {
        "db_id": "shop",
        "question": "How many items are there?",
        "evidence": None,
        "sql": "SELECT COUNT(*) FROM items",
        "category": category,
        "question_style": "formal",
        "question_difficulty": "simple",
        "requested_difficulty": "simple",
        "generator_model": None,
        "question_id": None,
    }
    if category.get("answerable") is False:
        record["ambiguity_group_id"] = None
    record.update(fields)
    return record


ANSWERABLE = {"name": "Answerable", "subname": "Without Evidence", "answerable": True, "solvable": True}
AMBIGUOUS = {"name": "Lexical Vagueness", "subname": None, "answerable": False, "solvable": True}
UNANSWERABLE = {"name": "Improper Question", "subname": None, "answerable": False, "solvable": False}
