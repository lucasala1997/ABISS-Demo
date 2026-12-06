"""Tests of the plug-in systems of --system_class (agents/plugin.py) and their gold-free view (agents/question_view.py).

A plug-in system must see no answer: no reference SQL, category, hidden knowledge, ambiguity
group, question id, relevance label or score. It must still get what its category use gives,
and its records must reach the result file. The built-in SystemLLM behind the same wrapper
must send byte-identical prompts and give identical conversations, which shows that the view
holds everything that our own system reads.
"""
from dataclasses import fields, replace
from pathlib import Path

import pytest

from agents.plugin import load_system_class, make_tested_system, system_class_record, uses_model
from agents.prompts.system_category_prompt import category_label, get_category_classification_prompt
from agents.prompts.system_response_prompt import get_system_response_prompt
from agents.question_view import ConversationView, QuestionView, TurnView, conversation_view, question_view
from agents.system import System
from agents.system_llm import SystemLLM
from benchmarks.benchmark import Benchmark
from categories import (
    AnswerableWithEvidenceCategory, LexicalVaguenessCategory, MissingExternalKnowledgeCategory,
    StructureAmbiguityScopeCategory, get_all_categories,
)
from dataset_dataclasses.benchmark import CategoryUse, SystemResponse, category_shown
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from tests.helpers.benchmark import AnsweringUser, DummyDBDataset, ScriptedSystemModel

CODE_ROOT: Path = Path(__file__).resolve().parents[1]
GOLD = LexicalVaguenessCategory()
PREDICTED = StructureAmbiguityScopeCategory()
# The fields that hold an answer, on the benchmark's objects; none may reach a plug-in
GOLD_FIELDS = {"sql", "category", "hidden_knowledge", "is_solvable", "ambiguity_group_id", "question_id",
               "question_difficulty", "requested_difficulty", "question_style", "generator_model"}


def _questions() -> list[Question]:
    """An answerable question with evidence, one meaning of an ambiguous question and an unanswerable one."""
    common = dict(db_id="shop", question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE)
    return [
        Question(question="How many items cost more than 5?", evidence="Price is in euros.", sql="SELECT 2",
                 category=AnswerableWithEvidenceCategory(), question_id="q_a_0", **common),
        QuestionUnanswerable(question="Which items are expensive?", evidence=None, sql="SELECT name WHERE price > 8",
                             category=GOLD, hidden_knowledge="Expensive means above 8 euros.", is_solvable=True,
                             ambiguity_group_id="amb_b", question_id="q_b_0", **common),
        QuestionUnanswerable(question="What is the price in dollars?", evidence=None, sql=None,
                             category=MissingExternalKnowledgeCategory(), hidden_knowledge="The rate is 1.1.",
                             is_solvable=False, question_id="q_c_0", **common),
    ]


class _SpySystem(System):
    """A plug-in that records what it receives, asks once and then answers, and keeps records."""

    instances: list["_SpySystem"] = []

    def __init__(self, agent_name, model, db, categories, max_steps):
        super().__init__(agent_name, categories, max_steps)
        self.model = model
        self.classified: list = []
        self.calls: list[tuple[int, list, list]] = []
        _SpySystem.instances.append(self)

    def get_category(self, questions):
        self.classified = list(questions)
        self.last_classification_records = [{"seen": q.question} for q in questions]
        return [PREDICTED for _ in questions]

    def get_system_response(self, conversations, categories_to_use, current_steps):
        step = current_steps[0]
        self.calls.append((step, list(conversations), list(categories_to_use)))
        for conversation in conversations:
            for turn in conversation.interactions:
                # A plug-in may change its copy; the benchmark's conversation must not change
                turn.system_response.system_sql = "SELECT 'changed'"
        self.last_response_records = [{"step": step} for _ in conversations]
        if step == 0:
            return [SystemResponse(system_question="Which unit?") for _ in conversations]
        return [SystemResponse(system_sql="SELECT 1") for _ in conversations]


def _run(system: System, max_steps: int, questions: list[Question] | None = None):
    benchmark = Benchmark(DummyDBDataset(), [system], AnsweringUser(), max_steps, list(CategoryUse))  # type: ignore[arg-type]
    benchmark.evaluators = []
    [(results, _)] = benchmark.run(questions or _questions())
    return results


def test_a_plugin_sees_only_the_gold_free_view_and_what_its_category_use_gives():
    _SpySystem.instances.clear()
    system = make_tested_system(_SpySystem, "spy", None, DummyDBDataset(), get_all_categories(), 1)
    assert isinstance(system, _SpySystem) and system.agent_name == "spy"
    [spy] = _SpySystem.instances
    results = _run(system, max_steps=1)

    assert spy.classified and all(type(q) is QuestionView for q in spy.classified)
    assert {field.name for field in fields(QuestionView)} == {"db_id", "question", "evidence"}
    assert {field.name for field in fields(ConversationView)} == {"question", "category_use", "interactions"}
    assert {field.name for field in fields(TurnView)} == {"system_response", "user_response"}
    [(step0, first, categories0), (step1, second, categories1)] = spy.calls
    assert (step0, step1) == (0, 1)
    for conversation in first + second:
        assert type(conversation) is ConversationView and type(conversation.question) is QuestionView
        assert not GOLD_FIELDS & set(vars(conversation.question))
    # The second turn shows the first: the system's question and the user's reply, no label or record
    for conversation in second:
        [turn] = conversation.interactions
        assert turn.system_response.system_question == "Which unit?" and turn.user_response == "an answer"
        assert not hasattr(turn, "relevance") and turn.system_response.check_results is None
    # Each category use passes what it passes to SystemLLM
    gold_of = {q.question: q.category.get_label() for q in _questions()}
    for conversations, categories in ((first, categories0), (second, categories1)):
        for conversation, category in zip(conversations, categories):
            expected = {CategoryUse.GROUND_TRUTH: gold_of[conversation.question.question],
                        CategoryUse.PREDICTED: PREDICTED.get_label()}.get(conversation.category_use)
            assert (category.get_label() if category is not None else None) == expected
    # The plug-in's change to its copy did not reach the result, and its records did
    assert all(c.interactions[0].system_response.system_sql is None for c in results.conversations)
    assert all(c.classification_record == {"seen": c.question.question} for c in results.conversations)
    assert all(c.interactions[1].system_response.response_record == {"step": 1} for c in results.conversations)


def test_systemllm_builds_the_same_prompts_from_the_views_as_from_the_full_objects():
    """The benchmark gives every system the gold-free views. SystemLLM builds from them exactly the prompts that the
    full objects give, in the classification and in every turn of every mode, so the views hold all that it reads."""
    model = ScriptedSystemModel()
    db, categories = DummyDBDataset(), get_all_categories()
    system = SystemLLM("Qwen2.5-7B-Instruct", model=model, db=db, categories=categories, max_steps=2)  # type: ignore[arg-type]
    results = _run(system, max_steps=2)

    for question in _questions():
        assert (get_category_classification_prompt(db, question_view(question), categories, system.category_response_model)  # type: ignore[arg-type]
                == get_category_classification_prompt(db, question, categories, system.category_response_model))  # type: ignore[arg-type]
    turns = 0
    for conversation in results.conversations:
        for step in range(len(conversation.interactions)):
            before = replace(conversation, interactions=conversation.interactions[:step])
            full, _ = get_system_response_prompt(db, before, category_shown(before), step, 2, categories=categories)  # type: ignore[arg-type]
            view, _ = get_system_response_prompt(db, conversation_view(before), category_shown(before), step, 2,  # type: ignore[arg-type]
                                                 categories=categories)
            assert view == full
            turns += 1
    # Three turns of four modes for three questions
    assert turns == 3 * 4 * 3 and len(model.prompts) == 3 + turns


def test_the_example_plugin_answers_on_the_first_turn_without_the_answers():
    example = load_system_class(f"{CODE_ROOT / 'examples' / 'single_turn_system.py'}:SingleTurnSystem")
    assert uses_model(example)
    model = ScriptedSystemModel()
    results = _run(make_tested_system(example, "Qwen2.5-7B-Instruct", model, DummyDBDataset(), get_all_categories(), 3),
                   max_steps=3)
    # It does not classify, so only the two modes without a predicted category run
    assert {c.category_use for c in results.conversations} == {CategoryUse.NO_CATEGORY, CategoryUse.NO_TAXONOMY}
    assert all(c.predicted_sql == "SELECT 1" and len(c.interactions) == 1 for c in results.conversations)
    assert all(c.interactions[0].system_response.response_record["status"] == "stated" for c in results.conversations)
    for question in _questions():
        hidden = [question.sql, getattr(question, "hidden_knowledge", None)]
        assert not any(text and text in prompt for text in hidden for prompt in model.prompts)


class _NoModelSystem(System):
    uses_model = False

    def __init__(self, agent_name, model, db, categories, max_steps):
        super().__init__(agent_name, categories, max_steps)
        assert model is None

    def get_system_response(self, conversations, categories_to_use, current_steps):
        return [SystemResponse(system_feedback="I cannot tell.") for _ in conversations]


def test_a_plugin_without_a_model_gets_none_and_records_its_file():
    assert not uses_model(_NoModelSystem) and uses_model(None) and uses_model(_SpySystem)
    results = _run(make_tested_system(_NoModelSystem, "rules", None, DummyDBDataset(), get_all_categories(), 3), 3)
    assert all(c.predicted_feedback == "I cannot tell." for c in results.conversations)
    record = system_class_record("tests.test_plugin_systems:_NoModelSystem", _NoModelSystem)
    assert record["spec"] == "tests.test_plugin_systems:_NoModelSystem" and len(record["module_sha256"]) == 64


@pytest.mark.parametrize("spec, message", [
    ("agents.system_llm", "must be 'module:Class'"),
    ("no_such_module_abiss:System", "cannot import module"),
    ("agents.system_llm:NoSuchClass", "not a subclass"),
    ("agents.system_llm:get_answer_record", "not a subclass"),
    ("agents.system:System", "is abstract"),
    ("examples/no_such_file.py:System", "no file"),
], ids=["no-class", "no-module", "no-attribute", "not-a-class", "abstract", "no-file"])
def test_a_wrong_system_class_is_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        load_system_class(spec)


class _SharedResponseSystem(System):
    """A plug-in that returns one SystemResponse object for all conversations of a call."""

    def __init__(self, agent_name, model, db, categories, max_steps):
        super().__init__(agent_name, categories, max_steps)

    def get_system_response(self, conversations, categories_to_use, current_steps):
        shared = SystemResponse(system_sql="SELECT 1")
        self.last_response_records = [{"conversation": i} for i in range(len(conversations))]
        return [shared] * len(conversations)


def test_one_response_object_for_all_conversations_keeps_each_conversations_record():
    """The benchmark writes each response's record onto the object it gets, so it copies every response first."""
    system = make_tested_system(_SharedResponseSystem, "shared", None, DummyDBDataset(), get_all_categories(), 0)
    results = _run(system, max_steps=0)
    records = [c.interactions[0].system_response.response_record for c in results.conversations]
    assert len({r["conversation"] for r in records}) == len(records) > 1


class _LabelSystem(_SharedResponseSystem):
    """A plug-in whose classification returns the labels as text instead of Category objects."""

    def get_category(self, questions):
        return [category_label(PREDICTED) for _ in questions]


def test_a_predicted_label_instead_of_a_category_is_refused_at_classification():
    """Labels as text would make every classification wrong and crash only when the run is scored."""
    system = make_tested_system(_LabelSystem, "labels", None, DummyDBDataset(), get_all_categories(), 0)
    with pytest.raises(ValueError, match="must return Category objects of its taxonomy"):
        _run(system, max_steps=0)


class _RecordsAtFirstStepSystem(System):
    """A plug-in that sets its response records when it asks, and not when it answers."""

    def __init__(self, agent_name, model, db, categories, max_steps):
        super().__init__(agent_name, categories, max_steps)

    def get_system_response(self, conversations, categories_to_use, current_steps):
        if current_steps[0] == 0:
            self.last_response_records = [{"step": 0} for _ in conversations]
            return [SystemResponse(system_question="Which unit?") for _ in conversations]
        return [SystemResponse(system_sql="SELECT 1") for _ in conversations]


def test_records_of_an_earlier_call_are_not_attached_to_later_responses():
    system = make_tested_system(_RecordsAtFirstStepSystem, "first", None, DummyDBDataset(), get_all_categories(), 1)
    results = _run(system, max_steps=1)
    assert all(c.interactions[0].system_response.response_record == {"step": 0} for c in results.conversations)
    assert all(c.interactions[1].system_response.response_record is None for c in results.conversations)


class _WrongInitSystem(System):
    def __init__(self, name):
        super().__init__(name, [], 0)

    def get_system_response(self, conversations, categories_to_use, current_steps):
        return []


def test_a_plugin_file_or_constructor_of_the_wrong_kind_gets_a_clear_error(tmp_path):
    text_file = tmp_path / "my_system.txt"
    text_file.write_text("class MySystem: pass\n")
    with pytest.raises(ValueError, match="is not a Python file"):
        load_system_class(f"{text_file}:MySystem")
    with pytest.raises(ValueError, match="must accept the keyword arguments agent_name, model, db, categories"):
        make_tested_system(_WrongInitSystem, "wrong", None, DummyDBDataset(), get_all_categories(), 0)


class _FailingModel(ScriptedSystemModel):
    """A model whose generation raises; it counts its loads and closes."""

    def __init__(self) -> None:
        super().__init__()
        self.loads = self.closes = 0

    def _do_init(self):
        self.loads += 1

    def _do_close(self):
        self.closes += 1

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        raise RuntimeError("the engine stopped")


def test_systemllm_closes_its_model_when_the_generation_raises():
    model = _FailingModel()
    system = SystemLLM("failing", model=model, db=DummyDBDataset(), categories=get_all_categories(), max_steps=0)
    with pytest.raises(RuntimeError, match="the engine stopped"):
        system.get_category(_questions()[:1])
    assert model.loads == model.closes == 1
