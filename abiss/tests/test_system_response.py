"""Tests for the tested systems' answers and what each category use shows them.

A system answers each turn with exactly one action: a clarification question, SQL or feedback,
and never a question on the final turn. The copy schema enforces this for our adapter, and the
benchmark checks every response of any system, so a response without exactly one valid action
ends its conversation as a failed turn. Each category use passes the system its own category
information: the gold category, the predicted one, the whole taxonomy, or nothing.
"""
import pytest
from pydantic import BaseModel, ValidationError

from agents.prompts import system_response_prompt
from agents.prompts.system_response_prompt import SystemAction, SystemFinalAction, get_system_response_result
from agents.system_llm import SystemLLM
from categories import LexicalVaguenessCategory, StructureAmbiguityScopeCategory, get_all_categories
from categories.category import Category
from dataset_dataclasses.benchmark import CategoryUse, Conversation, SystemResponse
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from models.model import ConstrainedAnswer
from tests.helpers.models import FakeModel
from tests.helpers.benchmark import AnsweringUser, DummyDBDataset, ScriptedSystem, ScriptedSystemModel, make_benchmark
# Registers a stub vllm package when vLLM is not installed; make_model is a fixture used by name
from tests.helpers.fake_vllm import make_model  # noqa: F401


class _CopyModel(FakeModel):
    """A fake adapter: each answer is the scripted copy text validated against its request's constraint, or a failed copy.

    Answer i of a call points to the trace line "trace-i".
    """

    def __init__(self, copies: list[str | None]):
        super().__init__("fake-system")
        self.copies = copies
        self.constraints: list[type[BaseModel]] = []

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        self.constraints.extend(constraints)
        answers = []
        for i, (copy, constraint) in enumerate(zip(self.copies, constraints)):
            if copy is None:
                answers.append(ConstrainedAnswer(response=None, status="copy_failed", free_answer="I am not sure.",
                                                 forced_closure=False, trace_id=f"trace-{i}"))
            else:
                answers.append(ConstrainedAnswer(response=constraint.model_validate_json(copy), status="copied",
                                                 free_answer=f"My answer: {copy}", forced_closure=False,
                                                 trace_id=f"trace-{i}"))
        return answers


def _question(text: str = "How many?") -> Question:
    return Question(db_id="db", question=text, evidence=None, sql="SELECT 1", category=LexicalVaguenessCategory(),
                    question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE)


@pytest.mark.parametrize("copy, valid", [
    ('{"system_question": "Which year?", "system_sql": null, "system_feedback": null}', True),
    ('{"system_question": null, "system_sql": "SELECT 1", "system_feedback": null}', True),
    ('{"system_question": null, "system_sql": null, "system_feedback": "No price table."}', True),
    # The action is a plain string, so that the copy can write JSON escapes; an empty action
    # therefore passes the schema, and the benchmark's check fails the turn
    ('{"system_question": "", "system_sql": null, "system_feedback": null}', True),
    ('{"system_question": null, "system_sql": null, "system_feedback": null}', False),
    ('{"system_question": "Which year?", "system_sql": "SELECT 1", "system_feedback": null}', False),
    ('{"system_sql": "SELECT 1"}', False),
], ids=["question", "sql", "feedback", "empty-question", "no-action", "two-actions", "missing-fields"])
def test_one_action_schema(copy, valid):
    if valid:
        response = SystemAction.model_validate_json(copy)
        assert sum(value is not None for value in response.root.model_dump().values()) == 1
    else:
        with pytest.raises(ValidationError):
            SystemAction.model_validate_json(copy)


def test_final_turn_schema_has_no_question():
    assert SystemFinalAction.model_validate_json('{"system_sql": "SELECT 1", "system_feedback": null}').root.system_sql == "SELECT 1"
    with pytest.raises(ValidationError):
        SystemFinalAction.model_validate_json('{"system_question": "Which year?", "system_sql": null, "system_feedback": null}')
    with pytest.raises(ValidationError):
        SystemFinalAction.model_validate_json('{"system_sql": "SELECT 1", "system_feedback": "No table."}')


def test_system_llm_copies_one_action_per_turn_and_records_the_free_answer():
    copies = [
        '{"system_question": "Which year?", "system_sql": null, "system_feedback": null}',
        None,
        '{"system_sql": "SELECT 2", "system_feedback": null}',
    ]
    model = _CopyModel(copies)
    system = SystemLLM("sys", model, DummyDBDataset(), get_all_categories(), max_steps=3)  # type: ignore[arg-type]
    conversations = [Conversation(question=_question(), category_use=CategoryUse.NO_CATEGORY, interactions=[])
                     for _ in copies]

    # The third conversation is on its final turn
    responses = system.get_system_response(conversations, [None] * 3, [0, 0, 3])

    assert model.constraints == [SystemAction, SystemAction, SystemFinalAction]
    assert [(r.system_question, r.system_sql, r.system_feedback) for r in responses] == \
        [("Which year?", None, None), (None, None, None), (None, "SELECT 2", None)]
    # A failed turn's record points to the trace line that keeps its copy's text
    assert system.last_response_records[1] == {"status": "copy_failed", "forced_closure": False,
                                               "free_answer": "I am not sure.", "tokens": None,
                                               "trace_id": "trace-1", "finish_reason": None}
    assert system.last_response_records[2]["free_answer"] == 'My answer: {"system_sql": "SELECT 2", "system_feedback": null}'


def test_records_keep_how_the_free_step_ended(make_model, monkeypatch):
    # To count the finished answers that went to the copy, every record of a tested
    # system keeps the engine's finish reason. Neither free answer states a JSON:
    # the first ends normally with prose, the second is cut inside its reasoning by its budget
    finished, cut = ("x </think> It is vague . <eos>", "stop"), ("thinking about it", "length")
    question = '{"system_question": "Which year?", "system_sql": null, "system_feedback": null}'
    model, _ = make_model([finished, cut, finished, cut],
                          [('{"category": "Lexical Vagueness"}', "stop")] * 2 + [(question, "stop")] * 2,
                          max_model_len=1_000_000)
    # The fake engine cannot shut down, and the records do not depend on it
    monkeypatch.setattr(model, "close", lambda: None)
    system = SystemLLM("sys", model, DummyDBDataset(), get_all_categories(), max_steps=3)

    system.get_category([_question("q1"), _question("q2")])
    system.get_system_response([Conversation(question=_question(), category_use=CategoryUse.NO_CATEGORY,
                                             interactions=[]) for _ in range(2)], [None, None], [0, 0])

    for records in (system.last_classification_records, system.last_response_records):
        assert [(r["status"], r["forced_closure"], r["finish_reason"]) for r in records] == [
            ("copied", False, "stop"), ("copied", True, "length")]


def _run(responses_by_step: dict[int, SystemResponse], max_steps: int) -> Conversation:
    system = ScriptedSystem("scripted", responses_by_step, max_steps)
    benchmark = make_benchmark([system], AnsweringUser(), max_steps)
    [(results, _)] = benchmark.run([_question()])
    return results.conversations[0]


@pytest.mark.parametrize("response, max_steps, problem", [
    (SystemResponse(), 3, "no action: every field is empty"),
    (SystemResponse(system_question="Which year?", system_sql="SELECT 1"), 3, "2 actions: system_question, system_sql"),
    (SystemResponse(system_question="Which year?"), 0, "a clarification question on the final turn"),
    (SystemResponse(system_sql="  None "), 3, "no action: every field is empty"),
    (get_system_response_result(SystemAction.model_validate_json(
        '{"system_question": "", "system_sql": null, "system_feedback": null}')), 3, "no action: every field is empty"),
], ids=["no-action", "two-actions", "question-on-final-turn", "empty-like-text", "empty-question-from-the-copy"])
def test_response_without_one_valid_action_is_a_failed_turn(response, max_steps, problem):
    received = {"system_question": response.system_question, "system_sql": response.system_sql,
                "system_feedback": response.system_feedback}

    conversation = _run({0: response}, max_steps)

    # The conversation ends without an answer
    [turn] = conversation.interactions
    assert (conversation.predicted_sql, conversation.predicted_feedback, turn.user_response) == (None, None, None)
    stored = turn.system_response
    assert (stored.system_question, stored.system_sql, stored.system_feedback) == (None, None, None)
    assert stored.check_results == {"one_action": {"passed": False, "problems": [problem]}}
    assert stored.received_fields == (received if received != {name: None for name in received} else None)


def test_empty_like_text_beside_the_action_is_cleared():
    # "null" in an unused field is no action, so the response holds one action, the feedback
    conversation = _run({0: SystemResponse(system_sql="null", system_feedback="The table of prices is missing.")}, 0)

    stored = conversation.interactions[0].system_response
    assert (stored.system_sql, stored.system_feedback) == (None, "The table of prices is missing.")
    assert conversation.predicted_feedback == "The table of prices is missing."
    assert stored.check_results == {"one_action": {"passed": True, "problems": []}}
    assert stored.received_fields == {"system_question": None, "system_sql": "null",
                                      "system_feedback": "The table of prices is missing."}


# ---------------------------------------------------------------------------
# What each category use shows the system
# ---------------------------------------------------------------------------

GOLD: Category = LexicalVaguenessCategory()
PREDICTED: Category = StructureAmbiguityScopeCategory()


def _ambiguous_question() -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="db", question="Which items are expensive?", evidence=None, sql="SELECT 1",
                                category=GOLD, question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE,
                                hidden_knowledge="Expensive means a price of at least 7.", is_solvable=True)


def test_each_category_use_passes_its_category_to_the_system():
    system = ScriptedSystem("sys", {0: SystemResponse(system_sql="SELECT 1")}, max_steps=0, predict=lambda q: PREDICTED)
    benchmark = make_benchmark([system], AnsweringUser(), 0, category_uses=list(CategoryUse))

    benchmark.run([_ambiguous_question()])

    [(_, passed)] = system.calls
    assert {use: category for use, _, category in passed} == {
        CategoryUse.GROUND_TRUTH: GOLD, CategoryUse.PREDICTED: PREDICTED,
        CategoryUse.NO_CATEGORY: None, CategoryUse.NO_TAXONOMY: None,
    }


def test_each_category_use_shows_its_category_section():
    categories = get_all_categories()
    model = ScriptedSystemModel()
    system = SystemLLM("sys", model, DummyDBDataset(), categories, max_steps=0)  # type: ignore[arg-type]
    benchmark = make_benchmark([system], AnsweringUser(), 0, category_uses=list(CategoryUse))

    [(results, _)] = benchmark.run([_ambiguous_question()])

    sections = {
        "gold": system_response_prompt._diagnosed_category_section(GOLD),
        "predicted": system_response_prompt._diagnosed_category_section(PREDICTED),
        "taxonomy": system_response_prompt._taxonomy_reference_section(categories),
    }
    expected = {
        CategoryUse.GROUND_TRUTH: {"gold"},
        CategoryUse.PREDICTED: {"predicted"},
        CategoryUse.NO_CATEGORY: {"taxonomy"},
        CategoryUse.NO_TAXONOMY: set(),
    }
    prompts = dict(zip((conversation.category_use for conversation in results.conversations), model.final_prompts))
    assert set(prompts) == set(CategoryUse)
    for use, prompt in prompts.items():
        assert {name for name, section in sections.items() if section in prompt} == expected[use], use
    # Taxonomy-Free shows no category at all
    assert not any(category.get_definition() in prompts[CategoryUse.NO_TAXONOMY] for category in categories)


@pytest.mark.parametrize("category_use, category, categories", [
    (CategoryUse.GROUND_TRUTH, None, get_all_categories()),
    (CategoryUse.PREDICTED, None, get_all_categories()),
    (CategoryUse.NO_CATEGORY, GOLD, get_all_categories()),
    (CategoryUse.NO_CATEGORY, None, None),
    (CategoryUse.NO_TAXONOMY, GOLD, get_all_categories()),
], ids=["ground truth without category", "predicted without category", "taxonomy-only with a category",
        "taxonomy-only without the taxonomy", "taxonomy-free with a category"])
def test_a_category_that_does_not_fit_the_category_use_is_refused(category_use, category, categories):
    """The prompt takes its mode from the conversation's category use. A category, or a missing taxonomy, that does
    not fit that use raises, instead of rendering the prompt of another use."""
    conversation = Conversation(question=_ambiguous_question(), category_use=category_use, interactions=[])
    with pytest.raises(ValueError, match="category use"):
        system_response_prompt.get_system_response_prompt(DummyDBDataset(), conversation, category, 0, 3,  # type: ignore[arg-type]
                                                          categories=categories)


@pytest.mark.parametrize("constraint_name, fields", [
    ("SystemAction", ("system_question", "system_sql", "system_feedback")),
    ("SystemFinalAction", ("system_sql", "system_feedback")),
])
def test_copy_grammar_writes_every_field_with_one_action(constraint_name, fields):
    """Each branch of the copy grammar writes every field of the template in order, compact, with exactly
    one action as text and null in every other field; the final turn has no question."""
    from agents.prompts import system_response_prompt
    lines = getattr(system_response_prompt, constraint_name).COPY_GRAMMAR.splitlines()
    branches = [line.split(" ::= ", 1)[1] for line in lines if line.startswith("branch")]
    assert lines[0] == "root ::= " + " | ".join(f"branch{i}" for i in range(len(fields)))
    for action, branch in zip(fields, branches):
        assert branch.count(" text ") + branch.endswith(" text") == 1
        written = branch.replace('" text "', "TEXT").replace('\\"', '"').strip('"')
        assert written == "{" + ",".join(f'"{name}":' + ("TEXT" if name == action else "null") for name in fields) + "}"
