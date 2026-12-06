"""Tests of the stated-answer rule (models.model_vllm.parse_stated_answer) on exact texts.

The stated answer is the last top-level JSON object of a finished free answer, when only
whitespace or one closing code fence follows it. Prose, an opening fence or a draft JSON may
come before it. It becomes the answer when it fits the request's format strictly: no type is
coerced, no field outside the schema is allowed, no key repeats, every value keeps its JSON
type, and a left-out field counts as null only when its schema allows nothing but null. Any
other answer goes to the copy into the format.

The texts are passed to the function directly, because the fake engine's word tokenizer puts
spaces between its tokens. tests/test_models_vllm.py tests the rule inside the adapter.
"""
import pytest
from pydantic import BaseModel

# Imported before models.model_vllm: it registers a stub vllm package when vLLM is not installed
from tests.helpers.fake_vllm import AnswerSchema, _Count, _Ids, _NullableAction
from agents.prompts.system_response_prompt import (  # noqa: E402
    FinalFeedbackAction, SQLAction, SystemAction, SystemFinalAction)
from models.model_vllm import parse_stated_answer  # noqa: E402


class _Nested(BaseModel):
    """A format with an object inside its object."""
    inner: AnswerSchema


@pytest.mark.parametrize("free_answer", [
    '{"answer":"y"}',                                             # the JSON alone
    '```json\n{"answer":"y"}\n```',                               # in a fence with a json tag
    '```\n{"answer":"y"}\n```',                                   # in a fence without a tag
    'The question asks for y, so the answer is y.\n\n{"answer":"y"}',  # prose, then the JSON
    'Step 1: the column is answer.\nStep 2: the value is y.\n```json\n{"answer": "y"}\n```',
    'Here: ```json {"answer":"y"} ```',                           # an inline fence after prose
    '```sql {"answer":"y"} ```',                                  # a fence with another language tag
    'The query would be:\n```sql\nSELECT y FROM t\n```\nSo:\n{"answer":"y"}',
    '```json\n{\n  "answer": "y"\n}\n```  \n',                    # whitespace after the fence
])
def test_json_that_ends_a_finished_answer_is_the_answer(free_answer):
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (AnswerSchema(answer="y"), False)


def test_a_union_format_takes_the_branch_that_the_json_fits():
    # The tested systems' one-action format is a union of actions
    free_answer = 'I will write the SQL.\n{"system_question":null,"system_sql":"SELECT 1","system_feedback":null}'
    response, filled = parse_stated_answer(free_answer, True, SystemAction)
    assert response is not None and filled is False
    assert response.root == SQLAction(system_question=None, system_sql="SELECT 1", system_feedback=None)


@pytest.mark.parametrize("free_answer", [
    'Draft: {"answer":"draft"}\nThe draft misses the filter, so I fix it.\n{"answer":"y"}',
    '```json {"answer":"draft"} ``` ```json {"answer":"y"} ```',  # two fenced objects
    '{"answer":"draft"}{"answer":"y"}',                          # no text between the two objects
])
def test_the_final_json_wins_over_a_draft(free_answer):
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (AnswerSchema(answer="y"), False)


def test_a_fitting_draft_does_not_rescue_a_final_json_that_fails():
    free_answer = 'Draft: {"answer":"y"}\nNow the final one.\n{"answer":"y","note":"z"}'
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (None, False)


@pytest.mark.parametrize("free_answer", ['{"outer": {"answer": "y"}}', 'Prose. {"outer": {"answer": "y"}}'])
def test_an_object_inside_the_final_object_is_not_a_candidate(free_answer):
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (None, False)
    # A scan that entered the final object would take its inner object as the last one,
    # which the closing brace follows, and so reject an answer that fits
    assert parse_stated_answer(free_answer.replace("outer", "inner"), True, _Nested) == (
        _Nested(inner=AnswerSchema(answer="y")), False)


def test_deeply_nested_text_before_the_json_is_skipped():
    # A model in a loop can write deep unclosed nesting; reading it raises a RecursionError,
    # not a ValueError, which must not stop the run
    free_answer = 'A loop: {"a": ' + "[" * 100_000 + '\n{"answer":"y"}'
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (AnswerSchema(answer="y"), False)


@pytest.mark.parametrize("free_answer", [
    'The answer is y.',                                           # prose without JSON
    '{"answer":"y"}\nI hope this helps.',
    '{"answer":"y"}.',
    '```json\n{"answer":"y"}\n```\nLet me double-check: the answer may be z.',
    '{"answer":"y"}\n```\n```',                                   # two closing fences
    '{"answer":"y"} {',                                           # a brace that starts no object
])
def test_json_followed_by_text_goes_to_the_copy(free_answer):
    # Text after the JSON may revise it
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (None, False)


@pytest.mark.parametrize("free_answer, expected", [
    ('The set {1, 2 is not closed, and } stray.\n{"answer":"a } b { c ``` d"}', "a } b { c ``` d"),
    ('{"answer":"ends with a brace }"}', "ends with a brace }"),
    ('{"answer":"a {} b"}', "a {} b"),                            # an object inside a string
    ('Prose.\n```json\n{"answer":"```json\\n{\\"inner\\": 1}\\n```"}\n```', '```json\n{"inner": 1}\n```'),
    # SQL with quoted names keeps its escapes
    ('{"answer":"SELECT \\"School Name\\" FROM frpm"}', 'SELECT "School Name" FROM frpm'),
])
def test_braces_fences_and_escapes_inside_strings(free_answer, expected):
    assert parse_stated_answer(free_answer, True, AnswerSchema) == (AnswerSchema(answer=expected), False)


def test_an_unfinished_answer_has_no_stated_answer():
    # A budget cut, and a forced closure, where no answer was stated
    assert parse_stated_answer('{"answer":"y"}', False, AnswerSchema) == (None, False)
    assert parse_stated_answer(None, True, AnswerSchema) == (None, False)


@pytest.mark.parametrize("final_json, constraint", [
    ('{"count":"3"}', _Count),                                    # a type that only coercion would fit
    ('{"answer":"y","note":"z"}', AnswerSchema),                       # a field outside the schema
    ('{"answer":"y","answer":"z"}', AnswerSchema),                     # a repeated key; a parser keeps the last
    ('{"ids":[true]}', _Ids),                                     # true is not the integer 1
    ('{"ids":[1.0]}', _Ids),                                      # nor is 1.0
    ('{"sql":"SELECT 1"}', _NullableAction),                      # a left-out field that may hold text
    ('{"system_question":null,"system_feedback":null}', SystemAction),  # a left-out action
])
def test_a_final_json_that_fails_the_strict_check_goes_to_the_copy(final_json, constraint):
    # The stated answer is checked no more loosely than the copy's grammar would write it
    assert parse_stated_answer("Thinking it through.\n" + final_json, True, constraint) == (None, False)


@pytest.mark.parametrize("free_answer, constraint, expected", [
    ('I will write the SQL.\n{"system_sql":"SELECT 1"}', SystemAction,
     SQLAction(system_question=None, system_sql="SELECT 1", system_feedback=None)),
    ('The schema has no such column.\n```json\n{"system_feedback":"No column holds it."}\n```', SystemFinalAction,
     FinalFeedbackAction(system_sql=None, system_feedback="No column holds it.")),
])
def test_a_left_out_field_that_allows_only_null_counts_as_null(free_answer, constraint, expected):
    # Some tested systems state only the field of the action that they take
    response, filled = parse_stated_answer(free_answer, True, constraint)
    assert response is not None and response.root == expected and filled is True


def test_a_stated_action_without_visible_text_goes_to_the_copy():
    """The tested systems' copy grammar requires a visible character in the action; a stated answer keeps the
    same rule, so an empty or blank action goes to the copy instead of becoming a failed turn."""
    from pydantic import BaseModel
    from agents.prompts.system_response_prompt import SystemAction

    for blank in ('""', '" "', '"\\n\\t"'):
        answer = f'{{"system_question": null, "system_sql": {blank}, "system_feedback": null}}'
        assert parse_stated_answer(answer, True, SystemAction) == (None, False)
    response, _ = parse_stated_answer('{"system_question": null, "system_sql": "SELECT 1", "system_feedback": null}',
                                      True, SystemAction)
    assert response is not None and response.root.system_sql == "SELECT 1"

    class Note(BaseModel):
        text: str
    # A format without a copy grammar has no such rule: an empty text stays a stated answer
    response, _ = parse_stated_answer('{"text": ""}', True, Note)
    assert response is not None and response.text == ""
