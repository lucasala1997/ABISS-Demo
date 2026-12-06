"""Tests that every response schema lets the copy into the JSON format write JSON escapes.

xgrammar 0.2.8, which vLLM 0.32.0 pins, compiles a JSON string with a minimum
length, a maximum length or a pattern without any escape sequence. A copy under such a schema
cannot write a quote, a line break or a backslash, so it rewrites SQL with quoted
identifiers or replaces it by another query. The first tests check every response model that
the pipelines send to the copy, found in every prompt module, so that a new schema is
checked too. The last test compiles every one of them as vLLM does, where
xgrammar is installed, and checks that its grammar accepts text with escapes.
"""
import importlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from agents.prompts.system_category_prompt import get_category_classification_response_model
from categories import get_all_categories
from users.prompts.user_label_prompt import UserClassifySolvable, node_restricted_constraint

CODE_ROOT = Path(__file__).resolve().parents[1]


def _prompt_modules() -> list[str]:
    """Return the modules that define the prompts and response models: every module of a prompts package, and *_prompts.py."""
    paths = sorted(CODE_ROOT.glob("*/prompts/*.py")) + sorted(CODE_ROOT.glob("*/*_prompts.py"))
    return [".".join(path.relative_to(CODE_ROOT).with_suffix("").parts) for path in paths if path.name != "__init__.py"]


def _response_models() -> list[type[BaseModel]]:
    """Return every response model that the prompt modules define, and those that the categories and the two factories build."""
    models: list[type[BaseModel]] = []
    for name in _prompt_modules():
        module = importlib.import_module(name)
        models.extend(obj for obj in vars(module).values()
                      if inspect.isclass(obj) and issubclass(obj, BaseModel) and obj.__module__ == name)
    # The question writers' models are nested in the categories, which give them through get_output()
    models.extend(category.get_output() for category in get_all_categories())
    models.append(get_category_classification_response_model(get_all_categories()))
    models.extend(node_restricted_constraint(UserClassifySolvable, ids) for ids in ((1, 2, 3), (5,), ()))
    return models


# String keywords that xgrammar 0.2.8 compiles without JSON escapes
RESTRICTING_KEYWORDS: frozenset[str] = frozenset({"minLength", "maxLength", "pattern", "format"})


def _restricted_strings(schema: Any, path: str = "") -> list[str]:
    """Return the paths of the string schemas that carry a restricting keyword."""
    found: list[str] = []
    if isinstance(schema, dict):
        types = schema.get("type")
        is_string = types == "string" or (isinstance(types, list) and "string" in types)
        if is_string and RESTRICTING_KEYWORDS & schema.keys():
            found.append(f"{path or '/'}: {sorted(RESTRICTING_KEYWORDS & schema.keys())}")
        for key, value in schema.items():
            found.extend(_restricted_strings(value, f"{path}/{key}"))
    elif isinstance(schema, list):
        for position, value in enumerate(schema):
            found.extend(_restricted_strings(value, f"{path}/{position}"))
    return found


def test_the_search_finds_the_response_models_of_every_step():
    names = {model.__name__ for model in _response_models()}
    # The tested systems, the simulated user, the graders, the SQL writer and the validators
    assert {"SystemAction", "SystemFinalAction", "CategoryClassificationResponse", "UserAnswerModel",
            "UserClassifySolvableRequest", "FeedbackEvaluationResponse",
            "SQLGenerationResponse", "GTSatisfactionResponse", "StyleConformanceResponse"} <= names


def test_no_copy_schema_restricts_a_string():
    restricted = {model.__name__: _restricted_strings(model.model_json_schema()) for model in _response_models()}
    assert {name: paths for name, paths in restricted.items() if paths} == {}, (
        "These response models restrict a string with minLength, maxLength, pattern or format, so the copy "
        "could not write JSON escapes in it: remove the restriction and check the value after parsing instead.")


# Text with a quote, a line break and a backslash, which a JSON string must escape
ESCAPED_TEXT = 'Do you mean "School Name"?\nUse C:\\data.'


def _instances(schema: dict, defs: dict) -> list[Any]:
    """Return one valid value of a JSON schema per union branch, with ESCAPED_TEXT in every string.

    It covers the keywords of the pipelines' schemas: $ref, anyOf, enum, const, objects of
    required and optional properties, arrays, strings, numbers, booleans and null.
    """
    if "$ref" in schema:
        return _instances(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return [value for branch in schema["anyOf"] for value in _instances(branch, defs)]
    if "const" in schema:
        return [schema["const"]]
    if "enum" in schema:
        return [schema["enum"][0]]
    kind = schema.get("type")
    if kind == "object":
        # Every property, written in the schema's order, with its first value; a nullable
        # property takes its non-null value, so that its string is tested too
        obj = {}
        for name, prop in schema.get("properties", {}).items():
            values = _instances(prop, defs)
            obj[name] = next((v for v in values if v is not None), values[0])
        return [obj]
    if kind == "array":
        return [[] if schema.get("maxItems") == 0 else [_instances(schema["items"], defs)[0]]]
    return [{"string": ESCAPED_TEXT, "integer": 1, "number": 0.5, "boolean": True, "null": None}[kind]]


def _has_free_text(schema: Any) -> bool:
    """Tell whether a schema holds a string that is not an enum or a constant."""
    if isinstance(schema, dict):
        kind = schema.get("type")
        if (kind == "string" or (isinstance(kind, list) and "string" in kind)) and not {"enum", "const"} & schema.keys():
            return True
        return any(_has_free_text(value) for value in schema.values())
    if isinstance(schema, list):
        return any(_has_free_text(value) for value in schema)
    return False


@pytest.mark.parametrize("constraint", _response_models(), ids=lambda model: model.__name__)
def test_every_copy_grammar_accepts_json_escapes(constraint):
    schema = constraint.model_json_schema()
    texts = [json.dumps(instance, separators=(",", ":")) for instance in _instances(schema, schema.get("$defs", {}))]
    # The grammar check below says something only if the instances hold the escapes
    if _has_free_text(schema):
        assert any(json.dumps(ESCAPED_TEXT)[1:-1] in text for text in texts), texts

    xgr = pytest.importorskip("xgrammar")
    # The vocabulary does not matter for accepting a whole string
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo(["a", "b"]))
    # As vLLM 0.32.0 compiles a JSON schema under disable_any_whitespace (backend_xgrammar.py)
    grammar = compiler.compile_json_schema(json.dumps(schema), any_whitespace=False, separators=(",", ":"))
    for text in texts:
        assert xgr.GrammarMatcher(grammar).accept_string(text), text


@pytest.mark.parametrize("constraint_name", ["SystemAction", "SystemFinalAction"])
def test_system_copy_grammar_keeps_escapes_and_refuses_an_empty_action(constraint_name):
    """The systems' vLLM copy uses COPY_GRAMMAR, which writes the same compact JSON
    as the schema, keeps every JSON escape, and refuses an action without a visible character."""
    from agents.prompts import system_response_prompt
    constraint = getattr(system_response_prompt, constraint_name)
    schema = constraint.model_json_schema()
    texts = [json.dumps(instance, separators=(",", ":")) for instance in _instances(schema, schema.get("$defs", {}))]
    assert any(json.dumps(ESCAPED_TEXT)[1:-1] in text for text in texts), texts

    xgr = pytest.importorskip("xgrammar")
    grammar = xgr.GrammarCompiler(xgr.TokenizerInfo(["a", "b"])).compile_grammar(constraint.COPY_GRAMMAR)
    for text in texts:
        assert xgr.GrammarMatcher(grammar).accept_string(text), text
    def sql_action(text: str) -> str:
        prefix = "" if constraint_name == "SystemFinalAction" else '"system_question":null,'
        return "{" + prefix + '"system_sql":' + text + ',"system_feedback":null}'

    # Blanks before the first visible character are allowed
    assert xgr.GrammarMatcher(grammar).accept_string(sql_action('" \\n SELECT 1"'))
    for empty in ('""', '" "', '"\\n"', '" \\t\\n "'):
        assert not xgr.GrammarMatcher(grammar).accept_string(sql_action(empty)), sql_action(empty)


def test_label_node_list_holds_at_most_one_item_per_node():
    """The council's label copy may name at most as many nodes as the request has, so
    a copy that cannot write the ID it means closes the list instead of repeating an allowed ID until its limit."""
    constraint = node_restricted_constraint(UserClassifySolvable, (3, 20, 21))
    node_ids = constraint.model_json_schema()["properties"]["node_ids"]
    assert node_ids["maxItems"] == 3 and node_ids["items"]["enum"] == [3, 20, 21]

    xgr = pytest.importorskip("xgrammar")
    grammar = xgr.GrammarCompiler(xgr.TokenizerInfo(["a", "b"])).compile_json_schema(
        json.dumps(constraint.model_json_schema()), any_whitespace=False, separators=(",", ":"))

    def accepted(ids: str) -> bool:
        return xgr.GrammarMatcher(grammar).accept_string('{"relevancy":"Technical","node_ids":' + ids + "}")

    assert accepted("[20,20,20]") and accepted("[3,20,21]") and accepted("[]")
    assert not accepted("[20,20,20,20]") and not accepted("[20,28]")
