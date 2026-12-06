"""Tests of the tested systems' backends for OpenAI's Responses API and Anthropic's Messages API.

A small HTTP server on this machine plays each provider: each test scripts its replies, in the
shape of the provider's documentation (tests/helpers/api_server.py), and reads the requests it
received. The backends send their requests through the providers' SDKs, whose base_url points
at that server, so the tests exercise the SDKs' own request path, headers, retries and time
limits. A test that needs an SDK skips when it is not installed (requirements-api.txt).

The tests check that every answer takes one request with the output constrained to the
format, the payloads and headers, the reasoning settings and the warnings about answers
without reasoning, the failed answers (refusal, budget cut, a JSON that breaks the one-action
rule), the schema that both providers receive, the errors that stop a run, the records, the
sampling values, the backend options, the SDKs' retries and time limits, and that the API key
reaches only its header: no other credential of the environment, no record, no log and no
error message.
"""
import argparse
import json
import logging
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import typing

import pytest

from agents.prompts.system_category_prompt import get_category_classification_response_model
from agents.prompts.system_response_prompt import SystemAction, SystemFinalAction, get_system_response_prompt
from agents.system_llm import SystemLLM
from categories import LexicalVaguenessCategory, get_all_categories
from dataset_dataclasses.benchmark import CategoryUse, Conversation
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle
from models.api_backends import (
    DEFAULT_BASE_URLS,
    add_api_arguments,
    api_config_from_arguments,
    api_run_settings,
    check_api_arguments,
    provider_sampling_record,
    reasoning_config_from_arguments,
)
from models.api_transport import APIConfig, provider_schema
from utils.run_config import command_line_options
from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR
import models.model_provider_api as provider_api
from models.model_provider_api import (
    ANTHROPIC_API_VERSION,
    REASONING_EFFORTS,
    ModelAnthropicMessages,
    ModelOpenAIResponses,
    ReasoningConfig,
    load_sdk,
)
from tests.helpers.api_server import ChatServer, ask_model, anthropic_message, openai_response, provider_sdk_or_skip
from tests.helpers.api_server import serve  # noqa: F401
from tests.helpers.benchmark import DummyDBDataset

KEY = "sk-test-SECRET-987654"
SQL_ANSWER = '{"system_question": null, "system_sql": "SELECT 1", "system_feedback": null}'
PROVIDERS = ["openai", "anthropic"]
_CLASSES = {"openai": ModelOpenAIResponses, "anthropic": ModelAnthropicMessages}
_MODEL_IDS = {"openai": "gpt-5.1", "anthropic": "claude-opus-5-5"}
REQUIREMENTS_API = Path(__file__).resolve().parents[1] / "requirements-api.txt"


def _root(provider: str, server: ChatServer) -> str:
    """The API root that each SDK takes: the anthropic SDK appends /v1/messages itself."""
    return server.url if provider == "openai" else server.root


def _model(provider: str, server: ChatServer, monkeypatch, reasoning: ReasoningConfig = ReasoningConfig(),
           max_retries: int = 3, timeout: float = 600.0, **sampling):
    provider_sdk_or_skip(provider)
    monkeypatch.setenv("TEST_PROVIDER_KEY", KEY)
    api = APIConfig(base_url=_root(provider, server), api_key_env="TEST_PROVIDER_KEY", max_retries=max_retries,
                    timeout_seconds=timeout)
    return _CLASSES[provider](_MODEL_IDS[provider], api=api, sampling_kwargs={**sampling, "max_tokens": 8192},
                              reasoning=reasoning)


def _reply(provider: str, text: str | None, **options) -> dict:
    return openai_response(text, **options) if provider == "openai" else anthropic_message(text, **options)


def _lower(headers: dict) -> dict:
    return {name.lower(): value for name, value in headers.items()}


@pytest.fixture
def logs(tmp_path, monkeypatch):
    usage, trace = tmp_path / "usage.jsonl", tmp_path / "trace.jsonl"
    monkeypatch.setenv(USAGE_LOG_ENV_VAR, str(usage))
    monkeypatch.setenv(TRACE_LOG_ENV_VAR, str(trace))
    return usage, trace


def _lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_openai_answers_in_one_request_under_the_formats_strict_schema(serve, monkeypatch, logs):
    server = serve(lambda payload: (200, openai_response(SQL_ANSWER)))
    sdk = provider_sdk_or_skip("openai")
    [answer] = ask_model(_model("openai", server, monkeypatch))
    assert answer.status == "stated" and answer.response.root.system_sql == "SELECT 1"
    assert answer.free_answer == SQL_ANSWER and not answer.forced_closure and answer.copy_text is None
    assert (answer.tokens.free_input_tokens, answer.tokens.free_cached_input_tokens, answer.tokens.free_output_tokens,
            answer.tokens.free_reasoning_tokens, answer.tokens.copy_input_tokens) == (100, 60, 70, 40, 0)
    [request] = server.requests
    assert server.paths == ["/v1/responses"]
    assert request == {"model": "gpt-5.1", "input": [{"role": "user", "content": "the prompt"}],
                       "max_output_tokens": 8192, "store": False,
                       # One explicit effort for every API system, medium unless one is set
                       "reasoning": {"effort": "medium", "summary": "auto"},
                       "text": {"format": {"type": "json_schema", "name": "SystemAction",
                                           "schema": provider_schema(SystemAction), "strict": True}}}
    assert _lower(server.headers[0])["authorization"] == f"Bearer {KEY}"
    [line] = _lines(logs[1])
    assert line["trace_id"] == answer.trace_id and line["backend"] == "openai"
    assert (line["free_reasoning"], line["free_finish_reason"], line["copy_status"], line["seed"]) == \
        ("I compare the columns.", "stop", "stated", None)
    [connect] = [record for record in _lines(logs[0]) if record["event"] == "connect"]
    assert (connect["sdk"], connect["api_version"], connect["reasoning_effort"]) == \
        (f"openai {sdk.__version__}", None, "medium")
    [record] = [record for record in _lines(logs[0]) if record["event"] == "generate"]
    assert (record["call"], record["requests"], record["reasoning_tokens"], record["stated_answers"]) == \
        ("structured", 1, 40, 1)


def test_anthropic_answers_in_one_request_under_the_formats_schema(serve, monkeypatch, logs):
    server = serve(lambda payload: (200, anthropic_message(SQL_ANSWER)))
    [answer] = ask_model(_model("anthropic", server, monkeypatch), constraint=SystemAction)
    assert answer.status == "stated" and answer.response.root.system_sql == "SELECT 1"
    # input_tokens counts only the uncached tokens, so the prompt is 70 + 0 + 30; the
    # reasoning tokens are the usage's thinking_tokens
    assert (answer.tokens.free_input_tokens, answer.tokens.free_cached_input_tokens, answer.tokens.free_output_tokens,
            answer.tokens.free_reasoning_tokens) == (100, 30, 90, 50)
    [request] = server.requests
    assert server.paths == ["/v1/messages"]
    assert request == {"model": "claude-opus-5-5", "max_tokens": 8192,
                       "messages": [{"role": "user", "content": "the prompt"}],
                       "thinking": {"type": "adaptive", "display": "summarized"},
                       "output_config": {"format": {"type": "json_schema", "schema": provider_schema(SystemAction)},
                                         "effort": "medium"}}
    headers = _lower(server.headers[0])
    # The anthropic SDK sends the key as a bearer token and API version 2026-10-21
    assert headers["authorization"] == f"Bearer {KEY}" and "x-api-key" not in headers
    assert headers["anthropic-version"] == ANTHROPIC_API_VERSION == "2026-10-21"
    # No fallback model is asked for: no beta header and no fallbacks field
    assert "anthropic-beta" not in headers and "fallbacks" not in request
    [line] = _lines(logs[1])
    assert (line["free_reasoning"], line["provider_stop_reason"], line["reasoned"]) == \
        ("I compare the columns.", "end_turn", True)
    [connect] = [record for record in _lines(logs[0]) if record["event"] == "connect"]
    assert (connect["api_version"], connect["reasoning_effort"]) == ("2026-10-21", "medium")


@pytest.mark.parametrize("provider, reasoning, expected", [
    ("openai", ReasoningConfig(effort="high", summary=False), {"reasoning": {"effort": "high"}}),
    ("openai", ReasoningConfig(enabled=False), {}),
    ("anthropic", ReasoningConfig(effort="max"), {"thinking": {"type": "adaptive", "display": "summarized"},
                                                  "effort": "max"}),
    ("openai", ReasoningConfig(summary=False), {"reasoning": {"effort": "medium"}}),
    ("anthropic", ReasoningConfig(summary=False), {"thinking": {"type": "adaptive"}, "effort": "medium"}),
    ("anthropic", ReasoningConfig(enabled=False), {"thinking": {"type": "disabled"}}),
], ids=["openai-effort", "openai-off", "anthropic-effort", "openai-no-summary", "anthropic-no-summary",
        "anthropic-off"])
def test_the_reasoning_settings_reach_the_request(serve, monkeypatch, caplog, provider, reasoning, expected):
    server = serve(lambda payload: (200, _reply(provider, SQL_ANSWER)))
    with caplog.at_level(logging.WARNING, logger="models.model_provider_api"):
        ask_model(_model(provider, server, monkeypatch, reasoning=reasoning))
    [request] = server.requests
    if provider == "openai":
        assert request.get("reasoning") == expected.get("reasoning")
    else:
        assert request["thinking"] == expected["thinking"]
        assert request["output_config"].get("effort") == expected.get("effort")
    # A model run without reasoning answers with the JSON alone, and the run says so
    assert ("runs without reasoning" in caplog.text) == (not reasoning.enabled)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_an_answer_without_reasoning_is_reported(serve, monkeypatch, caplog, logs, provider):
    """Reasoning is asked for, but the model answers without it: a warning and a count in the usage log."""
    bare = openai_response(SQL_ANSWER, summary=None, reasoning_tokens=0) if provider == "openai" else \
        anthropic_message(SQL_ANSWER, thinking=None, thinking_tokens=0)
    server = serve(lambda payload: (200, bare))
    with caplog.at_level(logging.WARNING, logger="models.model_provider_api"):
        [answer] = ask_model(_model(provider, server, monkeypatch))
    assert answer.status == "stated"
    assert "1 of 1 answers" in caplog.text and "show no reasoning" in caplog.text
    [record] = [record for record in _lines(logs[0]) if record["event"] == "generate"]
    assert record["unreasoned_answers"] == 1


@pytest.mark.parametrize("provider, reply, free_answer", [
    ("openai", openai_response(None, refusal="I can't help with that."), "I can't help with that."),
    ("anthropic", anthropic_message(None, stop_reason="refusal", thinking=None,
                                    stop_details={"type": "refusal", "category": "cyber", "explanation": None}),
     "refusal (cyber)"),
], ids=PROVIDERS)
def test_a_refusal_is_a_failed_answer_without_a_retry(serve, monkeypatch, logs, provider, reply, free_answer):
    server = serve(lambda payload: (200, reply))
    [answer] = ask_model(_model(provider, server, monkeypatch))
    assert answer.status == "copy_failed" and answer.response is None and answer.free_answer == free_answer
    assert len(server.requests) == 1
    [line] = _lines(logs[1])
    assert line["free_finish_reason"] == "refusal" and line["free_refusal"] == free_answer
    if provider == "anthropic":
        # The SDK's stop details reach the trace line as the JSON they came from
        assert line["provider_stop_details"] == {"type": "refusal", "category": "cyber", "explanation": None}


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("visible", [None, '{"system_question": null, "system_sql": "SELECT'],
                         ids=["only-reasoning", "cut-json"])
def test_a_budget_cut_is_a_failed_answer(serve, monkeypatch, logs, provider, visible):
    reply = openai_response(visible, status="incomplete", reason="max_output_tokens") if provider == "openai" else \
        anthropic_message(visible, stop_reason="max_tokens")
    server = serve(lambda payload: (200, reply))
    [answer] = ask_model(_model(provider, server, monkeypatch))
    assert answer.status == "copy_failed" and answer.response is None
    # The budget ended before any visible text only when the output is all hidden reasoning
    assert answer.forced_closure is (visible is None) and answer.free_answer == visible
    assert len(server.requests) == 1
    # The answer keeps the finish reason of its trace line
    assert _lines(logs[1])[0]["free_finish_reason"] == answer.finish_reason == "length"


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("text", ['{"system_question": null, "system_sql": "SELECT 1", "system_feedback": "No."}',
                                  '{"system_question": null, "system_sql": null, "system_feedback": null}'],
                         ids=["two-actions", "no-action"])
def test_a_json_that_fits_the_schema_but_not_the_one_action_rule_fails(serve, monkeypatch, provider, text):
    """The provider's schema is one object whose fields may each be null, so the stated-answer rule checks the format."""
    server = serve(lambda payload: (200, _reply(provider, text)))
    [answer] = ask_model(_model(provider, server, monkeypatch))
    assert answer.status == "copy_failed" and answer.response is None and answer.free_answer == text


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from _objects(item)


def test_the_provider_schema_suits_both_apis():
    """An object at the root, every property required, no other property, and no annotation or unsupported keyword."""
    classification = get_category_classification_response_model(get_all_categories())
    for constraint in (SystemAction, SystemFinalAction, classification):
        schema = provider_schema(constraint)
        assert schema["type"] == "object" and "anyOf" not in schema
        for obj in _objects(schema):
            assert obj["additionalProperties"] is False and obj["required"] == list(obj["properties"])
        text = json.dumps(schema)
        for keyword in ('"title"', '"description"', '"default"', '"minLength"'):
            assert keyword not in text
    # The union of actions becomes the template's object: each field text or null, in the template's order
    either = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert provider_schema(SystemAction)["properties"] == {
        "system_question": either, "system_sql": either, "system_feedback": either}
    assert list(provider_schema(SystemFinalAction)["properties"]) == ["system_sql", "system_feedback"]
    assert provider_schema(classification)["properties"]["category"]["enum"] == \
        classification.model_json_schema()["properties"]["category"]["enum"]


def test_the_provider_schema_drops_what_anthropic_refuses_and_keeps_a_field_named_like_a_keyword():
    from typing import Annotated

    from pydantic import BaseModel, Field, RootModel

    class Inner(BaseModel):
        minimum: Annotated[int, Field(ge=0, description="a count")]

    class First(BaseModel):
        text: Annotated[str, Field(min_length=1)]
        inner: Inner

    class Second(BaseModel):
        text: None

    class Either(RootModel[First | Second]):
        """A docstring that must not reach a model."""

    schema = provider_schema(Either)
    text = json.dumps(schema)
    assert "minLength" not in text and '"minimum": {"type"' in text and "docstring" not in text
    # "inner" is missing from Second, so it may be null; its object keeps its own definition
    assert schema["properties"]["inner"] == {"anyOf": [{"$ref": "#/$defs/Inner"}, {"type": "null"}]}
    assert schema["$defs"]["Inner"] == {"properties": {"minimum": {"type": "integer"}}, "required": ["minimum"],
                                        "type": "object", "additionalProperties": False}


@pytest.mark.parametrize("provider, busy", [("openai", 429), ("anthropic", 529)], ids=PROVIDERS)
def test_a_busy_provider_is_retried(serve, monkeypatch, provider, busy):
    calls = []

    def flaky(payload):
        calls.append(1)
        return (busy, {"error": "busy"}) if len(calls) < 2 else (200, _reply(provider, SQL_ANSWER))
    server = serve(flaky)
    [answer] = ask_model(_model(provider, server, monkeypatch))
    assert answer.status == "stated" and len(server.requests) == 2
    # The SDK numbers its retries in a header of its own
    assert [_lower(headers).get("x-stainless-retry-count") for headers in server.headers] == ["0", "1"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_sdk_retries_a_server_error_as_often_as_api_max_retries_says(serve, monkeypatch, provider):
    """--api_max_retries 4, not the SDK's default of 2: five requests, then the run stops without the key."""
    server = serve(lambda payload: (503, {"error": f"overloaded, key {KEY}"}))
    with pytest.raises(RuntimeError, match=r"failed after the SDK's retries \(at most 5 tries\); the last error was HTTP 503") as raised:
        ask_model(_model(provider, server, monkeypatch, max_retries=4))
    assert len(server.requests) == 5 and KEY not in str(raised.value)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_request_that_outlasts_api_timeout_is_retried_and_then_stops_the_run(serve, monkeypatch, provider):
    """--api_timeout reaches the SDK: a reply slower than the limit is a timeout, which the SDK retries."""
    import time

    def slow(payload):
        time.sleep(0.2)
        return 200, _reply(provider, SQL_ANSWER)
    server = serve(slow)
    with pytest.raises(RuntimeError, match=r"failed after the SDK's retries \(at most 2 tries\); the last error was APITimeoutError"):
        ask_model(_model(provider, server, monkeypatch, max_retries=1, timeout=0.1))
    assert len(server.requests) == 2


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("status, body, error, message", [
    (400, {"type": "error", "error": {"type": "invalid_request_error",
                                      "message": "prompt is too long: 250000 tokens > 200000 maximum"}},
     ValueError, "does not fit its context"),
    (400, {"type": "error", "error": {"type": "invalid_request_error",
                                      "message": "effort 'max' is not supported by this model"}},
     RuntimeError, "refused a request .* effort 'medium'"),
    (401, {"error": f"invalid x-api-key {KEY}"}, RuntimeError, "refused a request"),
], ids=["context-length", "bad-request", "unauthorized"])
def test_a_refused_request_stops_the_run_without_the_key(serve, monkeypatch, provider, status, body, error, message):
    server = serve(lambda payload: (status, body))
    with pytest.raises(error, match=message) as raised:
        ask_model(_model(provider, server, monkeypatch))
    # A refused request is not retried, and the key that the reply echoes is replaced
    assert KEY not in str(raised.value) and len(server.requests) == 1
    assert raised.value.__suppress_context__


def test_an_answer_that_reaches_the_context_window_stops_the_run(serve, monkeypatch):
    """Anthropic's stop at the end of the context window: the prompt and the budget do not fit, which vLLM refuses before sending."""
    server = serve(lambda payload: (200, anthropic_message('{"system_sql": "SEL', stop_reason="model_context_window_exceeded")))
    with pytest.raises(ValueError, match="never skipped or retried"):
        ask_model(_model("anthropic", server, monkeypatch))
    assert len(server.requests) == 1


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_key_reaches_no_record_and_no_log(serve, monkeypatch, logs, caplog, provider):
    """Every logger at DEBUG, the SDK's and the HTTP library's included: the key is only in its header."""
    server = serve(lambda payload: (200, _reply(provider, SQL_ANSWER)))
    with caplog.at_level(logging.DEBUG):
        answers = ask_model(_model(provider, server, monkeypatch), prompts=["first", "second"])
    usage, trace = logs
    assert [line["trace_id"] for line in _lines(trace)] == [answer.trace_id for answer in answers]
    assert caplog.records, "The SDK logged nothing at DEBUG, so the log check checks nothing."
    for text in (usage.read_text(), trace.read_text(), repr(answers), caplog.text):
        assert KEY not in text
    assert all(_lower(headers)["authorization"] == f"Bearer {KEY}" for headers in server.headers)


# Every other credential and address that each SDK would read from the environment when it is
# not given one: none of them may reach a request
_OTHER_CREDENTIALS = {
    "openai": {"OPENAI_API_KEY": "sk-other-openai", "OPENAI_ADMIN_KEY": "sk-other-admin",
               "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"},
    "anthropic": {"ANTHROPIC_API_KEY": "sk-other-anthropic", "ANTHROPIC_AUTH_TOKEN": "sk-other-token",
                  "ANTHROPIC_PROFILE": "other", "ANTHROPIC_BASE_URL": "http://127.0.0.1:9"},
}


@pytest.mark.parametrize("provider", PROVIDERS)
def test_each_client_gets_the_key_and_settings_explicitly_and_reads_no_other_credential(serve, monkeypatch, provider):
    server = serve(lambda payload: (200, _reply(provider, SQL_ANSWER)))
    for name, value in _OTHER_CREDENTIALS[provider].items():
        monkeypatch.setenv(name, value)
    model = _model(provider, server, monkeypatch, max_retries=5, timeout=42.0)
    model.init()
    try:
        client = model.client
        assert (client.api_key, client.max_retries, client.timeout) == (KEY, 5, 42.0)
        assert str(client.base_url).rstrip("/") == _root(provider, server)
        model.answer_batch(["the prompt"], [SystemAction])
    finally:
        model.close()
    # The request reached the configured server, with the key of --api_key_env and no other
    [headers] = [_lower(headers) for headers in server.headers]
    assert headers["authorization"] == f"Bearer {KEY}" and "x-api-key" not in headers
    assert not any(value in json.dumps(headers) for value in _OTHER_CREDENTIALS[provider].values())
    assert model.client is None


@pytest.mark.parametrize("provider, variable", [
    ("openai", "OPENAI_CUSTOM_HEADERS"), ("openai", "OPENAI_ORG_ID"), ("openai", "OPENAI_PROJECT_ID"),
    ("anthropic", "ANTHROPIC_CUSTOM_HEADERS"),
])
def test_a_variable_that_the_sdk_would_add_as_a_header_stops_the_run_before_any_request(serve, monkeypatch, provider,
                                                                                        variable):
    server = serve(lambda payload: (200, _reply(provider, SQL_ANSWER)))
    monkeypatch.setenv(variable, "Authorization: Bearer sk-other" if variable.endswith("HEADERS") else "org-other")
    with pytest.raises(ValueError, match=f"Unset {variable}"):
        ask_model(_model(provider, server, monkeypatch))
    assert server.requests == []


def test_a_missing_or_old_sdk_stops_the_run_before_any_model_loads(monkeypatch):
    """No SDK needed: a missing package and an anthropic release before 2.0.0 are refused with what to install."""
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(ValueError, match="needs the 'openai' package.*requirements-api.txt"):
        load_sdk("openai")
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(__version__="0.96.0"))
    with pytest.raises(ValueError, match="anthropic 2.0.0 or later, which sends API version 2026-10-21; "
                                         "anthropic 0.96.0 is installed"):
        load_sdk("anthropic")
    # The model's constructor imports the SDK, so a run stops before its first model loads
    with pytest.raises(ValueError, match="anthropic 2.0.0 or later"):
        ModelAnthropicMessages("claude-opus-5-5", api=APIConfig(base_url="https://api.anthropic.com",
                                                                api_key_env="TEST_PROVIDER_KEY"),
                               sampling_kwargs={"max_tokens": 8192})


def test_an_anthropic_client_that_sends_another_api_version_is_refused(serve, monkeypatch):
    server = serve(lambda payload: (200, anthropic_message(SQL_ANSWER)))
    model = _model("anthropic", server, monkeypatch)
    monkeypatch.setattr(provider_api, "ANTHROPIC_API_VERSION", "2099-01-01")
    with pytest.raises(ValueError, match="sends API version 2026-10-21, but the backend is written for 2099-01-01"):
        model.init()
    assert server.requests == [] and model.client is None


def _pinned(package: str) -> str:
    match = re.search(rf"^{package}==(\S+)", REQUIREMENTS_API.read_text(), re.MULTILINE)
    assert match, f"requirements-api.txt pins no {package} release."
    return match.group(1)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_effort_levels_are_those_of_the_pinned_sdk(provider):
    """Each provider's list of levels, which the options check before any model loads, is its SDK's own."""
    sdk = provider_sdk_or_skip(provider)
    if sdk.__version__ != _pinned(provider):
        pytest.skip(f"the levels follow {provider} {_pinned(provider)} of requirements-api.txt; "
                    f"{sdk.__version__} is installed")
    if provider == "openai":
        from openai.types.shared.reasoning_effort import ReasoningEffort
        annotation = ReasoningEffort
    else:
        from anthropic.types import OutputConfigParam
        annotation = typing.get_type_hints(OutputConfigParam)["effort"]
    [literal] = [arg for arg in typing.get_args(annotation) if typing.get_origin(arg) is typing.Literal]
    assert REASONING_EFFORTS[provider] == typing.get_args(literal)
    assert "medium" in REASONING_EFFORTS[provider]


def test_the_sampling_values_follow_what_each_provider_takes(serve, monkeypatch):
    """A provider's model samples with its provider's defaults, or with the values of its entry that the provider takes."""
    assert provider_sampling_record("anthropic", "claude-opus-5-5", {}, 8192) == {
        "model": "claude-opus-5-5", "source": "provider defaults", "overrides": None,
        "resolved": {"max_tokens": 8192}}
    with pytest.raises(ValueError, match="temperature"):
        provider_sampling_record("anthropic", "claude-opus-5-5", {"claude-opus-5-5": {"temperature": 1.0}}, 8192)
    with pytest.raises(ValueError, match="top_k"):
        provider_sampling_record("openai", "gpt-4.1", {"gpt-4.1": {"temperature": 0.7, "top_k": 20}}, 8192)
    record = provider_sampling_record("openai", "gpt-4.1", {"gpt-4.1": {"temperature": 0.7}}, 8192)
    assert record["source"] == "provider defaults and overrides file"
    server = serve(lambda payload: (200, openai_response(SQL_ANSWER)))
    ask_model(_model("openai", server, monkeypatch, reasoning=ReasoningConfig(enabled=False), temperature=0.7))
    assert server.requests[0]["temperature"] == 0.7 and "seed" not in server.requests[0]
    with pytest.raises(ValueError, match="top_p"):
        _model("anthropic", server, monkeypatch, top_p=0.9)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_systemllm_sends_the_papers_prompt_unchanged_to_each_provider(serve, monkeypatch, provider):
    server = serve(lambda payload: (200, _reply(provider, SQL_ANSWER)))
    system = SystemLLM("served", model=_model(provider, server, monkeypatch), db=DummyDBDataset(),  # type: ignore[arg-type]
                       categories=get_all_categories(), max_steps=3)
    question = Question(db_id="shop", question="Which items are expensive?", evidence="Prices are in euros.",
                        sql="SELECT 1", category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                        question_difficulty=QuestionDifficulty.SIMPLE)
    conversation = Conversation(question=question, category_use=CategoryUse.GROUND_TRUTH, interactions=[])
    [response] = system.get_system_response([conversation], [question.category], [0])
    expected, _ = get_system_response_prompt(DummyDBDataset(), conversation, question.category, 0, 3,  # type: ignore[arg-type]
                                             categories=get_all_categories())
    messages = server.requests[0]["input" if provider == "openai" else "messages"]
    assert messages == [{"role": "user", "content": expected}]
    assert response.system_sql == "SELECT 1" and system.last_response_records[0]["status"] == "stated"
    assert system.last_response_records[0]["tokens"]["free_reasoning_tokens"] == (40 if provider == "openai" else 50)
    assert system.last_response_records[0]["finish_reason"] == "stop"


def _parsed(argv: list[str], monkeypatch) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    monkeypatch.setenv("TEST_PROVIDER_KEY", KEY)
    parser = argparse.ArgumentParser()
    add_api_arguments(parser)
    args = parser.parse_args(argv)
    check_api_arguments(parser, args, command_line_options(parser, argv))
    return parser, args


@pytest.mark.parametrize("argv, message", [
    (["--system_backend", "anthropic"], "requires --api_key_env"),
    (["--system_backend", "anthropic", "--api_key_env", "TEST_PROVIDER_KEY", "--api_structured_output",
      "json_object"], "needs --system_backend openai_compatible"),
    (["--system_backend", "openai_compatible", "--api_base_url", "http://localhost:8000/v1",
      "--api_reasoning_effort", "high"], "needs --system_backend openai or anthropic"),
    (["--api_reasoning", "off"], "needs an API backend"),
    (["--system_backend", "anthropic", "--api_key_env", "TEST_PROVIDER_KEY", "--api_reasoning_effort", "minimal"],
     "must be one of low, medium, high, xhigh, max"),
    (["--system_backend", "openai", "--api_key_env", "TEST_PROVIDER_KEY", "--api_reasoning", "off",
      "--api_reasoning_effort", "low"], "needs --api_reasoning on"),
], ids=["no-key-variable", "copy-option", "reasoning-option", "vllm", "anthropic-effort", "effort-off"])
def test_backend_options_that_do_not_fit_together_are_refused(monkeypatch, capsys, argv, message):
    with pytest.raises(SystemExit):
        _parsed(argv, monkeypatch)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_provider_backend_defaults_to_the_providers_own_api_root_and_records_its_effort(monkeypatch, provider):
    provider_sdk_or_skip(provider)
    _, args = _parsed(["--system_backend", provider, "--api_key_env", "TEST_PROVIDER_KEY"], monkeypatch)
    config = api_config_from_arguments(args)
    assert config.base_url == DEFAULT_BASE_URLS[provider] == \
        {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com"}[provider]
    # The run settings name the effort of every request: medium for both providers, never null
    settings = api_run_settings(provider, config, reasoning_config_from_arguments(args))
    assert settings["reasoning_effort"] == "medium"
    _, args = _parsed(["--system_backend", provider, "--api_key_env", "TEST_PROVIDER_KEY", "--api_base_url",
                       "http://127.0.0.1:9000/v1", "--api_reasoning_effort", "low"], monkeypatch)
    assert api_config_from_arguments(args).base_url == "http://127.0.0.1:9000/v1"
    assert api_run_settings(provider, config, reasoning_config_from_arguments(args))["reasoning_effort"] == "low"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_missing_sdk_stops_the_launch_when_the_options_are_read(monkeypatch, provider):
    _, args = _parsed(["--system_backend", provider, "--api_key_env", "TEST_PROVIDER_KEY"], monkeypatch)
    monkeypatch.setitem(sys.modules, provider, None)
    with pytest.raises(ValueError, match=f"needs the '{provider}' package"):
        api_config_from_arguments(args)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_several_samples_per_prompt_are_one_request_each(provider, serve, monkeypatch, logs):
    # The generation's writers draw n samples per prompt; a provider takes no seed, so each sample is a request
    server = serve(lambda payload: (200, _reply(provider, SQL_ANSWER)))
    model = _model(provider, server, monkeypatch)
    model.sampling_kwargs["n"] = 3
    answers = ask_model(model, prompts=["first", "second"])
    assert len(answers) == 6 and all(answer.status == "stated" for answer in answers)
    assert len(server.requests) == 6
    traces = _lines(logs[1])
    assert [(line["prompt_index"], line["sample_index"]) for line in traces] == \
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
