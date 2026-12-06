"""Tests of the OpenAI-compatible backend of the tested systems (models/model_openai_compatible.py).

A small HTTP server on this machine plays the chat-completions server: each test scripts its
replies and reads the requests it received. The tests check the two steps (the stated answer,
then the structured copy only as a fallback), the payloads, the retries, the errors that stop
a run, the records, and that the API key reaches only the Authorization header.
"""
import json

import pytest

from agents.prompts.system_response_prompt import SystemAction, SystemFinalAction, get_system_response_prompt
from agents.system_llm import SystemLLM
from categories import LexicalVaguenessCategory, get_all_categories
from dataset_dataclasses.benchmark import CategoryUse, Conversation
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle
from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR
from models.model_openai_compatible import APIConfig, ModelOpenAICompatible, server_schema
from tests.helpers.api_server import ask_model, completion
from tests.helpers.api_server import serve  # noqa: F401
from tests.helpers.benchmark import DummyDBDataset

KEY = "sk-test-SECRET-123456"
SQL_ANSWER = '{"system_question": null, "system_sql": "SELECT 1", "system_feedback": null}'
FINAL_SQL = '{"system_sql": "SELECT 1", "system_feedback": null}'


def _model(url: str, monkeypatch, **config) -> ModelOpenAICompatible:
    monkeypatch.setenv("TEST_API_KEY", KEY)
    model = ModelOpenAICompatible(
        "served-model", api=APIConfig(base_url=url, api_key_env="TEST_API_KEY", **config),
        sampling_kwargs={"temperature": 0.7, "top_p": 0.8, "max_tokens": 8192, "seed": 42}, copy_max_tokens=2048)
    model.client.sleep = lambda seconds: None
    return model


def test_a_stated_answer_needs_one_request_with_the_systems_sampling(serve, monkeypatch):
    server = serve(lambda payload: (200, completion("I think step by step.\n" + SQL_ANSWER)))
    [answer] = ask_model(_model(server.url, monkeypatch), prompts=["the prompt"])
    assert answer.status == "stated" and answer.response.root.system_sql == "SELECT 1"
    assert answer.free_answer.endswith(SQL_ANSWER) and not answer.forced_closure
    assert answer.tokens.free_input_tokens == 100 and answer.tokens.copy_input_tokens == 0
    [request] = server.requests
    assert request == {"model": "served-model", "messages": [{"role": "user", "content": "the prompt"}],
                       "temperature": 0.7, "top_p": 0.8, "max_tokens": 8192, "seed": 42}
    assert server.headers[0]["Authorization"] == f"Bearer {KEY}"


def test_an_answer_without_a_fitting_json_goes_to_one_structured_copy(serve, monkeypatch):
    def reply(payload):
        if "response_format" in payload:
            return 200, completion(FINAL_SQL, prompt_tokens=150, completion_tokens=10)
        return 200, completion("The answer is SELECT 1.")
    server = serve(reply)
    [answer] = ask_model(_model(server.url, monkeypatch, token_limit_parameter="max_completion_tokens"),
                    constraint=SystemFinalAction)
    assert answer.status == "copied" and answer.response.root.system_sql == "SELECT 1"
    assert answer.copy_text == FINAL_SQL and answer.tokens.copy_input_tokens == 150
    free, copy = server.requests
    assert free["max_completion_tokens"] == 8192 and "max_tokens" not in free
    # The copy: the same prompt, the free answer as an assistant turn, greedy, under the format's schema
    assert copy["messages"] == [{"role": "user", "content": "the prompt"},
                                {"role": "assistant", "content": "The answer is SELECT 1."}]
    assert copy["temperature"] == 0.0 and copy["max_completion_tokens"] == 2048 and "seed" not in copy
    assert copy["response_format"]["json_schema"]["schema"] == server_schema(SystemFinalAction)
    assert "description" not in json.dumps(copy["response_format"]) and "title" not in json.dumps(copy["response_format"])


def test_a_budget_cut_before_any_visible_answer_is_a_forced_closure(serve, monkeypatch):
    def reply(payload):
        if "response_format" in payload:
            return 200, completion("not json")
        return 200, completion(None, finish="length", reasoning_content="hidden thoughts")
    server = serve(reply)
    [answer] = ask_model(_model(server.url, monkeypatch, structured_output="json_object"))
    assert answer.forced_closure and answer.free_answer is None
    # How the free step ended, as the trace line keeps it
    assert answer.finish_reason == "length"
    assert answer.status == "copy_failed" and answer.response is None
    copy = server.requests[1]
    assert copy["messages"] == [{"role": "user", "content": "the prompt"}]
    assert copy["response_format"] == {"type": "json_object"}


def test_a_refusal_is_a_failed_answer_without_a_copy(serve, monkeypatch):
    server = serve(lambda payload: (200, completion(None, refusal="I cannot help with that.")))
    [answer] = ask_model(_model(server.url, monkeypatch))
    assert answer.status == "copy_failed" and answer.free_answer == "I cannot help with that."
    assert len(server.requests) == 1


def test_server_errors_are_retried_and_then_stop_the_run(serve, monkeypatch):
    calls = []

    def flaky(payload):
        calls.append(1)
        return (503, {"error": "busy"}) if len(calls) < 3 else (200, completion(SQL_ANSWER))
    server = serve(flaky)
    [answer] = ask_model(_model(server.url, monkeypatch, max_retries=3))
    assert answer.status == "stated" and len(server.requests) == 3

    down = serve(lambda payload: (503, {"error": "busy"}))
    with pytest.raises(RuntimeError, match="failed 3 times"):
        ask_model(_model(down.url, monkeypatch, max_retries=2))
    assert len(down.requests) == 3


@pytest.mark.parametrize("status, body, error, message", [
    (400, {"error": {"code": "context_length_exceeded", "message": "maximum context length is 8192"}},
     ValueError, "does not fit its context"),
    (401, {"error": f"invalid key {KEY}"}, RuntimeError, "refused a request"),
    (400, {"error": "Unrecognized request argument supplied: top_k"}, RuntimeError, "top_k"),
], ids=["context-length", "unauthorized", "unknown-parameter"])
def test_a_refused_request_stops_the_run_without_the_key(serve, monkeypatch, status, body, error, message):
    server = serve(lambda payload: (status, body))
    with pytest.raises(error, match=message) as raised:
        ask_model(_model(server.url, monkeypatch))
    assert KEY not in str(raised.value) and len(server.requests) == 1


def test_the_key_reaches_no_record_and_no_log(serve, monkeypatch, tmp_path):
    usage, trace = tmp_path / "usage.jsonl", tmp_path / "trace.jsonl"
    monkeypatch.setenv(USAGE_LOG_ENV_VAR, str(usage))
    monkeypatch.setenv(TRACE_LOG_ENV_VAR, str(trace))
    server = serve(lambda payload: (200, completion("no json here")
                                    if "response_format" not in payload else completion(SQL_ANSWER)))
    answers = ask_model(_model(server.url, monkeypatch), prompts=["first", "second"])
    assert [answer.status for answer in answers] == ["copied", "copied"]
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [line["trace_id"] for line in lines] == [answer.trace_id for answer in answers]
    assert [line["prompt_index"] for line in lines] == [0, 1] and lines[0]["copy_status"] == "copied"
    usage_records = [json.loads(line) for line in usage.read_text().splitlines()]
    assert [record.get("call") for record in usage_records if record["event"] == "generate"] == ["free", "copy"]
    for text in (usage.read_text(), trace.read_text(), repr(answers)):
        assert KEY not in text


@pytest.mark.parametrize("config, message", [
    ({"base_url": "http://10.0.0.5:8000/v1", "api_key_env": "K"}, "only over https"),
    ({"base_url": "https://user:pw@api.example.com/v1"}, "no credentials"),
    ({"base_url": "https://api.example.com/v1?key=abc"}, "no credentials"),
    ({"base_url": "https://api.example.com/v1", "api_key_env": "sk-abc def"}, "name an environment variable"),
    ({"base_url": "ftp://api.example.com"}, "http or https"),
], ids=["key-over-http", "credentials", "query", "key-in-name", "scheme"])
def test_an_unsafe_server_setting_is_refused(config, message):
    with pytest.raises(ValueError, match=message):
        APIConfig(**config)


def test_a_server_without_a_key_gets_no_authorization_header(serve):
    server = serve(lambda payload: (200, completion(SQL_ANSWER)))
    model = ModelOpenAICompatible("served-model", api=APIConfig(base_url=server.url),
                                  sampling_kwargs={"max_tokens": 64, "seed": 1})
    ask_model(model)
    assert "Authorization" not in server.headers[0]


def test_systemllm_sends_the_papers_prompt_unchanged_to_a_server(serve, monkeypatch):
    """A system behind a server gets exactly the prompt that the vLLM systems get, as its one user message."""
    server = serve(lambda payload: (200, completion(SQL_ANSWER)))
    system = SystemLLM("served-model", model=_model(server.url, monkeypatch), db=DummyDBDataset(),  # type: ignore[arg-type]
                       categories=get_all_categories(), max_steps=3)
    question = Question(db_id="shop", question="Which items are expensive?", evidence="Prices are in euros.",
                        sql="SELECT 1", category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                        question_difficulty=QuestionDifficulty.SIMPLE)
    conversation = Conversation(question=question, category_use=CategoryUse.GROUND_TRUTH, interactions=[])
    [response] = system.get_system_response([conversation], [question.category], [0])
    expected, _ = get_system_response_prompt(DummyDBDataset(), conversation, question.category, 0, 3,  # type: ignore[arg-type]
                                             categories=get_all_categories())
    assert server.requests[0]["messages"] == [{"role": "user", "content": expected}]
    assert response.system_sql == "SELECT 1" and system.last_response_records[0]["status"] == "stated"
    assert system.last_response_records[0]["finish_reason"] == "stop"


def test_the_client_waits_as_long_as_the_server_asks():
    """A hosted API that rate-limits asks for its wait with Retry-After (or retry-after-ms); the client follows
    it, at most MAX_SERVER_WAIT_SECONDS, instead of its own 2, 4 and 8 seconds."""
    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone
    from models.api_transport import MAX_SERVER_WAIT_SECONDS, server_wait_seconds
    assert server_wait_seconds({"Retry-After": "20"}) == 20.0
    assert server_wait_seconds({"retry-after-ms": "1500", "Retry-After": "20"}) == 1.5
    assert server_wait_seconds({"Retry-After": "100000"}) == MAX_SERVER_WAIT_SECONDS
    assert server_wait_seconds({}) is None and server_wait_seconds({"Retry-After": "soon"}) is None
    later = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=60), usegmt=True)
    assert 50.0 < server_wait_seconds({"Retry-After": later}) <= 60.0


def test_a_retry_after_a_server_error_waits_what_the_server_asked(serve, monkeypatch):
    calls, waits = [], []

    def flaky(payload):
        calls.append(1)
        return (503, {"error": "busy"}) if len(calls) < 3 else (200, completion(SQL_ANSWER))
    server = serve(flaky)
    model = _model(server.url, monkeypatch, max_retries=3)
    model.client.sleep = waits.append
    [answer] = ask_model(model)
    assert answer.status == "stated"
    # The test server asks for 1 ms with every error (tests/helpers/api_server.py)
    assert waits == [0.001, 0.001]


def test_the_server_schema_keeps_a_dict_field_open():
    """Strict structured outputs close every object that lists its properties; a field with free keys keeps them."""
    from pydantic import BaseModel

    class Counts(BaseModel):
        label: str
        counts: dict[str, int]

    schema = server_schema(Counts)
    assert schema["additionalProperties"] is False and schema["required"] == ["label", "counts"]
    assert schema["properties"]["counts"] == {"type": "object", "additionalProperties": {"type": "integer"}}


def test_several_samples_per_prompt_are_one_request_each_with_their_own_seeds(serve, monkeypatch):
    # The generation's writers draw n samples per prompt: sample i of try r takes the seed base + r * n + i
    def reply(payload):
        prompt = payload["messages"][-1]["content"]
        return 200, completion(f'{{"system_question": null, "system_sql": "SELECT \'{prompt}\'", "system_feedback": null}}')

    server = serve(reply)
    model = _model(server.url, monkeypatch)
    model.sampling_kwargs["n"] = 2
    answers = ask_model(model, prompts=["first", "second"])
    assert [answer.response.root.system_sql for answer in answers] == \
        ["SELECT 'first'", "SELECT 'first'", "SELECT 'second'", "SELECT 'second'"]
    assert sorted((request["messages"][-1]["content"], request["seed"]) for request in server.requests) == \
        [("first", 42), ("first", 43), ("second", 42), ("second", 43)]
    # A retry samples only the failed sample again, with its own seed: base 42 + 1 * 2 + 1
    server.requests.clear()
    with model.log_tag("system_response"):
        model.init()
        try:
            [retried] = model.answer_batch(["first"], [SystemAction], retry_index=1,
                                           sample_index=1)
        finally:
            model.close()
    assert retried.response.root.system_sql == "SELECT 'first'"
    assert [request["seed"] for request in server.requests] == [45]
