"""Each chosen model, loaded once on the GPU, answers through the two-step call as the pipelines need.

The tests run for every council model and every tested system. They check what must hold for
any model: it reads its end-of-turn and newline tokens, a short JSON request gets a valid
answer within the council's tries, a free answer cut by its budget is never read as the
answer, a retry samples with the next seed, a request longer than the context is refused
before it is sent, and every answer points to its line in the trace log.
"""
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from models.model import Model
from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR
from utils import model_configs
from utils.model_configs import (
    DEFAULT_COUNCIL_MAX_TOKENS, DEFAULT_SAMPLING_OVERRIDES, DEFAULT_SEED, REASONING_OVERRIDES,
    load_sampling_overrides,
    model_folder_name, resolve_sampling,
)

SHORT_JSON_PROMPT = 'Reply with exactly this JSON object and nothing else: {"answer": "yes"}'
LONG_PROMPT = ("Explain in three paragraphs how a database index speeds up a query. "
               'Then end with a one-word summary as the JSON object {"answer": "<word>"}.')
# A budget that cuts any answer to LONG_PROMPT
TINY_BUDGET = 8


class ShortAnswer(BaseModel):
    answer: str


@dataclass
class LoadedModel:
    model: Model
    usage_log: Path
    trace_log: Path

    def trace_lines(self) -> dict[str, dict]:
        if not self.trace_log.exists():
            return {}
        return {line["trace_id"]: line for line in map(json.loads, self.trace_log.read_text().splitlines())}


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "model_name" in metafunc.fixturenames:
        names = [] if not metafunc.config.getoption("--gpu") else list(dict.fromkeys(
            [m for option in ("--council", "--systems") for m in metafunc.config.getoption(option).split(",") if m]))
        metafunc.parametrize("model_name", names, ids=[model_folder_name(name) for name in names], scope="module")


@pytest.fixture(scope="module")
def loaded(model_name, gpu_options, gpu_out) -> LoadedModel:
    """The model, loaded once for this module with the council's budget, its logs in the output folder."""
    from models.model_vllm import ModelVLLM  # only here: the CPU tests' machines have no vLLM

    folder = gpu_out / "models" / model_folder_name(model_name)
    folder.mkdir(parents=True, exist_ok=True)
    usage_log, trace_log = folder / "usage.jsonl", folder / "trace.jsonl"
    logs = pytest.MonkeyPatch()
    logs.setenv(USAGE_LOG_ENV_VAR, str(usage_log))
    logs.setenv(TRACE_LOG_ENV_VAR, str(trace_log))
    sampling = resolve_sampling(model_name, load_sampling_overrides(gpu_options.sampling_overrides_path
                                                                    or DEFAULT_SAMPLING_OVERRIDES),
                                DEFAULT_COUNCIL_MAX_TOKENS, DEFAULT_SEED)["resolved"]
    engine_kwargs = model_configs.get_engine_kwargs(model_name, gpu_options.tensor_parallel_size,
                                                    engine_overrides=gpu_options.engine_overrides,
                                                    gpu_memory_utilization=gpu_options.gpu_memory_utilization)
    model = ModelVLLM(model_name, sampling_kwargs=dict(sampling), model_kwargs=engine_kwargs)
    model.init()
    yield LoadedModel(model, usage_log, trace_log)
    model.close()
    logs.undo()


@pytest.fixture(autouse=True)
def model_logs(loaded, monkeypatch):
    """tests/conftest.py unsets the log variables for every test, so each test sets the model's logs again."""
    monkeypatch.setenv(USAGE_LOG_ENV_VAR, str(loaded.usage_log))
    monkeypatch.setenv(TRACE_LOG_ENV_VAR, str(loaded.trace_log))


@contextmanager
def budget(model: Model, max_tokens: int):
    previous = model.sampling_kwargs["max_tokens"]
    model.sampling_kwargs["max_tokens"] = max_tokens
    try:
        yield
    finally:
        model.sampling_kwargs["max_tokens"] = previous


def test_the_model_reads_its_end_of_turn_and_newline_tokens(loaded, model_name):
    loads = [r for r in map(json.loads, loaded.usage_log.read_text().splitlines()) if r.get("event") == "load"]
    assert loads, "The usage log has no load record."
    record = loads[-1]
    assert record["end_of_turn_ids"] and record["newline_ids"]
    if model_folder_name(model_name) in REASONING_OVERRIDES:
        assert record["reasoning_markers"] is not None


def test_a_short_json_request_gets_a_valid_answer(loaded):
    [result] = loaded.model.generate_batch_with_retries([SHORT_JSON_PROMPT], [ShortAnswer])
    assert result.accepted


def test_a_free_answer_cut_by_its_budget_is_copied_and_never_read_as_the_answer(loaded):
    with budget(loaded.model, TINY_BUDGET):
        [answer] = loaded.model.answer_batch([LONG_PROMPT], [ShortAnswer])
    line = loaded.trace_lines()[answer.trace_id]
    assert line["free_finish_reason"] == "length"
    assert answer.status != "stated" and line["copy_text"] is not None
    if answer.forced_closure:
        assert answer.free_answer is None


def test_a_retry_samples_with_the_next_seed(loaded):
    sampling = loaded.model.sampling_kwargs
    [answer] = loaded.model.answer_batch([SHORT_JSON_PROMPT], [ShortAnswer], retry_index=1)
    line = loaded.trace_lines()[answer.trace_id]
    assert (line["retry_index"], line["seed"]) == (1, sampling["seed"] + sampling.get("n", 1))


def test_a_prompt_longer_than_the_context_is_refused_before_it_is_sent(loaded):
    lines_before = len(loaded.trace_lines())
    with pytest.raises(ValueError):
        loaded.model.answer_batch(["word " * (loaded.model.max_model_len + 1)], [ShortAnswer])
    assert len(loaded.trace_lines()) == lines_before


def test_every_answer_points_to_its_trace_line_with_its_token_counts(loaded):
    answers = loaded.model.answer_batch([SHORT_JSON_PROMPT, LONG_PROMPT], [ShortAnswer] * 2)
    lines = loaded.trace_lines()
    for answer in answers:
        line = lines[answer.trace_id]
        tokens = line["tokens"]
        assert tokens["free_input_tokens"] > 0 and tokens["free_output_tokens"] > 0
        if line["copy_status"] != "stated":
            # The copy continues the free request: its prompt holds the whole free prompt and more
            assert tokens["copy_input_tokens"] > tokens["free_input_tokens"]
