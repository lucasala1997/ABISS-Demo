"""A fake vLLM engine and word tokenizers, a stub vllm package, and the pytest fixtures that build a ModelVLLM over them.

When vLLM is not installed, importing this module registers a stub vllm package, so that
models.model_vllm imports on a CPU-only machine. A test module therefore imports this module
before models.model_vllm. When vLLM is installed, the stub is never registered, and the
fixture make_model replaces only the engine and the sampling classes that the adapter uses.
"""
import json
import re
import types
from dataclasses import dataclass
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from tests.helpers.vllm_stub import install_vllm_stub


install_vllm_stub()


from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR  # noqa: E402
import models.model_vllm as model_vllm  # noqa: E402
from models.model_vllm import ModelVLLM  # noqa: E402


class AnswerSchema(BaseModel):
    answer: str = Field(description="The answer.")


class _Count(BaseModel):
    count: int


class _NullableAction(BaseModel):
    sql: str | None = None
    question: str | None = None


class _Ids(BaseModel):
    ids: list[Literal[1, 2]]


class _FakeSamplingParams:
    """Keeps the keyword arguments, so that a test can read what each request asked for."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.n = kwargs.get("n", 1)


class _FakeStructuredOutputsParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _WordTokenizer:
    """A small tokenizer: each listed special token, newline or word is one token.

    Other text in angle brackets is split into '<', the word and '>', so a tokenizer that
    does not list '<think>' encodes it as several tokens.
    """

    def __init__(self, special_tokens: list[str], eos_token: str, generation_prompt: str):
        self.special_tokens = special_tokens
        self.pieces: list[str] = []
        self.vocab: dict[str, int] = {}
        self.generation_prompt = generation_prompt
        specials = "|".join(re.escape(token) for token in sorted(special_tokens, key=len, reverse=True))
        self._pattern = re.compile(specials + r"|\n|[^\s<>]+|[<>]")
        self.eos_token_id = self.encode(eos_token)[0]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        pieces = self._pattern.findall(text)
        for piece in pieces:
            if piece not in self.vocab:
                self.vocab[piece] = len(self.pieces)
                self.pieces.append(piece)
        return [self.vocab[piece] for piece in pieces]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces = [self.pieces[token_id] for token_id in token_ids]
        return " ".join(p for p in pieces if not (skip_special_tokens and p in self.special_tokens))

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True, **kwargs):
        text = " ".join(f"{m['role']}: {m['content']}" for m in conversation)
        return text + " " + self.generation_prompt if add_generation_prompt else text


def _thinking_tokenizer() -> _WordTokenizer:
    """Like Qwen3.5: single-token markers, and the template opens the reasoning in the prompt."""
    return _WordTokenizer(["<think>", "</think>", "<eos>"], "<eos>", "assistant: <think>")


def _plain_tokenizer() -> _WordTokenizer:
    """A model without reasoning markers."""
    return _WordTokenizer(["<eos>", "<end_of_turn>"], "<eos>", "assistant:")


@dataclass
class _FakeCompletion:
    text: str
    token_ids: list[int]
    finish_reason: str


@dataclass
class _FakeRequestOutput:
    prompt_token_ids: list[int]
    outputs: list[_FakeCompletion]
    num_cached_tokens: int | None = None


class _FakeLLM:
    """Answers free requests and copies from two scripts of (text, finish reason), and records every call."""

    def __init__(self, tokenizer, max_model_len: int, free_script: list[tuple[str, str]],
                 copy_script: list[tuple[str, str]], generation_config: dict | None = None):
        self.tokenizer = tokenizer
        self.free_script = list(free_script)
        self.copy_script = list(copy_script)
        self.chat_calls: list[dict] = []
        self.generate_calls: list[dict] = []
        # As vLLM's ModelConfig: try_get_generation_config returns the non-default values
        self.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(
            max_model_len=max_model_len, try_get_generation_config=lambda: dict(generation_config or {})))

    def get_tokenizer(self):
        return self.tokenizer

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def chat(self, messages, sampling_params, use_tqdm):
        results = []
        for conversation in messages:
            rendered = self.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            outputs = []
            for _ in range(sampling_params.n):
                text, finish_reason = self.free_script.pop(0)
                outputs.append(_FakeCompletion(text, self._encode(text), finish_reason))
            results.append(_FakeRequestOutput(self._encode(rendered), outputs, num_cached_tokens=0))
        self.chat_calls.append({"messages": messages, "sampling_params": sampling_params, "outputs": results})
        return results

    def generate(self, prompts, sampling_params, use_tqdm):
        self.generate_calls.append({"prompts": [p["prompt_token_ids"] for p in prompts],
                                    "sampling_params": sampling_params})
        results = []
        for prompt in prompts:
            text, finish_reason = self.copy_script.pop(0)
            results.append(_FakeRequestOutput(prompt["prompt_token_ids"],
                                              [_FakeCompletion(text, self._encode(text), finish_reason)],
                                              num_cached_tokens=len(prompt["prompt_token_ids"]) - 1))
        return results

    def free_prompt_ids(self, call: int = 0, request: int = 0) -> list[int]:
        return self.chat_calls[call]["outputs"][request].prompt_token_ids


@pytest.fixture
def usage_log(tmp_path, monkeypatch):
    path = tmp_path / "usage.jsonl"
    monkeypatch.setenv(USAGE_LOG_ENV_VAR, str(path))
    return path


@pytest.fixture
def trace_log(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setenv(TRACE_LOG_ENV_VAR, str(path))
    return path


@pytest.fixture
def make_model(tmp_path, monkeypatch):
    """Build a loaded ModelVLLM over a _FakeLLM, with the generation config that the engine reports.

    The fixture also replaces the adapter's sampling classes by classes that keep their
    keyword arguments, so that a test can read what each request asked for.
    """

    def _make(free_script: list[tuple[str, str]], copy_script: list[tuple[str, str]], *,
              tokenizer=None, folder: str = "fake-model", generation_config: dict | None = None,
              max_model_len: int = 500,
              max_tokens: int = 10, n: int = 1, copy_max_tokens: int = 20) -> tuple[ModelVLLM, _FakeLLM]:
        model_path = tmp_path / folder
        model_path.mkdir()
        llm = _FakeLLM(tokenizer or _thinking_tokenizer(), max_model_len, free_script, copy_script,
                       generation_config)
        monkeypatch.setattr(model_vllm, "LLM", lambda **kwargs: llm)
        monkeypatch.setattr(model_vllm, "SamplingParams", _FakeSamplingParams)
        monkeypatch.setattr(model_vllm, "StructuredOutputsParams", _FakeStructuredOutputsParams)
        model = ModelVLLM(str(model_path),
                          sampling_kwargs={"n": n, "max_tokens": max_tokens, "temperature": 0.6, "top_k": 20,
                                           "seed": 42},
                          copy_max_tokens=copy_max_tokens)
        model.init()
        return model, llm

    return _make


def _records(path, call: str | None = None) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in records if call is None or r.get("call") == call]
