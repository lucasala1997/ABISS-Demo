"""A backend for tested systems behind an OpenAI-compatible chat-completions server.

One adapter covers vLLM and SGLang servers, local proxies and any hosted API with a
chat-completions endpoint; OpenAI's and Anthropic's own APIs have their own backends
(models/model_provider_api.py). The benchmark's tested systems use it (--system_backend
openai_compatible in do_interaction.py), and so does the generation's council (--council_backend
openai_compatible in do_question_generation.py). The benchmark's simulated user and feedback
graders stay on vLLM.

Each request is answered as close to the two steps of models/model_vllm.py as a server allows:

1. Free step: the prompt as one user message, with the model's resolved sampling values,
   the system budget as the token limit and the try's seed.
2. Stated answer: when the free step finished (finish reason "stop") and its visible answer
   ends with a JSON object that fits the request's format, that object is the answer, by the
   same rule as in vLLM (models/stated_answer.py). No second request
   runs for it.
3. Fallback: any other answer goes to a second request, the copy. It sends the same messages
   followed by the free answer as an assistant message, greedy (temperature 0), with the copy
   allowance as the token limit and a structured-output format: the request's JSON schema
   ("json_schema"), or any JSON object ("json_object") for servers that refuse the schema.
   The copy is accepted only when the same stated-answer rule accepts it.

The protocol differs from vLLM's in five ways, which docs/guides/API_BACKENDS.md lists in its
section "What differs from the paper's systems". The token counts are the server's usage numbers.

The API key, the retries and the errors that stop a run are those of models/api_transport.py:
the key goes only into the Authorization header, never into a record, a log, a trace line or
an error message.

This backend keeps the copy step, unlike the provider backends for OpenAI's and Anthropic's
own APIs (models/model_provider_api.py), which constrain the one answer to the format. It
serves open models behind vLLM or SGLang servers, whose protocol in the paper is the two
steps: the free step lets a model without hidden reasoning think step by step in visible
text, as the prompt asks, and the copy only formats the answer. Not every server can
constrain an output either.

Each answer gets one line in the trace log when one is set, with the same keys as the
vLLM adapter's lines. Its prompt_sha256 hashes the request's messages as JSON, because the
server's token IDs are not visible.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import time
from typing import Any

from pydantic import BaseModel

from .api_transport import (
    APIClient,
    APIConfig,
    map_concurrently,
    sample_requests,
    schema_name,
    server_schema,
)
from .model import ConstrainedAnswer, CopyStatus, Model, TokenCounts
from utils.run_records import trace_log_path, write_trace_records, write_usage_record
from .stated_answer import parse_stated_answer
from utils.model_configs import DEFAULT_COPY_MAX_TOKENS


OPENAI_COMPATIBLE_BACKEND = "openai_compatible"


@dataclass
class _Reply:
    """One chat completion: its visible text, how it ended, and the server's counts and id."""
    content: str | None
    finish_reason: str | None
    refusal: str | None
    reasoning: str | None
    usage: dict[str, Any] | None
    response_id: str | None
    elapsed_s: float


@dataclass
class _Outcome:
    """One answer with what its records and the usage log need."""
    answer: ConstrainedAnswer
    free: _Reply
    copy: _Reply | None
    messages_sha256: str


def _token_counts(free: _Reply, copy: _Reply | None) -> TokenCounts | None:
    """The answer's token counts from the server's usage numbers, or None when the free reply has none.

    A prompt or completion count that the usage numbers leave out, or give as null, is recorded
    as 0. A cached count that they leave out stays None.
    """
    if free.usage is None:
        return None

    def counts(usage: dict[str, Any] | None) -> tuple[int, int | None, int]:
        if usage is None:
            return 0, None, 0
        details = usage.get("prompt_tokens_details") or {}
        return int(usage.get("prompt_tokens") or 0), details.get("cached_tokens"), int(usage.get("completion_tokens") or 0)

    free_in, free_cached, free_out = counts(free.usage)
    copy_in, copy_cached, copy_out = counts(copy.usage if copy is not None else None)
    return TokenCounts(free_input_tokens=free_in, free_cached_input_tokens=free_cached, free_output_tokens=free_out,
                       copy_input_tokens=copy_in, copy_cached_input_tokens=copy_cached, copy_output_tokens=copy_out)


class ModelOpenAICompatible(Model):
    def __init__(self, model_name: str, api: APIConfig, sampling_kwargs: dict,
                 copy_max_tokens: int = DEFAULT_COPY_MAX_TOKENS):
        """
        Args:
            model_name: The model's name on the server, such as "gpt-4.1-mini" or the path or id
                that a vLLM server serves.
            api: Where and how requests are sent.
            sampling_kwargs: The free step's resolved sampling values (utils.model_configs.
                resolve_sampling), with max_tokens, the budget, seed, the base seed, and
                optionally n, the samples per prompt (one request each).
            copy_max_tokens: The token limit of the fallback copy.

        Raises:
            ValueError: If sampling_kwargs lacks max_tokens or seed.
        """
        super().__init__(model_name, sampling_kwargs=sampling_kwargs)
        missing = [key for key in ("max_tokens", "seed") if sampling_kwargs.get(key) is None]
        if missing:
            raise ValueError(f"{model_name}: sampling_kwargs must set {' and '.join(missing)}.")
        self.api: APIConfig = api
        self.copy_max_tokens: int = copy_max_tokens
        # The key goes into the Authorization header ("Bearer <key>")
        self.client: APIClient = APIClient(api, model_name)

    def _do_init(self):
        self.client.open()
        write_usage_record({"event": "connect", "backend": OPENAI_COMPATIBLE_BACKEND, "model": self.model_name,
                            "stage": self._log_tag, "base_url": self.api.base_url,
                            "sampling_kwargs": self.sampling_kwargs, "copy_max_tokens": self.copy_max_tokens})

    def _do_close(self):
        self.client.close()

    def _post(self, payload: dict[str, Any]) -> _Reply:
        """Send one chat completion and return its reply; the errors are those of APIClient.post."""
        body, elapsed_s = self.client.post("/chat/completions", payload, self._log_tag)
        return self._reply(body, elapsed_s)

    def _reply(self, body: Any, elapsed_s: float) -> _Reply:
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0].get("message"), dict):
            raise RuntimeError(f"The server's reply for {self.model_name} has no single choice with a message.")
        message = choices[0]["message"]
        content = message.get("content")
        # Servers name the visible reasoning reasoning_content or reasoning; the first non-empty
        # one is kept, and only the trace line uses it
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        return _Reply(content=content if isinstance(content, str) else None,
                      finish_reason=choices[0].get("finish_reason"),
                      refusal=message.get("refusal") or None,
                      reasoning=reasoning if isinstance(reasoning, str) else None,
                      usage=body.get("usage") if isinstance(body.get("usage"), dict) else None,
                      response_id=body.get("id"), elapsed_s=elapsed_s)

    def _free_payload(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        sampling = {key: value for key, value in (self.sampling_kwargs or {}).items()
                    if key not in ("max_tokens", "seed", "n")}
        return {"model": self.model_name, "messages": messages, **sampling,
                self.api.token_limit_parameter: (self.sampling_kwargs or {})["max_tokens"], "seed": seed}

    def _copy_payload(self, messages: list[dict[str, str]], constraint: type[BaseModel]) -> dict[str, Any]:
        if self.api.structured_output == "json_schema":
            response_format: dict[str, Any] = {"type": "json_schema", "json_schema": {
                "name": schema_name(constraint), "strict": True, "schema": server_schema(constraint)}}
        else:
            response_format = {"type": "json_object"}
        return {"model": self.model_name, "messages": messages, "temperature": 0.0,
                self.api.token_limit_parameter: self.copy_max_tokens, "response_format": response_format}

    def _answer(self, messages: list[dict[str, str]], constraint: type[BaseModel], seed: int) -> _Outcome:
        """Answer one prompt: the free step, the stated answer, and the copy when it is needed."""
        messages_sha256 = sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        free = self._post(self._free_payload(messages, seed))
        visible = (free.content or "").strip()
        # The budget ended before any visible answer: the hidden reasoning is all there is
        forced_closure = free.finish_reason == "length" and not visible
        free_answer = free.refusal or (None if forced_closure else visible)
        copy: _Reply | None = None
        status: CopyStatus
        if free.refusal:
            # A refusal is the model's answer to this prompt; a copy would only repeat it
            response, status = None, "copy_failed"
        else:
            response, _ = parse_stated_answer(free_answer, free.finish_reason == "stop", constraint)
            status = "stated"
            if response is None:
                copy_messages = messages + ([{"role": "assistant", "content": free_answer}] if free_answer else [])
                copy = self._post(self._copy_payload(copy_messages, constraint))
                response, _ = parse_stated_answer((copy.content or "").strip() or None,
                                                  copy.finish_reason == "stop", constraint)
                status = "copied" if response is not None else "copy_failed"
        answer = ConstrainedAnswer(response=response, status=status, free_answer=free_answer,
                                   forced_closure=forced_closure, tokens=_token_counts(free, copy),
                                   copy_text=copy.content if copy is not None else None,
                                   finish_reason=free.finish_reason)
        return _Outcome(answer=answer, free=free, copy=copy, messages_sha256=messages_sha256)

    def answer_batch(self,
                     prompts: list[str] | list[list[dict[str, str]]],
                     constraints: list[type[BaseModel]],
                     retry_index: int = 0,
                     sample_index: int | None = None) -> list[ConstrainedAnswer]:
        """Answer each prompt, one request per sample, as the module docstring says; see Model for the arguments.

        Sample i of try r samples with the seed base + r * n + i (api_transport.sample_requests),
        the vLLM adapter's rule. The requests run max_concurrency at a time, and the answers keep
        the prompts' order, with a prompt's samples together.

        Raises:
            ValueError: If a request does not fit the model's context.
            RuntimeError: If the server refuses a request or keeps failing (see APIClient.post).
        """
        assert len(prompts) == len(constraints), "Number of prompts must match number of constraints."
        if not prompts:
            return []
        conversations = self.as_conversations(prompts)
        base_seed: int = (self.sampling_kwargs or {})["seed"]
        requests = sample_requests(len(prompts), (self.sampling_kwargs or {}).get("n", 1), retry_index, sample_index)
        start = time.perf_counter()
        outcomes = map_concurrently(
            lambda request: self._answer(conversations[request[0]], constraints[request[0]], base_seed + request[2]),
            requests, self.api.max_concurrency)
        self._write_usage_records(outcomes, retry_index, time.perf_counter() - start)
        if trace_log_path() is not None:
            records = [self._trace_record(prompt, sample, outcome, retry_index, base_seed + offset)
                       for (prompt, sample, offset), outcome in zip(requests, outcomes)]
            for outcome, trace_id in zip(outcomes, write_trace_records(records)):
                outcome.answer.trace_id = trace_id
        return [outcome.answer for outcome in outcomes]

    def _trace_record(self, prompt_index: int, sample_index: int, outcome: _Outcome, retry_index: int,
                      seed: int) -> dict[str, Any]:
        """The trace line of one answer, with the keys of the vLLM adapter's lines."""
        free, copy, answer = outcome.free, outcome.copy, outcome.answer
        return {
            "stage": self._log_tag,
            "model": self.model_name,
            "backend": OPENAI_COMPATIBLE_BACKEND,
            "retry_index": retry_index,
            "sample_index": sample_index,
            "seed": seed,
            "prompt_index": prompt_index,
            # A hash of the request's messages as JSON: the server's token IDs are not visible
            "prompt_sha256": outcome.messages_sha256,
            "free_output": free.content,
            "free_reasoning": free.reasoning,
            "free_refusal": free.refusal,
            "free_answer": answer.free_answer,
            "forced_closure": answer.forced_closure,
            "free_finish_reason": free.finish_reason,
            "copy_text": copy.content if copy is not None else None,
            "copy_status": answer.status,
            "copy_finish_reason": copy.finish_reason if copy is not None else None,
            "tokens": asdict(answer.tokens) if answer.tokens is not None else None,
            "response_ids": [reply.response_id for reply in (free, copy) if reply is not None],
        }

    def _write_usage_records(self, outcomes: list[_Outcome], retry_index: int, elapsed_s: float) -> None:
        """Write one "free" and one "copy" usage record for the batch, as the vLLM adapter does.

        A token count that a reply's usage numbers leave out, or give as null, counts as 0.
        """
        for call in ("free", "copy"):
            replies = [outcome.free if call == "free" else outcome.copy for outcome in outcomes]
            replies = [reply for reply in replies if reply is not None]
            usages = [reply.usage or {} for reply in replies]
            finish_reasons: dict[str, int] = {}
            for reply in replies:
                finish_reasons[str(reply.finish_reason)] = finish_reasons.get(str(reply.finish_reason), 0) + 1
            counts: dict[str, int] = (
                {"forced_closures": sum(outcome.answer.forced_closure for outcome in outcomes)} if call == "free" else
                {"failed_copies": sum(outcome.answer.status == "copy_failed" for outcome in outcomes),
                 "stated_answers": sum(outcome.answer.status == "stated" for outcome in outcomes)})
            write_usage_record({
                "event": "generate",
                "backend": OPENAI_COMPATIBLE_BACKEND,
                "call": call,
                "model": self.model_name,
                "stage": self._log_tag,
                "retry_index": retry_index,
                "requests": len(replies),
                "input_tokens": sum(int(usage.get("prompt_tokens") or 0) for usage in usages),
                "output_tokens": sum(int(usage.get("completion_tokens") or 0) for usage in usages),
                "output_lengths": [int(usage.get("completion_tokens") or 0) for usage in usages],
                "finish_reasons": finish_reasons,
                "max_tokens": (self.sampling_kwargs or {})["max_tokens"] if call == "free" else self.copy_max_tokens,
                **counts,
                # The batch's wall time; the requests of both calls overlap
                "elapsed_s": round(elapsed_s, 3),
                "request_seconds": round(sum(reply.elapsed_s for reply in replies), 3),
            })
