"""Backends for tested systems behind OpenAI's Responses API and Anthropic's Messages API, one request per answer.

--system_backend openai and --system_backend anthropic in do_interaction.py, and --council_backend
in do_question_generation.py (models/api_backends.py), build these adapters. The benchmark's
simulated user and feedback graders stay on vLLM.
Each answer is one request whose visible output the provider constrains to the turn's JSON
format (the system's action format or the classification format) with its structured
outputs, so no copy step exists. The paper's prompt is the one user message, unchanged.

The requests go through the providers' official Python SDKs, openai and anthropic
(requirements-api.txt). They are optional and imported only when a provider backend is
built (load_sdk), so a vLLM run, --help and the CPU suite never need them. The SDKs send the
requests, retry a server or connection error (HTTP 408, 409, 429 and 5xx, timeouts and broken
connections) up to --api_max_retries times with their own waits, and give each request the
time limit of --api_timeout. The anthropic SDK must be release 2.0.0 or later, which sends API
version 2026-10-21 (ANTHROPIC_API_VERSION); the adapter checks the version that its client
sends.

The API key comes only from the environment variable that --api_key_env names. The adapter
reads it when the model is initialized and passes it to the SDK's client explicitly, so the
SDK reads no other credential: no OPENAI_API_KEY or ANTHROPIC_API_KEY, no profile and no
workload identity. Both SDKs send it as "Authorization: Bearer". The adapter refuses to start
while a variable is set that the SDK would add to every request (ENVIRONMENT_HEADERS), because
such a header could replace the key or route the requests to another account. The key never
reaches a record, a log, a trace line or an error message: an error message holds the
provider's reply with the key replaced. It is sent only over https or to this machine
(models.api_transport.APIConfig).

The schema that the provider receives (models.api_transport.provider_schema) has an object at
its root, as OpenAI requires. A format whose root is a union of actions becomes one object
whose fields may each be text or null, with every field required: the JSON object that the
prompt's template shows. The stated-answer rule (models/stated_answer.py) then checks the
answer against the format itself, so an answer with no action or with two actions fails.

Reasoning. The paper's prompt asks a model to think step by step and then end with the JSON
object. Under a constrained output the visible answer is only the JSON, so a model reasons
only in the provider's hidden reasoning (OpenAI's reasoning, Anthropic's extended thinking).
The adapters therefore ask for reasoning by default, with a summary of it for the trace log,
at one explicit effort, "medium" (DEFAULT_REASONING_EFFORT), unless --api_reasoning_effort
names another level. A model run with --api_reasoning off, or one
that answers without reasoning, writes the JSON and nothing else: it does not reason at all.
The adapter logs a warning in both cases. A model without hidden reasoning keeps the paper's
two steps, a visible answer and then a copy, behind a chat-completions server with the
openai_compatible backend.

Each answer has the status "stated" when the provider finished it and its JSON fits the
format, and "copy_failed" when there is no valid answer: the model refused, the budget ended
before the JSON was complete, or the JSON does not fit the format. The name is the records'
own (models.model.CopyStatus); no copy runs, and the adapter retries nothing: a tested system
keeps its single try, and a council call samples a failed answer again through
Model.generate_batch_with_retries. No request asks for a fallback model after a refusal, so
every answer is the requested model's own. forced_closure is True when the budget ended before
any visible text, so the hidden reasoning took all of it. An Anthropic answer that reaches the
end of the model's context window stops the run, as a request that does not fit does on vLLM.

The token counts are the provider's usage numbers, with the reasoning tokens where the
provider reports them (ProviderTokenCounts). Each answer gets one trace line with the
visible output, the reasoning summary, the refusal and the stop reason.

Sampling: the providers' defaults. Anthropic's API version 2026-10-21 takes no sampling
values, and OpenAI's Responses API takes only temperature and top_p, which its reasoning
models refuse. Neither takes a seed.
"""
from abc import abstractmethod
from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib
import json
import logging
import os
import time
from types import ModuleType
from typing import Any

from pydantic import BaseModel

from .api_transport import (APIConfig, RETRYABLE_STATUSES, is_context_error, map_concurrently, provider_schema,
                            read_api_key, redact, sample_requests, schema_name)
from .model import ConstrainedAnswer, CopyStatus, Model, TokenCounts
from utils.run_records import trace_log_path, write_trace_records, write_usage_record
from .stated_answer import parse_stated_answer


logger = logging.getLogger(__name__)

OPENAI_BACKEND = "openai"
ANTHROPIC_BACKEND = "anthropic"
# The SDK package of each provider backend (requirements-api.txt)
SDK_PACKAGES: dict[str, str] = {OPENAI_BACKEND: "openai", ANTHROPIC_BACKEND: "anthropic"}
# The Messages API version of every Anthropic request. It takes no temperature, top_p or top_k.
# The anthropic SDK sends it from release 2.0.0 on, and the adapter refuses a client that sends
# another version, because the requests and the records are written for this one
ANTHROPIC_API_VERSION = "2026-10-21"
MINIMUM_ANTHROPIC_MAJOR = 2
# The effort levels that each provider names, as the SDKs' types list them (openai 3.46.0,
# anthropic 2.6.0). A model may accept fewer, and its API then refuses the first request,
# which stops the run with the provider's message
REASONING_EFFORTS: dict[str, tuple[str, ...]] = {
    OPENAI_BACKEND: ("none", "minimal", "low", "medium", "high", "xhigh", "max"),
    ANTHROPIC_BACKEND: ("low", "medium", "high", "xhigh", "max"),
}
# The effort of every request when --api_reasoning_effort names none: one explicit level for
# every API system, which both providers name, so that every run records the effort that ran
DEFAULT_REASONING_EFFORT = "medium"
# The sampling values that each provider's request may carry, from the overrides file
SAMPLING_KEYS: dict[str, tuple[str, ...]] = {
    OPENAI_BACKEND: ("temperature", "top_p"),
    ANTHROPIC_BACKEND: (),
}
# Environment variables that each SDK adds to every request as headers. A custom header could
# replace the key's Authorization header, and an organization or project would choose the
# account that the requests run under, so the adapter refuses to start while one is set
ENVIRONMENT_HEADERS: dict[str, tuple[str, ...]] = {
    OPENAI_BACKEND: ("OPENAI_CUSTOM_HEADERS", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"),
    ANTHROPIC_BACKEND: ("ANTHROPIC_CUSTOM_HEADERS",),
}
# How many characters of a provider's error reply an error message keeps
_ERROR_TEXT_CHARS = 1000


def load_sdk(backend: str) -> ModuleType:
    """Import the provider's SDK, which only the provider backends need.

    Raises:
        ValueError: If the SDK is not installed, or if it is an anthropic release before 2.0.0,
            which sends another API version than ANTHROPIC_API_VERSION.
    """
    package = SDK_PACKAGES[backend]
    try:
        module = importlib.import_module(package)
    except ImportError as error:
        raise ValueError(f"The {backend} backend needs the '{package}' package, which is not installed "
                         f"({error}). Install it with pip install -r requirements-api.txt.") from None
    version = str(getattr(module, "__version__", "0"))
    if backend == ANTHROPIC_BACKEND and _major(version) < MINIMUM_ANTHROPIC_MAJOR:
        raise ValueError(f"The anthropic backend needs anthropic {MINIMUM_ANTHROPIC_MAJOR}.0.0 or later, which "
                         f"sends API version {ANTHROPIC_API_VERSION}; anthropic {version} is installed. Install the "
                         f"release of requirements-api.txt.")
    return module


def _major(version: str) -> int:
    head = version.split(".")[0]
    return int(head) if head.isdigit() else 0


@dataclass(frozen=True)
class ReasoningConfig:
    """How the provider backends ask for reasoning.

    Attributes:
        enabled: Ask for the provider's reasoning (the default). False turns it off: OpenAI's
            request then has no reasoning settings, which a model without reasoning needs, and
            Anthropic's request disables extended thinking.
        effort: The provider's effort level, or None for DEFAULT_REASONING_EFFORT.
        summary: Ask for a summary of the reasoning, which the trace log keeps.
    """
    enabled: bool = True
    effort: str | None = None
    summary: bool = True

    def requested_effort(self) -> str | None:
        """The effort that every request asks for, or None when reasoning is off and no effort is sent."""
        if not self.enabled:
            return None
        return self.effort if self.effort is not None else DEFAULT_REASONING_EFFORT


@dataclass
class ProviderTokenCounts(TokenCounts):
    """The token counts of one provider answer: one request, so the copy counts are 0.

    Attributes:
        free_reasoning_tokens: The reasoning tokens within free_output_tokens, as the provider
            reports them (OpenAI's reasoning_tokens, Anthropic's thinking_tokens), or None when
            the response does not report them.
    """
    free_reasoning_tokens: int | None = None


@dataclass
class ProviderReply:
    """One provider response, read into what the records need.

    Attributes:
        text: The visible output, every text part joined, or None when there is none.
        finished: True when the model ended the answer itself.
        budget_cut: True when the token limit ended the answer.
        refusal: The refusal's text, or for Anthropic, which returns none, its explanation or
            "refusal (<category>)"; None when the model did not refuse.
        reasoning: The reasoning summary, or None when the response holds none.
        reasoned: True when the response shows any reasoning (reasoning tokens or blocks).
        stop_reason: The provider's own stop reason or status.
        stop_details: The provider's details of the stop, such as a refusal's category, or None.
        tokens: The usage numbers.
        response_id: The provider's id of the response.
        elapsed_s: The request's time, the SDK's retries included.
    """
    text: str | None
    finished: bool
    budget_cut: bool
    refusal: str | None
    reasoning: str | None
    reasoned: bool
    stop_reason: str | None
    stop_details: Any
    tokens: ProviderTokenCounts | None
    response_id: str | None
    elapsed_s: float


@dataclass
class _Outcome:
    answer: ConstrainedAnswer
    reply: ProviderReply
    messages_sha256: str


def _int(value: Any) -> int:
    """A usage count as an int; a count that is missing or not a number becomes 0."""
    return int(value) if isinstance(value, (int, float)) else 0


def _field(obj: Any, name: str) -> Any:
    """An attribute of an SDK object, or None when the response left it out."""
    return getattr(obj, name, None)


def _as_dict(obj: Any) -> Any:
    """An SDK object as the JSON it came from, for a trace line; None stays None."""
    if obj is None or isinstance(obj, (dict, str, int, float, bool)):
        return obj
    to_dict = getattr(obj, "to_dict", None)
    return to_dict() if callable(to_dict) else str(obj)


def _tokens(input_tokens: int, cached: Any, output_tokens: int, reasoning: Any) -> ProviderTokenCounts:
    return ProviderTokenCounts(free_input_tokens=input_tokens,
                               free_cached_input_tokens=cached if isinstance(cached, int) else None,
                               free_output_tokens=output_tokens, copy_input_tokens=0, copy_cached_input_tokens=None,
                               copy_output_tokens=0,
                               free_reasoning_tokens=reasoning if isinstance(reasoning, int) else None)


class ProviderAPIModel(Model):
    """A tested system's model behind a provider's own API: one schema-constrained request per answer."""

    BACKEND: str = ""

    def __init__(self, model_name: str, api: APIConfig, sampling_kwargs: dict,
                 reasoning: ReasoningConfig = ReasoningConfig()):
        """
        Args:
            model_name: The model's id at the provider, such as "claude-opus-5-5".
            api: Where and how requests are sent: the API root (the SDK's base_url), the
                key's variable, the time limit, the retries and the concurrency.
            sampling_kwargs: max_tokens, the budget, reasoning included, the sampling values
                that the provider takes (SAMPLING_KEYS), and optionally n, the samples per
                prompt (one request each); any seed is ignored, because neither provider takes one.
            reasoning: How the request asks for reasoning.

        Raises:
            ValueError: If sampling_kwargs lacks max_tokens or sets a value that the provider
                does not take, if the effort is
                not one that the provider names, if --api_key_env names no variable, or if
                the provider's SDK is missing (load_sdk).
        """
        super().__init__(model_name, sampling_kwargs=sampling_kwargs)
        if sampling_kwargs.get("max_tokens") is None:
            raise ValueError(f"{model_name}: sampling_kwargs must set max_tokens.")
        refused = sorted(key for key in sampling_kwargs
                         if key not in ("max_tokens", "seed", "n") and key not in SAMPLING_KEYS[self.BACKEND])
        if refused:
            raise ValueError(f"{model_name}: the {self.BACKEND} backend cannot send {', '.join(refused)}; "
                             f"it takes only {', '.join(SAMPLING_KEYS[self.BACKEND]) or 'no sampling values'}.")
        if reasoning.effort is not None and reasoning.effort not in REASONING_EFFORTS[self.BACKEND]:
            raise ValueError(f"{model_name}: the {self.BACKEND} backend's effort levels are "
                             f"{', '.join(REASONING_EFFORTS[self.BACKEND])}, not '{reasoning.effort}'.")
        if api.api_key_env is None:
            raise ValueError(f"{model_name}: the {self.BACKEND} backend needs --api_key_env, the name of the "
                             f"variable that holds the key.")
        self.api: APIConfig = api
        self.reasoning: ReasoningConfig = reasoning
        # The SDK is imported here, so that a missing one stops the run before any model loads
        self._sdk: ModuleType = load_sdk(self.BACKEND)
        # The SDK's client and the key, from init to close
        self.client: Any = None
        self._api_key: str | None = None
        # The warning about a model without reasoning is logged at its first init only
        self._warned_without_reasoning: bool = False

    @abstractmethod
    def _make_client(self, api_key: str) -> Any:
        """The SDK's client, with the key, the API root, the time limit and the retries."""

    @abstractmethod
    def _payload(self, messages: list[dict[str, str]], constraint: type[BaseModel]) -> dict[str, Any]:
        """The SDK call's arguments for one prompt, with its output constrained to the format's schema."""

    @abstractmethod
    def _send(self, payload: dict[str, Any]) -> Any:
        """Send one request through the SDK's client and return its response object."""

    @abstractmethod
    def _read(self, response: Any, elapsed_s: float) -> ProviderReply:
        """Read one response."""

    def _api_version(self) -> str | None:
        """The API version that the client sends, for the usage log; None for a provider without one."""
        return None

    def _sampling(self) -> dict[str, Any]:
        """The sampling values that the request carries: only those that the overrides file set."""
        return {key: value for key, value in (self.sampling_kwargs or {}).items() if key in SAMPLING_KEYS[self.BACKEND]}

    def _redact(self, text: str) -> str:
        """The text with the key replaced, for any message that could hold a provider's echo of it."""
        return redact(text, self._api_key)

    def _do_init(self):
        assert self.api.api_key_env is not None
        key = read_api_key(self.api.api_key_env)
        headers = sorted(name for name in ENVIRONMENT_HEADERS[self.BACKEND] if os.environ.get(name))
        if headers:
            raise ValueError(f"Unset {', '.join(headers)} before a run with the {self.BACKEND} backend: the "
                             f"{SDK_PACKAGES[self.BACKEND]} SDK would add it to every request, where it could replace "
                             f"the key of --api_key_env or choose another account.")
        self.client = self._make_client(key)
        self._api_key = key
        if not self.reasoning.enabled and not self._warned_without_reasoning:
            self._warned_without_reasoning = True
            logger.warning(
                "%s runs without reasoning (--api_reasoning off). Its answer is constrained to the JSON format, "
                "so it writes only the JSON and does not think step by step as the paper's prompt asks. Behind a "
                "chat-completions server, the openai_compatible backend keeps the paper's two steps for such a "
                "model (docs/guides/API_BACKENDS.md).", self.model_name)
        write_usage_record({"event": "connect", "backend": self.BACKEND, "model": self.model_name,
                            "stage": self._log_tag, "base_url": self.api.base_url,
                            "sdk": f"{SDK_PACKAGES[self.BACKEND]} {getattr(self._sdk, '__version__', None)}",
                            "api_version": self._api_version(),
                            "sampling_kwargs": self.sampling_kwargs, "reasoning": asdict(self.reasoning),
                            "reasoning_effort": self.reasoning.requested_effort()})

    def _do_close(self):
        if self.client is not None:
            self.client.close()
        self.client = None
        self._api_key = None

    def _error_text(self, error: Exception) -> str:
        """The provider's reply in an SDK error, with the key replaced and cut to _ERROR_TEXT_CHARS."""
        body = getattr(error, "body", None)
        text = json.dumps(body, ensure_ascii=False, default=str) if body is not None else str(error)
        return self._redact(text)[:_ERROR_TEXT_CHARS]

    def _request(self, payload: dict[str, Any]) -> tuple[Any, float]:
        """Send one request, which the SDK retries after a server or connection error.

        Returns:
            The SDK's response object and the request's time in seconds, retries included.

        Raises:
            ValueError: If the provider says that the request does not fit the model's context.
            RuntimeError: If the provider refuses the request, or it still fails after the
                SDK's retries.
        """
        assert self.client is not None, "init() must run before a request."
        sdk = self._sdk
        start = time.perf_counter()
        # The SDK's typed errors, most specific first. "from None" keeps the SDK's own error,
        # whose message may echo the key, out of every traceback
        try:
            return self._send(payload), time.perf_counter() - start
        except sdk.BadRequestError as error:
            text = self._error_text(error)
            if is_context_error(text):
                raise ValueError(
                    f"Stage '{self._log_tag}': a request for {self.model_name} does not fit its context "
                    f"(HTTP 400: {text}). A request that does not fit is never skipped or retried, so the run "
                    f"stops.") from None
            raise RuntimeError(
                f"The {self.BACKEND} API refused a request for {self.model_name} (HTTP 400: {text}). Check the "
                f"model's name and whether it takes the reasoning settings: effort "
                f"{self.reasoning.requested_effort()!r}, --api_reasoning {'on' if self.reasoning.enabled else 'off'}."
            ) from None
        except sdk.APIStatusError as error:
            status = error.status_code
            text = self._error_text(error)
            # The statuses that the SDK retries; it may have tried fewer times when the server said not to retry
            if status in RETRYABLE_STATUSES or status >= 500:
                raise RuntimeError(
                    f"A request for {self.model_name} failed after the SDK's retries (at most "
                    f"{self.api.max_retries + 1} tries); the last error was HTTP {status}: {text}. The run stops, "
                    f"as after an engine error.") from None
            hint = (f"Check the model name {self.model_name!r} and --api_base_url." if status == 404
                    else "Check --api_base_url and --api_key_env.")
            raise RuntimeError(
                f"The {self.BACKEND} API refused a request for {self.model_name} (HTTP {status}: {text}). {hint}"
            ) from None
        except sdk.APIConnectionError as error:
            # Timeouts and broken connections, after the SDK's retries
            problem = self._redact(f"{type(error).__name__}: {error}")
            raise RuntimeError(
                f"A request for {self.model_name} failed after the SDK's retries (at most "
                f"{self.api.max_retries + 1} tries); the last error was {problem}. The run stops, as after an "
                f"engine error.") from None

    def _answer(self, messages: list[dict[str, str]], constraint: type[BaseModel]) -> _Outcome:
        """Answer one prompt with one request, and check its JSON with the stated-answer rule."""
        messages_sha256 = sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        response, elapsed_s = self._request(self._payload(messages, constraint))
        reply = self._read(response, elapsed_s)
        visible = (reply.text or "").strip()
        response_model: BaseModel | None = None
        status: CopyStatus = "copy_failed"
        # A refusal is the model's answer to this prompt, so it is a failed answer, which the adapter does not retry
        if reply.refusal is None:
            response_model, _ = parse_stated_answer(visible or None, reply.finished, constraint)
            if response_model is not None:
                status = "stated"
        # The free answer is the visible output, or a refusal's text when there is no output
        answer = ConstrainedAnswer(response=response_model, status=status, free_answer=visible or reply.refusal,
                                   forced_closure=reply.budget_cut and not visible, tokens=reply.tokens,
                                   finish_reason=self._finish_reason(reply))
        return _Outcome(answer=answer, reply=reply, messages_sha256=messages_sha256)

    def answer_batch(self,
                     prompts: list[str] | list[list[dict[str, str]]],
                     constraints: list[type[BaseModel]],
                     retry_index: int = 0,
                     sample_index: int | None = None) -> list[ConstrainedAnswer]:
        """Answer each prompt with one request per sample, as the module docstring says; see Model for the arguments.

        The requests run max_concurrency at a time on threads that share the SDK's client, and
        the answers keep the prompts' order, with a prompt's samples together
        (api_transport.sample_requests). No seed is sent, because neither provider takes one, so
        retry_index and the sample index change only the records.

        Raises:
            ValueError: If a request does not fit the model's context.
            RuntimeError: If the provider refuses a request or keeps failing (_request), or a
                response does not have the provider's shape.
        """
        assert len(prompts) == len(constraints), "Number of prompts must match number of constraints."
        if not prompts:
            return []
        conversations = self.as_conversations(prompts)
        requests = sample_requests(len(prompts), (self.sampling_kwargs or {}).get("n", 1), retry_index, sample_index)
        start = time.perf_counter()
        outcomes = map_concurrently(lambda request: self._answer(conversations[request[0]], constraints[request[0]]),
                                    requests, self.api.max_concurrency)
        unreasoned = sum(not outcome.reply.reasoned for outcome in outcomes)
        if self.reasoning.enabled and unreasoned:
            logger.warning("Stage '%s': %d of %d answers of %s show no reasoning, so each of them is the JSON "
                           "alone, without the step-by-step reasoning that the prompt asks for (docs/guides/API_BACKENDS.md).",
                           self._log_tag, unreasoned, len(outcomes), self.model_name)
        self._write_usage_record(outcomes, retry_index, time.perf_counter() - start)
        if trace_log_path() is not None:
            records = [self._trace_record(prompt, sample, outcome, retry_index)
                       for (prompt, sample, _), outcome in zip(requests, outcomes)]
            for outcome, trace_id in zip(outcomes, write_trace_records(records)):
                outcome.answer.trace_id = trace_id
        return [outcome.answer for outcome in outcomes]

    @staticmethod
    def _finish_reason(reply: ProviderReply) -> str | None:
        """The stop in the words of the other adapters' trace lines: "stop", "length", "refusal" or the provider's own."""
        if reply.refusal is not None:
            return "refusal"
        if reply.budget_cut:
            return "length"
        return "stop" if reply.finished else reply.stop_reason

    def _trace_record(self, prompt_index: int, sample_index: int, outcome: _Outcome,
                      retry_index: int) -> dict[str, Any]:
        """The trace line of one answer, with the keys of the other adapters' lines where they apply."""
        reply, answer = outcome.reply, outcome.answer
        return {
            "stage": self._log_tag,
            "model": self.model_name,
            "backend": self.BACKEND,
            "retry_index": retry_index,
            "sample_index": sample_index,
            "seed": None,
            "prompt_index": prompt_index,
            # A hash of the request's messages as JSON: the provider's token IDs are not visible
            "prompt_sha256": outcome.messages_sha256,
            "free_output": reply.text,
            "free_reasoning": reply.reasoning,
            "free_refusal": reply.refusal,
            "free_answer": answer.free_answer,
            "forced_closure": answer.forced_closure,
            "free_finish_reason": self._finish_reason(reply),
            "provider_stop_reason": reply.stop_reason,
            "provider_stop_details": reply.stop_details,
            "reasoned": reply.reasoned,
            "copy_text": None,
            "copy_status": answer.status,
            "copy_finish_reason": None,
            "tokens": asdict(reply.tokens) if reply.tokens is not None else None,
            "response_ids": [reply.response_id],
        }

    def _write_usage_record(self, outcomes: list[_Outcome], retry_index: int, elapsed_s: float) -> None:
        """Write one usage record for the batch: its one request per answer."""
        tokens = [outcome.reply.tokens for outcome in outcomes]
        finish_reasons: dict[str, int] = {}
        for outcome in outcomes:
            reason = str(self._finish_reason(outcome.reply))
            finish_reasons[reason] = finish_reasons.get(reason, 0) + 1
        reasoning_counts = [count.free_reasoning_tokens for count in tokens
                            if count is not None and count.free_reasoning_tokens is not None]
        write_usage_record({
            "event": "generate",
            "backend": self.BACKEND,
            "call": "structured",
            "model": self.model_name,
            "stage": self._log_tag,
            "retry_index": retry_index,
            "requests": len(outcomes),
            "input_tokens": sum(count.free_input_tokens for count in tokens if count is not None),
            "output_tokens": sum(count.free_output_tokens for count in tokens if count is not None),
            "reasoning_tokens": sum(reasoning_counts) if reasoning_counts else None,
            "output_lengths": [count.free_output_tokens if count is not None else 0 for count in tokens],
            "finish_reasons": finish_reasons,
            "max_tokens": (self.sampling_kwargs or {})["max_tokens"],
            "forced_closures": sum(outcome.answer.forced_closure for outcome in outcomes),
            "failed_answers": sum(outcome.answer.status == "copy_failed" for outcome in outcomes),
            "stated_answers": sum(outcome.answer.status == "stated" for outcome in outcomes),
            "unreasoned_answers": sum(not outcome.reply.reasoned for outcome in outcomes),
            "elapsed_s": round(elapsed_s, 3),
            "request_seconds": round(sum(outcome.reply.elapsed_s for outcome in outcomes), 3),
        })

    def _unexpected(self, what: str) -> RuntimeError:
        return RuntimeError(f"The {self.BACKEND} response for {self.model_name} {what}; the run stops, as after an "
                            f"engine error. Check --api_base_url.")


class ModelOpenAIResponses(ProviderAPIModel):
    """A tested system's model behind OpenAI's Responses API, through the openai SDK (client.responses.create).

    The request carries the prompt as its input, the system budget as max_output_tokens, the
    format as a strict json_schema text format, and, with reasoning on, the effort ("medium"
    unless one is set) and a request for a reasoning summary ("auto"). It sets store to false,
    so that OpenAI keeps no copy of the benchmark's prompts for later retrieval.
    """

    BACKEND = OPENAI_BACKEND

    def _make_client(self, api_key: str) -> Any:
        # Every setting explicit, so that the SDK reads neither OPENAI_API_KEY nor OPENAI_BASE_URL
        return self._sdk.OpenAI(api_key=api_key, base_url=self.api.base_url, timeout=self.api.timeout_seconds,
                                max_retries=self.api.max_retries)

    def _payload(self, messages: list[dict[str, str]], constraint: type[BaseModel]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": messages,
            "max_output_tokens": (self.sampling_kwargs or {})["max_tokens"],
            "text": {"format": {"type": "json_schema", "name": schema_name(constraint),
                                "schema": provider_schema(constraint), "strict": True}},
            "store": False,
            **self._sampling(),
        }
        if self.reasoning.enabled:
            settings: dict[str, str] = {"effort": str(self.reasoning.requested_effort())}
            if self.reasoning.summary:
                settings["summary"] = "auto"
            payload["reasoning"] = settings
        return payload

    def _send(self, payload: dict[str, Any]) -> Any:
        return self.client.responses.create(**payload)

    def _read(self, response: Any, elapsed_s: float) -> ProviderReply:
        output = _field(response, "output")
        if not isinstance(output, list):
            raise self._unexpected("has no output list")
        status = _field(response, "status")
        if status == "failed":
            raise self._unexpected(f"failed ({self._redact(str(_field(_field(response, 'error'), 'code')))})")
        texts: list[str] = []
        refusals: list[str] = []
        summaries: list[str] = []
        reasoned = False
        for item in output:
            kind = _field(item, "type")
            if kind == "reasoning":
                reasoned = True
                summaries += [part.text for part in _field(item, "summary") or []
                              if isinstance(_field(part, "text"), str)]
            elif kind == "message":
                for part in _field(item, "content") or []:
                    if _field(part, "type") == "output_text" and isinstance(_field(part, "text"), str):
                        texts.append(part.text)
                    elif _field(part, "type") == "refusal":
                        refusals.append(str(_field(part, "refusal") or ""))
        incomplete = _field(response, "incomplete_details")
        reason = _field(incomplete, "reason")
        usage = _field(response, "usage")
        tokens: ProviderTokenCounts | None = None
        if usage is not None:
            reasoning_tokens = _field(_field(usage, "output_tokens_details"), "reasoning_tokens")
            reasoned = reasoned or (isinstance(reasoning_tokens, int) and reasoning_tokens > 0)
            tokens = _tokens(_int(_field(usage, "input_tokens")),
                             _field(_field(usage, "input_tokens_details"), "cached_tokens"),
                             _int(_field(usage, "output_tokens")), reasoning_tokens)
        return ProviderReply(
            text="".join(texts) if texts else None,
            finished=status == "completed",
            budget_cut=status == "incomplete" and reason == "max_output_tokens",
            refusal="\n".join(refusals) if refusals else None,
            reasoning="\n\n".join(summaries) if summaries else None,
            reasoned=reasoned,
            stop_reason=f"{status}: {reason}" if reason else status,
            stop_details=_as_dict(incomplete),
            tokens=tokens,
            response_id=_field(response, "id"),
            elapsed_s=elapsed_s,
        )


class ModelAnthropicMessages(ProviderAPIModel):
    """A tested system's model behind Anthropic's Messages API, through the anthropic SDK (client.messages.create).

    The request carries the prompt as its one user message, the system budget as max_tokens,
    which counts the thinking too, and the format as output_config.format. With reasoning on
    it asks for adaptive thinking, with a summarized display when a summary is wanted, and
    sets output_config.effort ("medium" unless one is set); with reasoning off it disables
    thinking, which some models refuse. It never sends temperature, top_p or top_k, which API
    version 2026-10-21 refuses, and it asks for no refusal fallback, so that every answer is
    the tested model's own. The request is not streamed: the system budget (8,192 tokens by
    default) ends well within the time limit.
    """

    BACKEND = ANTHROPIC_BACKEND

    def _make_client(self, api_key: str) -> Any:
        # Every setting explicit: with api_key given, the SDK reads no ANTHROPIC_API_KEY,
        # ANTHROPIC_AUTH_TOKEN, profile or workload identity, and with base_url no ANTHROPIC_BASE_URL
        client = self._sdk.Anthropic(api_key=api_key, base_url=self.api.base_url, timeout=self.api.timeout_seconds,
                                     max_retries=self.api.max_retries)
        version = client.default_headers.get("anthropic-version")
        if version != ANTHROPIC_API_VERSION:
            client.close()
            raise ValueError(f"anthropic {getattr(self._sdk, '__version__', None)} sends API version {version}, but "
                             f"the backend is written for {ANTHROPIC_API_VERSION}. Install the release of "
                             f"requirements-api.txt.")
        return client

    def _api_version(self) -> str | None:
        return ANTHROPIC_API_VERSION

    def _payload(self, messages: list[dict[str, str]], constraint: type[BaseModel]) -> dict[str, Any]:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": provider_schema(constraint)}}
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": (self.sampling_kwargs or {})["max_tokens"],
            # The Messages API takes a system prompt apart from the turns
            "messages": [message for message in messages if message["role"] != "system"],
            "output_config": output_config,
        }
        system = [message["content"] for message in messages if message["role"] == "system"]
        if system:
            payload["system"] = "\n\n".join(system)
        if self.reasoning.enabled:
            payload["thinking"] = {"type": "adaptive", **({"display": "summarized"} if self.reasoning.summary else {})}
            output_config["effort"] = self.reasoning.requested_effort()
        else:
            payload["thinking"] = {"type": "disabled"}
        return payload

    def _send(self, payload: dict[str, Any]) -> Any:
        return self.client.messages.create(**payload)

    def _read(self, response: Any, elapsed_s: float) -> ProviderReply:
        content = _field(response, "content")
        if not isinstance(content, list):
            raise self._unexpected("has no content list")
        texts = [block.text for block in content
                 if _field(block, "type") == "text" and isinstance(_field(block, "text"), str)]
        summaries = [block.thinking for block in content
                     if _field(block, "type") == "thinking" and isinstance(_field(block, "thinking"), str)
                     and block.thinking]
        stop_reason = _field(response, "stop_reason")
        if stop_reason == "model_context_window_exceeded":
            # The prompt and the budget do not fit the model's context, which stops a vLLM
            # run before the request is sent, so it stops this run too
            raise ValueError(f"A request for {self.model_name} reached the end of its context window before its "
                             f"budget. A request that does not fit is never skipped or retried, so the run "
                             f"stops.")
        stop_details = _field(response, "stop_details")
        refusal: str | None = None
        if stop_reason == "refusal":
            # Anthropic gives no refusal text, only details that may be null: the explanation
            # when there is one, or else a mark with the category
            explanation, category = _field(stop_details, "explanation"), _field(stop_details, "category")
            refusal = (explanation if isinstance(explanation, str) and explanation
                       else f"refusal ({category})" if category else "refusal")
        usage = _field(response, "usage")
        tokens: ProviderTokenCounts | None = None
        thinking_tokens = None
        if usage is not None:
            cached = _field(usage, "cache_read_input_tokens")
            # input_tokens counts only the tokens read neither from nor into the cache
            prompt_tokens = (_int(_field(usage, "input_tokens")) + _int(_field(usage, "cache_creation_input_tokens"))
                             + _int(cached))
            thinking_tokens = _field(_field(usage, "output_tokens_details"), "thinking_tokens")
            tokens = _tokens(prompt_tokens, cached, _int(_field(usage, "output_tokens")), thinking_tokens)
        return ProviderReply(
            text="".join(texts) if texts else None,
            finished=stop_reason in ("end_turn", "stop_sequence"),
            budget_cut=stop_reason == "max_tokens",
            refusal=refusal,
            reasoning="\n\n".join(summaries) if summaries else None,
            reasoned=any(_field(block, "type") in ("thinking", "redacted_thinking") for block in content),
            stop_reason=stop_reason,
            stop_details=_as_dict(stop_details),
            tokens=tokens,
            response_id=_field(response, "id"),
            elapsed_s=elapsed_s,
        )
