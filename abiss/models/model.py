"""Base class of the model adapters.

Every model answers through one call, answer_batch, which
returns one ConstrainedAnswer per output. The adapter answers each request
in two steps: a free answer with the model's own sampling, then a greedy copy of that
answer into the request's JSON format (see models/model_vllm.py). A test fake
implements this one method. Because every model call passes through it, the adapter
also writes the usage log and the trace log (utils/run_records.py), which keeps the whole
free output and the copy of every answer.

Every council call goes through generate_batch_with_retries, which this class builds on
that one method: an answer whose copy failed, or that the caller rejects, is sampled
again, up to MAX_TRIES tries, and an answer without a valid try stops the run.
The tested systems keep their single try, so they call answer_batch
directly.
"""
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import threading
from pydantic import BaseModel
from typing import Any, Literal, cast


logger = logging.getLogger(__name__)


# How a constrained answer was obtained. "stated": the JSON object that ends the
# model's finished free answer, alone or after prose, fit the format as it was, so it is the
# answer and no copy ran (see models.stated_answer.parse_stated_answer).
# "copied": the copy into the format gave a valid answer. "copy_failed": the copy ran out
# of its token allowance or did not validate, so there is no answer. A request that
# does not fit the context never gets an answer: the adapter raises before the call is
# sent.
CopyStatus = Literal["stated", "copied", "copy_failed"]


@dataclass
class TokenCounts:
    """The tokens of one answer of the two-step call, as the engine counted them.

    One launch runs several systems whose council calls share batches, so the usage log
    cannot split the council's cost per system. These per-answer counts can, and they give
    each answer's reasoning length. With n samples per prompt, the samples share one free
    request, so every answer of the prompt repeats its free input counts. vLLM then reports
    the cached count of the sample that finished last, so the free cached count is that
    sample's count, repeated.

    Attributes:
        free_input_tokens: The prompt tokens of the free request.
        free_cached_input_tokens: How many of them the engine read from its prefix cache,
            or None when the engine does not report it.
        free_output_tokens: The tokens of the free output, reasoning included, as the usage
            log counts them.
        copy_input_tokens: The prompt tokens of the copy request: the free prompt, the free
            output and the suffix. 0 when no copy ran, because the stated answer
            already fit the format.
        copy_cached_input_tokens: How many of them the engine read from its prefix cache, or
            None, also when no copy ran.
        copy_output_tokens: The tokens of the copy, 0 when no copy ran.
    """
    free_input_tokens: int
    free_cached_input_tokens: int | None
    free_output_tokens: int
    copy_input_tokens: int
    copy_cached_input_tokens: int | None
    copy_output_tokens: int


@dataclass
class ConstrainedAnswer:
    """One output of the two-step call.

    Attributes:
        response: The answer validated against the request's constraint: the stated answer
            when it already fit the format, otherwise the copy into the format,
            or None when the copy failed. For a RootModel constraint, the caller reads the
            value from response.root.
        status: How the answer was obtained (see CopyStatus).
        free_answer: What the model stated after its reasoning in the free step, decoded
            without special tokens and stripped of surrounding whitespace. For a model
            without reasoning it is the whole free output. None after a forced closure,
            because the model stated no answer. Every record of a council answer keeps it
            in the answer's tries (AnswerTryRecord), and the tested systems' records keep
            it next to the copy.
        forced_closure: True when the free output ended inside its reasoning, so the adapter
            closed the reasoning and the copy came from the reasoning.
        tokens: The answer's token counts, or None from an adapter that does not count
            them, such as a test fake.
        copy_text: The copy's text as the engine wrote it, also when it failed to validate,
            or None when no copy ran (status "stated") or the adapter does not keep it.
        trace_id: The id of the answer's line in the run's trace log, which keeps its whole
            free output, reasoning included, and its copy. None when no trace log is
            set, so that no record points to a line that does not exist.
        finish_reason: How the free step ended, as the engine reports it and as the trace
            line's free_finish_reason keeps it: "stop" for a free output that ended normally,
            "length" for one that its budget cut, or another reason of the engine. None from
            an adapter that cannot report it, such as a test fake. The tested systems' records
            keep it, so that the rate of finished answers that went to the copy
            can be counted.
    """
    response: BaseModel | None
    status: CopyStatus
    free_answer: str | None
    forced_closure: bool
    tokens: TokenCounts | None = None
    copy_text: str | None = None
    trace_id: str | None = None
    finish_reason: str | None = None


# Tries of each council answer: a first try and two retries (for a leak or for a
# model error). One answer shares its tries between both causes.
MAX_TRIES = 3

# How one try of a council answer fared under the retry rule.
# "accepted": a valid answer that passes the caller's check.
# "rejected": a valid answer that fails the caller's check, such as a leaking simulated-user
#     answer. It is sampled again, but it is not a model error.
# "copy_failed": the copy did not validate (a model error).
# "empty": the answer, stated or copied, is empty (a model error, for a caller that checks it).
TryStatus = Literal["accepted", "rejected", "copy_failed", "empty"]


@dataclass
class AnswerTry:
    """One try of one council answer.

    Attributes:
        answer: The adapter's answer of this try.
        status: How the try fared under the retry rule (see TryStatus).
    """
    answer: ConstrainedAnswer
    status: TryStatus

    @property
    def valid(self) -> bool:
        """True when the try is not a model error: its answer, stated or copied, validated and is not empty."""
        return self.status in ("accepted", "rejected")


@dataclass
class AnswerTries:
    """The tries of one council answer, as generate_batch_with_retries returns them.

    Attributes:
        tries: The tries in order: tries[r] was sampled with retry index r. Retries stop at
            the first accepted try, so only the last try can be accepted.
    """
    tries: list[AnswerTry]

    @property
    def accepted(self) -> bool:
        """True when the last try was accepted.

        False only when the caller rejected every valid try, such as a simulated-user
        answer that still leaks after its last try.
        """
        return self.tries[-1].status == "accepted"

    @property
    def response(self) -> BaseModel:
        """The response of the accepted try.

        An answer that was never accepted has no such response. Its caller applies its own
        rule to tries instead, such as the simulated user's fallback to the least-leaking answer.
        """
        assert self.accepted, "No try was accepted: the caller must apply its own rule to the tries."
        return cast(BaseModel, self.tries[-1].answer.response)


# How many answers the retry log line and the message of NoValidAnswerError list; the error keeps all of them
_LISTED_FAILURES = 10
# How many failed answers the message of NoValidAnswerError shows with their last copy and
# free answer, and how many characters of each. An empty required field is a model error and the
# likeliest stop, so the operator must see which field was empty.
_SHOWN_LAST_TRIES = 3
_SHOWN_CHARS = 300


def _answer_label(answer_idx: int, samples_per_prompt: int) -> str:
    """Name one answer of a call by its prompt, and by its sample when a prompt has several."""
    label = f"prompt {answer_idx // samples_per_prompt}"
    return label + (f" sample {answer_idx % samples_per_prompt}" if samples_per_prompt > 1 else "")


def _listed(items: list[str]) -> str:
    """Join the first _LISTED_FAILURES items and count the rest, so that a long list stays readable."""
    more = f" and {len(items) - _LISTED_FAILURES} more" if len(items) > _LISTED_FAILURES else ""
    return "; ".join(items[:_LISTED_FAILURES]) + more


def _shown(text: str | None) -> str:
    """Quote a text for an error message, cut to _SHOWN_CHARS characters."""
    if text is None:
        return "None"
    return repr(text if len(text) <= _SHOWN_CHARS else text[:_SHOWN_CHARS] + "...")


def _last_try_text(answer: AnswerTries) -> str:
    """Show the copy and the free answer of an answer's last try, and name the copy's empty text fields.

    The copy is cut to _SHOWN_CHARS characters, so the long copy of a question writer could
    hide the field that was empty. The names of the empty fields are therefore listed apart.
    A failed copy has no response, so its text is shown as the engine wrote it.
    """
    last = answer.tries[-1].answer
    if last.response is None:
        return f"failed copy {_shown(last.copy_text)}, free answer {_shown(last.free_answer)}"
    dumped = last.response.model_dump()
    empty_fields = ([name for name, value in dumped.items() if isinstance(value, str) and not value.strip()]
                    if isinstance(dumped, dict) else [])
    empty_text = f", empty fields {empty_fields}" if empty_fields else ""
    source = "stated answer" if last.status == "stated" else "copy"
    return f"{source} {_shown(last.response.model_dump_json())}{empty_text}, free answer {_shown(last.free_answer)}"


class NoValidAnswerError(RuntimeError):
    """A council call left an answer without a valid try after MAX_TRIES tries, so the run stops.

    Attributes:
        model_name: The model that answered.
        stage: The stage tag of the call (see Model.log_tag), or None outside one.
        failed: The status of each try of each failed answer, by the answer's index in the
            call. Answer i belongs to prompt i // samples_per_prompt.
        failed_tries: The tries of each failed answer, by the same index, with their copies
            and free answers.
        samples_per_prompt: The number of answers per prompt in the call.
    """

    def __init__(self, model_name: str, stage: str | None, failed_tries: dict[int, AnswerTries],
                 answer_count: int, samples_per_prompt: int):
        self.model_name: str = model_name
        self.stage: str | None = stage
        self.failed_tries: dict[int, AnswerTries] = failed_tries
        self.failed: dict[int, list[TryStatus]] = {
            idx: [answer_try.status for answer_try in answer.tries] for idx, answer in failed_tries.items()
        }
        self.samples_per_prompt: int = samples_per_prompt
        listed = _listed([f"{_answer_label(idx, samples_per_prompt)} ({', '.join(statuses)})"
                          for idx, statuses in self.failed.items()])
        last_tries = "; ".join(f"{_answer_label(idx, samples_per_prompt)}: {_last_try_text(answer)}"
                               for idx, answer in list(failed_tries.items())[:_SHOWN_LAST_TRIES])
        # A resume repeats the same seeds, so it fails the same way unless something changes
        super().__init__(
            f"Stage '{stage}': {len(failed_tries)} of {answer_count} answers of {model_name} have no valid try "
            f"after {MAX_TRIES} tries: {listed}. Last try of {last_tries}. "
            f"Every council answer must be valid, so the run stops. "
            f"A resume repeats the same seeds, so it would most likely fail the same way. If the failed "
            f"copies reached their allowance (the adapter logs \"reached its length limit\"), a larger "
            f"--copy_max_tokens can help, but the run settings then differ, so the run must start again. "
            f"Any other cause, an empty answer or a copy that does not validate, needs a look first."
        )


# The stage tag and the sampling override of each model, per thread (see Model.log_tag and
# Model.sampling_override), keyed by (id(model), name). The entries live only inside their context
# managers, so a key never outlives its model.
_THREAD_STATE = threading.local()


def _thread_values() -> dict[tuple[int, str], Any]:
    values = getattr(_THREAD_STATE, "values", None)
    if values is None:
        values = _THREAD_STATE.values = {}
    return values


class Model(ABC):
    """A model in any role: tested system, simulated-user council member, feedback grader, writer or validator.

    An adapter implements answer_batch, which answers each prompt in the protocol's two steps (a free answer, then a
    copy into the request's JSON format) and returns one ConstrainedAnswer per output. Council calls go through
    generate_batch_with_retries, which samples a failed answer again; a tested system's call has one try.
    init() and close() load and free the model, and keep_alive() keeps it loaded across calls. The adapters are in
    models/model_vllm.py, models/model_openai_compatible.py and models/model_provider_api.py.
    """

    def __init__(self, model_name: str, sampling_kwargs: dict | None = None):
        """
        Args:
            sampling_kwargs: The sampling values of the free step, as vLLM SamplingParams keys
                (see utils.model_configs.resolve_sampling). "seed" is the base seed of every
                request, and "n" the number of samples per prompt. sampling_override changes
                some of these values for the calls inside it.
        """
        self.model_name: str = model_name
        self.sampling_kwargs: dict | None = sampling_kwargs
        self._initialized: bool = False
        # A counter, not a flag, so that a nested keep_alive does not close
        # the model while an outer one still needs it.
        self._keep_alive_depth: int = 0
        self._log_tag = None

    # The stage tag and the sampling values are read through these properties, because one model
    # instance can serve several validation stages at once, each in its own thread
    # (ABISS_PARALLEL_STAGES, models.parallel): each thread sees the tag and the override that it set.
    @property
    def _log_tag(self) -> str | None:
        """The stage tag of this thread's calls: the tag that this thread set (log_tag), else the latest tag that is
        still set in any thread, else the model's own tag."""
        values = _thread_values()
        key = (id(self), "log_tag")
        if key in values:
            return values[key]
        active: list[tuple[object, str]] = self.__dict__.get("_active_log_tags") or []
        return active[-1][1] if active else self.__dict__.get("_shared_log_tag")

    @_log_tag.setter
    def _log_tag(self, stage: str | None) -> None:
        self._shared_log_tag = stage

    @property
    def sampling_kwargs(self) -> dict | None:
        """The sampling values of this thread's calls: this thread's sampling_override, else the model's own values.

        An override holds only in the thread that set it, so Stage 6's seed offset never reaches a
        stage that runs at the same time on the same model in another thread.
        """
        values = _thread_values()
        key = (id(self), "sampling")
        return values[key] if key in values else self.__dict__.get("_sampling_kwargs")

    @sampling_kwargs.setter
    def sampling_kwargs(self, sampling_kwargs: dict | None) -> None:
        self._sampling_kwargs = sampling_kwargs

    def init(self):
        """Initialize the model. No-op if already initialized."""
        if self._initialized:
            return
        self._do_init()
        self._initialized = True

    def close(self):
        """Close the model. No-op inside keep_alive or if not initialized."""
        if not self._initialized or self._keep_alive_depth > 0:
            return
        self._do_close()
        self._initialized = False

    @contextmanager
    def keep_alive(self):
        """Context manager that keeps the model loaded across multiple operations.

        While inside the context, calls to close() are no-ops, preventing
        redundant GPU unload/reload cycles between sequential stages.
        The model closes when the outermost context exits.
        """
        self.init()
        self._keep_alive_depth += 1
        try:
            yield
        finally:
            self._keep_alive_depth -= 1
            self.close()

    @contextmanager
    def sampling_override(self, **values: Any):
        """Context manager that replaces some sampling values for the calls inside it and restores the others.

        The adapters read sampling_kwargs at every call, so the values hold for these calls only,
        also when one of them raises.
        """
        thread_values = _thread_values()
        key = (id(self), "sampling")
        had, previous = key in thread_values, thread_values.get(key)
        thread_values[key] = {**(self.sampling_kwargs or {}), **values}
        try:
            yield
        finally:
            if had:
                thread_values[key] = previous
            else:
                thread_values.pop(key, None)

    @contextmanager
    def log_tag(self, stage: str):
        """Context manager that tags this model's usage records with a pipeline stage.

        Nested contexts restore the outer stage when they exit. The tag holds for the calls of
        this thread; a thread that set none sees the latest tag set, as a single thread always does.
        """
        thread_values = _thread_values()
        key = (id(self), "log_tag")
        had, previous = key in thread_values, thread_values.get(key)
        thread_values[key] = stage
        # The tags set and not yet restored, in order, for a thread that set none
        entry = (object(), stage)
        self.__dict__.setdefault("_active_log_tags", []).append(entry)
        try:
            yield
        finally:
            if had:
                thread_values[key] = previous
            else:
                thread_values.pop(key, None)
            self._active_log_tags.remove(entry)

    @abstractmethod
    def _do_init(self):
        raise NotImplementedError("This method should be implemented in a subclass.")

    @abstractmethod
    def _do_close(self):
        raise NotImplementedError("This method should be implemented in a subclass.")

    @abstractmethod
    def answer_batch(self,
                     prompts: list[str] | list[list[dict[str, str]]],
                     constraints: list[type[BaseModel]],
                     retry_index: int = 0,
                     sample_index: int | None = None) -> list[ConstrainedAnswer]:
        """Answer each prompt with a JSON object that follows its own constraint.

        Each call answers once. The tested systems call this method directly, and council
        calls go through generate_batch_with_retries, which passes retry_index and
        sample_index for its retries. So an adapter that writes one trace line per answer
        here covers every model call of both pipelines.

        Sample i of a prompt's try r samples with the seed base + r * n + i, where base is
        sampling_kwargs["seed"] and n is sampling_kwargs["n"]. With one sample per prompt
        this is the base seed + r. With several samples, no retry repeats the
        seed of another sample of the same prompt, because vLLM seeds the i-th sample of a
        request with that request's seed + i.

        Args:
            prompts: The prompts, as strings or as conversations.
            constraints: One Pydantic class per prompt. It may differ between prompts, for
                example a class built for one request, or a RootModel over a union of
                classes when the answer may take one of several forms.
            retry_index: 0 for a first try, r for the r-th retry of these prompts.
            sample_index: None draws all n samples of each prompt. An index i draws only the
                i-th of them, as one sample, which is how a retry samples one failed sample again.

        Returns:
            n answers per prompt, in prompt order, where n is sampling_kwargs["n"] (1 by
            default), or one answer per prompt when sample_index is set. Answer i belongs to
            prompt i // n.

        Raises:
            ValueError: If a request does not fit the model's context. It is never skipped
                or retried, because a retry cannot shorten a prompt.
        """
        raise NotImplementedError("This method should be implemented in a subclass.")

    def generate_batch_with_retries(self,
                                    prompts: list[str] | list[list[dict[str, str]]],
                                    constraints: list[type[BaseModel]],
                                    is_empty: Callable[[BaseModel], bool] | None = None,
                                    accept: Callable[[int, BaseModel], bool] | None = None) -> list[AnswerTries]:
        """Answer each prompt as a council call: every answer that is not accepted is sampled again.

        A try is valid when its answer, stated or copied, validated and, if
        is_empty is given, is not empty. A valid try is accepted when it passes accept, if
        given. Each answer whose latest try is not accepted is sampled again with retry index
        1, then 2, so the free step, and the copy when it is needed, run again with a new seed.
        With several samples per prompt, only the failed sample is sampled again (see answer_batch).
        A request that does not fit the context raises in the adapter and is not retried.

        Args:
            prompts: The prompts, as strings or as conversations.
            constraints: One Pydantic class per prompt (see answer_batch).
            is_empty: Tells whether a validated response holds an empty answer, which is a
                model error. Only callers whose answer is free text need it.
            accept: The caller's rule: accept(prompt_index, response) is False for a valid
                response that must be sampled again, such as a leaking simulated-user answer.
                It is not a model error, so it never raises.

        Returns:
            The tries of each answer: n per prompt, in prompt order, where n is
            sampling_kwargs["n"] (1 by default). Answer i belongs to prompt i // n. Every
            answer has at least one valid try. Without accept, every answer is accepted, and
            AnswerTries.response gives its response. With accept, an answer whose valid tries
            were all rejected comes back unaccepted, and the caller applies its own fallback.

        Raises:
            NoValidAnswerError: If an answer has no valid try after MAX_TRIES tries.
            ValueError: From the adapter, unchanged, if a request of any try does not fit the
                context or its chat template fails.
        """
        assert len(prompts) == len(constraints), "Number of prompts must match number of constraints."
        n: int = (self.sampling_kwargs or {}).get("n", 1)

        def try_of(answer_idx: int, answer: ConstrainedAnswer) -> AnswerTry:
            if answer.response is None:
                return AnswerTry(answer, "copy_failed")
            if is_empty is not None and is_empty(answer.response):
                return AnswerTry(answer, "empty")
            if accept is not None and not accept(answer_idx // n, answer.response):
                return AnswerTry(answer, "rejected")
            return AnswerTry(answer, "accepted")

        answers = self.answer_batch(prompts, constraints)
        assert len(answers) == len(prompts) * n, \
            f"Expected {n} answers per prompt, got {len(answers)} for {len(prompts)} prompts."
        results: list[AnswerTries] = [AnswerTries(tries=[try_of(idx, answer)]) for idx, answer in enumerate(answers)]

        for retry_index in range(1, MAX_TRIES):
            to_retry = [idx for idx, result in enumerate(results) if not result.accepted]
            if not to_retry:
                break
            # The answers are named by their place in the whole batch. A retry call holds only the
            # retried prompts of one sample index, in this order, and the adapter's warnings and
            # errors count prompts within that call.
            causes = Counter(results[idx].tries[-1].status for idx in to_retry)
            logger.info("Stage '%s': %d of %d answers of %s are sampled again with retry index %d (%s): %s",
                        self._log_tag, len(to_retry), len(results), self.model_name, retry_index,
                        ", ".join(f"{count} {status}" for status, count in sorted(causes.items())),
                        _listed([_answer_label(idx, n) for idx in to_retry]))
            # Each sample of a prompt has its own seed, so each sample index is one call
            for sample_index in sorted({idx % n for idx in to_retry}):
                retried = [idx for idx in to_retry if idx % n == sample_index]
                retried_prompts = cast(list[str] | list[list[dict[str, str]]], [prompts[idx // n] for idx in retried])
                retry_answers = self.answer_batch(
                    retried_prompts, [constraints[idx // n] for idx in retried],
                    retry_index=retry_index, sample_index=sample_index)
                assert len(retry_answers) == len(retried), "A retry draws one sample per prompt."
                for idx, answer in zip(retried, retry_answers):
                    results[idx].tries.append(try_of(idx, answer))

        failed: dict[int, AnswerTries] = {
            idx: result for idx, result in enumerate(results)
            if not any(answer_try.valid for answer_try in result.tries)
        }
        if failed:
            raise NoValidAnswerError(self.model_name, self._log_tag, failed, len(results), n)
        return results

    def as_conversations(self, prompts: list[str] | list[list[dict[str, str]]]) -> list[list[dict[str, str]]]:
        """
        Converts a single string prompt into a conversation format expected by the model if needed.
        """
        if not prompts:
            return []
        if not isinstance(prompts[0], str) and isinstance(prompts[0], list):
            return cast(list[list[dict[str, str]]], prompts)

        prompts = cast(list[str], prompts)
        return [[{"role": "user", "content": prompt}] for prompt in prompts]
