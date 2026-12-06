"""vLLM adapter: each request is answered in two steps, a free answer and a greedy copy into its format.

1. Free step. LLM.chat renders the conversation with the model's chat template and its
   defaults, and samples with the model's resolved values, the role's budget as max_tokens
   and the seed of the try (see Model.answer_batch).
2. Copy step. The engine continues that same answer on tokens, with no new prompt: one token
   prompt holds the free request's prompt token IDs, its output token IDs and a suffix, and
   the JSON is decoded greedily under the request's format (_continue). After a normal end,
   the trailing end-of-turn tokens are dropped and a newline follows. An output that ended
   inside its reasoning, usually because the budget cut it, gets the reasoning's closing
   marker and a newline, so the JSON comes from the reasoning (a forced closure). Any other
   cut output stays as it is and a newline follows. A copy that runs out of its allowance or
   does not validate gives no response, and is logged; a council call samples such an
   answer again (Model.generate_batch_with_retries).

A finished free answer that ends with a JSON object that fits the request's format is the
answer, and no copy runs for it (status "stated"; the rule is parse_stated_answer in
models/stated_answer.py). A model without reasoning has no reasoning to copy from, so its
copy would write a second answer after its finished turn.

A copy request that has no room in the context for its whole allowance raises a ValueError
before it is sent (_check_copy_length), and vLLM itself refuses a free request that does not
fit. Neither is skipped or retried, because a retry cannot shorten a prompt: the operator
raises the context and resumes the run.

How a model's reasoning closes and how its turn ends is read on token IDs from the model's
own files: the paired single-token markers of its tokenizer (REASONING_MARKERS, or the
model's pair in MODEL_REASONING_MARKERS) and the end-of-turn tokens that vLLM stops on. A
model whose files do not fit gets an entry in REASONING_OVERRIDES, as GPT-OSS does; the
tables are in utils/model_configs.py. The copy is
compact JSON because the engine setting structured_outputs_config sets
disable_any_whitespace (utils.model_configs.get_engine_kwargs), which vLLM v0.32.0 reads
only from the engine, not from a request.

When a trace log is set (utils.run_records.write_trace_records), each answer gets one line: the
whole free output decoded with its special tokens, so that the reasoning and its markers stay
visible, the stated answer, and the copy as the engine wrote it, also when it failed. The
prompt's text is not written, only a hash of its token IDs (_prompt_sha256).

Sleep levels. By default, close() shuts the engine down and the next init() starts a new
one. With a sleep level, close() puts the engine to sleep with vLLM's sleep mode and the next
init() wakes it: level 1 keeps the weights in pinned host memory, level 2 discards them and
reads them again from the model's files. Both keep the engine process with its compiled and
CUDA graphs. The level is a setting of the machine, because it needs host memory, and level 1
changes only the speed: after a level-1 wake-up the weights are the same, and sleeping clears the
prefix cache. Level 2 suits only BF16 models, because its in-place reload fails for quantized
ones. Instances whose model, engine settings and level are equal share one engine
(_SLEEPING_ENGINES), which sleeps when the last of them closes. The usage log records each
sleep and wake-up with its time.

Concurrent callers. With ABISS_PARALLEL_STAGES=1 (models.parallel.parallel_stages), several validation
stages call one engine from different threads at once, and vLLM's offline LLM is not thread-safe. The free
step's LLM.chat and the copy step's LLM.generate then go through the engine's RequestMerger
(models.parallel), which merges the calls that arrive together into one engine call, with each request's own
SamplingParams, and gives each caller its own outputs. Everything else of a call stays in its caller's
thread, so the usage log keeps one "free" and one "copy" record per caller call, with the caller's stage
tag (Model.log_tag is per thread), and the trace log one line per answer. A caller's elapsed_s then
counts its wait in the merger too, and the calls that one merged engine call served overlap in time.
Without the switch, both steps call the engine directly, as before.
"""
import atexit
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ValidationError
from vllm import LLM
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
import torch

from .model import ConstrainedAnswer, CopyStatus, Model, TokenCounts
from .parallel import RequestMerger, parallel_stages
from utils.run_records import trace_log_path, write_trace_records, write_usage_record
# The stated-answer rule is shared with the other backends, so it lives in a module without vLLM
from .stated_answer import parse_stated_answer
from utils.model_configs import (
    DEFAULT_COPY_MAX_TOKENS,
    MODEL_REASONING_MARKERS,
    REASONING_MARKERS,
    REASONING_OVERRIDES,
    SLEEP_LEVELS,
    model_folder_name,
)


logger = logging.getLogger(__name__)


class TokenizerLike(Protocol):
    """The tokenizer methods that the adapter uses. Hugging Face and vLLM tokenizers have them."""
    eos_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str: ...


@dataclass(frozen=True)
class ReasoningMarkers:
    """Token IDs that show where a model's reasoning ends.

    Attributes:
        open_id: The single-token opening marker of the general path. None for an
            override, where only the answer header shows that the reasoning closed.
        answer_header: The token IDs of the closing marker in the general path, after
            which the stated answer starts, or the start of the answer header of an
            override, such as GPT-OSS's "<|channel|>final".
        header_end: None in the general path. For an override, the token IDs that end the
            answer header, such as "<|message|>": the stated answer starts after the first
            of them that follows the last answer_header.
        closure: The token IDs that close a reasoning before the copy (a forced closure).
    """
    open_id: int | None
    answer_header: tuple[int, ...]
    header_end: tuple[int, ...] | None
    closure: tuple[int, ...]


def _encode(tokenizer: TokenizerLike, text: str) -> list[int]:
    """Encode a text as the engine does inside a rendered prompt, without adding special tokens."""
    return list(tokenizer.encode(text, add_special_tokens=False))


def read_reasoning_markers(tokenizer: TokenizerLike, model_name: str) -> ReasoningMarkers | None:
    """Read how a model's reasoning closes from its tokenizer.

    A model listed in REASONING_OVERRIDES uses its override, encoded with its own
    tokenizer. Otherwise the model reasons with paired markers when its tokenizer encodes
    both of them as single tokens: its pair in MODEL_REASONING_MARKERS, or REASONING_MARKERS.

    Returns:
        The markers, or None for a model that has no reasoning to close.
    """
    override = REASONING_OVERRIDES.get(model_folder_name(model_name))
    if override is not None:
        return ReasoningMarkers(open_id=None,
                                answer_header=tuple(_encode(tokenizer, override.answer_header)),
                                header_end=tuple(_encode(tokenizer, override.header_end)),
                                closure=tuple(_encode(tokenizer, override.closure)))
    opening, closing = MODEL_REASONING_MARKERS.get(model_folder_name(model_name), REASONING_MARKERS)
    open_ids = _encode(tokenizer, opening)
    close_ids = _encode(tokenizer, closing)
    if len(open_ids) != 1 or len(close_ids) != 1:
        return None
    return ReasoningMarkers(open_id=open_ids[0], answer_header=tuple(close_ids), header_end=None,
                            closure=tuple(close_ids))


def read_end_of_turn_ids(tokenizer: TokenizerLike, generation_config: dict[str, Any] | None) -> frozenset[int]:
    """Read the tokens that end a model's turn, which are the tokens that vLLM stops on.

    Args:
        tokenizer: The model's tokenizer, whose eos token is one of them.
        generation_config: The generation config that vLLM uses, whose eos_token_id is an
            int or a list. vLLM reads it from generation_config.json, or builds it from
            config.json when the model has no such file.
    """
    ids: set[int] = set()
    eos = (generation_config or {}).get("eos_token_id")
    if isinstance(eos, int):
        ids.add(eos)
    elif isinstance(eos, list):
        ids.update(eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return frozenset(ids)


def _find(tokens: Sequence[int], pattern: Sequence[int], first: int = 0) -> int:
    """Return the start of the first occurrence of pattern in tokens at or after first, or -1.

    The search jumps between occurrences of the pattern's first token with list.index,
    which is fast enough for prompts of thousands of tokens in every request.
    """
    tokens, pattern = list(tokens), list(pattern)
    position = first
    while True:
        try:
            position = tokens.index(pattern[0], position)
        except ValueError:
            return -1
        if tokens[position:position + len(pattern)] == pattern:
            return position
        position += 1


def _rfind(tokens: Sequence[int], pattern: Sequence[int]) -> int:
    """Return the start of the last occurrence of pattern in tokens, or -1."""
    position = _find(list(tokens)[::-1], list(pattern)[::-1])
    return -1 if position == -1 else len(tokens) - position - len(pattern)


def answer_start(markers: ReasoningMarkers, output_ids: Sequence[int]) -> int:
    """Return where the stated answer starts in a free output, or -1 when the output holds no complete answer header.

    General path: after the last closing marker. Override: after the first header_end
    that follows the last answer_header.
    """
    header_start = _rfind(output_ids, markers.answer_header)
    if header_start == -1:
        return -1
    header_stop = header_start + len(markers.answer_header)
    if markers.header_end is None:
        return header_stop
    end_start = _find(output_ids, markers.header_end, header_stop)
    return -1 if end_start == -1 else end_start + len(markers.header_end)


def ends_inside_reasoning(markers: ReasoningMarkers | None, prompt_ids: Sequence[int], output_ids: Sequence[int]) -> bool:
    """Return True when a free output ended inside its reasoning.

    General path: the last opening marker in prompt + output comes after the last closing
    marker. Qwen3.5's template writes the opening marker into the prompt, so its output
    holds only the closing one. Override: the output holds no complete answer header.
    """
    if markers is None:
        return False
    if markers.open_id is None:
        return answer_start(markers, output_ids) == -1
    tokens = list(prompt_ids) + list(output_ids)
    return _rfind(tokens, (markers.open_id,)) > _rfind(tokens, markers.answer_header)


@dataclass
class _Continuation:
    """The copy request built from one free output.

    prompt_token_ids is the free prompt + the free output + the suffix. free_answer is the
    stated answer (see ConstrainedAnswer.free_answer).
    """
    prompt_token_ids: list[int]
    forced_closure: bool
    free_answer: str | None


def _prompt_sha256(prompt_token_ids: Sequence[int]) -> str:
    """Hash the token IDs of a free request's prompt for its trace lines.

    The IDs are written in decimal, joined by commas, and hashed with SHA-256. A prompt
    rebuilt later and rendered with the same chat template and tokenizer gives the same
    hash, so a trace line can be joined to its prompt without keeping the prompt's text.
    """
    return hashlib.sha256(",".join(str(token_id) for token_id in prompt_token_ids).encode()).hexdigest()


def _token_counts(free_request: Any, free_output: Any, copy_request: Any | None) -> TokenCounts:
    """Count one answer's tokens from vLLM's request outputs of its free step and its copy.

    free_request is shared by the n samples of a prompt, so each of their answers repeats
    its input counts. With n samples, vLLM 0.32.0 reports the num_cached_tokens of the sample
    that finished last. num_cached_tokens is None when the engine does not report it.
    copy_request is None when the stated answer already fit the format, so no copy ran:
    its copy counts are then 0, and its cached count None.
    """
    return TokenCounts(
        free_input_tokens=len(free_request.prompt_token_ids),
        free_cached_input_tokens=getattr(free_request, "num_cached_tokens", None),
        free_output_tokens=len(free_output.token_ids),
        copy_input_tokens=len(copy_request.prompt_token_ids) if copy_request is not None else 0,
        copy_cached_input_tokens=getattr(copy_request, "num_cached_tokens", None) if copy_request is not None else None,
        copy_output_tokens=len(copy_request.outputs[0].token_ids) if copy_request is not None else 0,
    )


@dataclass
class _CallUsage:
    """Token counts and time of one call ("free" or "copy") over the chunks of one batch."""
    requests: int = 0
    input_tokens: int = 0
    # The longest request of the call, which shows how much context each model needs
    max_input_tokens: int = 0
    cached_input_tokens: int | None = None
    output_lengths: list[int] = field(default_factory=list)
    finish_reasons: Counter[str] = field(default_factory=Counter)
    elapsed_s: float = 0.0

    def add_outputs(self, request_outputs: list[Any], elapsed_s: float) -> None:
        """Add the counts of one engine call. They come from vLLM's request outputs, so the cost estimate uses exact numbers."""
        self.requests += len(request_outputs)
        self.elapsed_s += elapsed_s
        for request_output in request_outputs:
            self.input_tokens += len(request_output.prompt_token_ids)
            self.max_input_tokens = max(self.max_input_tokens, len(request_output.prompt_token_ids))
            num_cached_tokens = getattr(request_output, "num_cached_tokens", None)
            if num_cached_tokens is not None:
                self.cached_input_tokens = (self.cached_input_tokens or 0) + num_cached_tokens
            for output in request_output.outputs:
                self.output_lengths.append(len(output.token_ids))
                self.finish_reasons[str(output.finish_reason)] += 1


@dataclass
class _FreeOutput:
    """One output of a free step: its place in the call (prompt out_idx // samples), its copy request and vLLM's outputs."""
    out_idx: int
    continuation: _Continuation
    free_request: Any
    free_output: Any


@dataclass
class _Call:
    """One call of answer_batch: its settings, its usage and its counts.

    The counts go into the call's usage records (see ModelVLLM._write_usage_record).
    """
    constraints: list[type[BaseModel]]
    samples: int
    retry_index: int
    sample_index: int | None
    seed: int
    free_usage: _CallUsage = field(default_factory=_CallUsage)
    copy_usage: _CallUsage = field(default_factory=_CallUsage)
    forced_closures: int = 0
    early_closures: int = 0
    failed_copies: int = 0
    # Answers whose stated answer already fit the format, so no copy ran
    stated_answers: int = 0
    # Those of them that left out a field that allows only null
    stated_left_out_nulls: int = 0

    # The copy's format of each constraint: its own COPY_GRAMMAR when it has one (the tested
    # systems' one-action formats, whose action may not be empty), else its JSON schema
    copy_formats: dict[type[BaseModel], dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        self.copy_formats = {
            constraint: ({"grammar": grammar} if isinstance(grammar := getattr(constraint, "COPY_GRAMMAR", None), str)
                         else {"json": constraint.model_json_schema()})
            for constraint in set(self.constraints)}


@dataclass
class _Engine:
    """One vLLM engine and the facts that the adapter reads once from its model's files."""
    llm: LLM
    tokenizer: TokenizerLike
    reasoning_markers: ReasoningMarkers | None
    end_of_turn_ids: frozenset[int]
    newline_ids: list[int]
    max_model_len: int
    sleep_level: int | None
    asleep: bool = False
    # The ModelVLLM instances that use the engine now: initialized and not yet closed
    users: int = 0
    # Merges the calls of concurrent stages (ABISS_PARALLEL_STAGES); built at the first such call
    merger: RequestMerger | None = None


# Guards the lazy creation of each engine's merger, which two stages' first calls could race for
_MERGER_LOCK = threading.Lock()


def _engine_merger(engine: _Engine) -> RequestMerger:
    """Return the engine's RequestMerger, built at its first use."""
    with _MERGER_LOCK:
        if engine.merger is None:
            llm = engine.llm

            def run(kind: str, inputs: list[Any], params: Any) -> list[Any]:
                if kind == "chat":
                    return llm.chat(messages=inputs, sampling_params=params, use_tqdm=True)  # type: ignore[arg-type]
                return llm.generate(inputs, params, use_tqdm=True)

            engine.merger = RequestMerger(run)
        return engine.merger


# Engines kept between uses under a sleep level, by _engine_key. Instances whose model, engine
# settings and level are equal share one engine, so that a model that both writes and validates,
# or that is both a council member and a tested system, holds its weights only once. Two
# instances never use the engine at the same time, because every pipeline closes one model
# before it opens the next, except the validation stages that run at once (ABISS_PARALLEL_STAGES),
# whose calls the engine's merger serializes.
_SLEEPING_ENGINES: dict[str, _Engine] = {}

# The engine setting (from an engine-overrides file) that names the GPUs of one model's engine, as CUDA_VISIBLE_DEVICES
# does; ABISS reads it, vLLM never sees it
VISIBLE_DEVICES_KEY = "cuda_visible_devices"


def _engine_key(model_name: str, model_kwargs: dict | None, sleep_level: int) -> str:
    """The key under which instances share one sleeping engine.

    A local model is keyed by its resolved folder, so that every spelling of one path shares the
    engine; a hub id is keyed by its name.
    """
    model = os.path.realpath(model_name) if os.path.exists(model_name) else model_name
    return json.dumps({"model": model, "engine": model_kwargs or {}, "sleep_level": sleep_level},
                      sort_keys=True, default=str)


def shutdown_sleeping_engines() -> None:
    """Shut down every engine kept under a sleep level. It runs when the process exits."""
    for key, engine in list(_SLEEPING_ENGINES.items()):
        try:
            engine.llm.llm_engine.engine_core.shutdown()
        except Exception as error:  # the process is ending, so a failed shutdown is only logged
            logger.warning("Shutting down the sleeping engine of %s failed: %r", key, error)
        del _SLEEPING_ENGINES[key]


atexit.register(shutdown_sleeping_engines)


class ModelVLLM(Model):
    """A model on a local vLLM engine, the paper's adapter in every role.

    build_model (models/api_backends.py) creates it with the model's engine settings
    (utils.model_configs.get_engine_kwargs) and its sampling values. answer_batch runs the free step with LLM.chat and
    continues each output on its token IDs for the copy, as the module docstring describes; a request that does not
    fit the context stops the run. With a sleep level, the instances of one model share one sleeping engine.
    """

    def __init__(self,
                 model_name: str,
                 sampling_kwargs: dict | None = None,
                 model_kwargs: dict | None = None,
                 max_batch_size: int = 10000,
                 copy_max_tokens: int = DEFAULT_COPY_MAX_TOKENS,
                 sleep_level: int | None = None):
        """
        Args:
            sampling_kwargs: The free-step sampling values (see Model). They must hold
                max_tokens, the role's budget (vLLM's default is 16 tokens), and seed, the
                base seed. utils.model_configs.resolve_sampling returns both.
            copy_max_tokens: The token allowance of each copy into the format.
            sleep_level: None shuts the engine down at each close(). 1 or 2 puts it to sleep
                at that level of vLLM's sleep mode and wakes it at the next init() (see the
                module docstring).

            model_kwargs: The engine settings (utils.model_configs.get_engine_kwargs).
            max_batch_size: The most prompts that one free call sends.

        A copy request whose prompt plus copy_max_tokens exceeds max_model_len raises a
        ValueError before its call is sent, so a copy is never cut by the context. vLLM itself
        rejects a free request that leaves no room for one output token.

        Raises:
            ValueError: If sampling_kwargs lacks max_tokens or seed, or if sleep_level is not
                None or one of SLEEP_LEVELS.
        """
        super().__init__(model_name, sampling_kwargs)
        self.model_kwargs: dict | None = model_kwargs
        self.max_batch_size: int = max_batch_size
        missing = [key for key in ("max_tokens", "seed") if (sampling_kwargs or {}).get(key) is None]
        if missing:
            raise ValueError(f"{model_name}: sampling_kwargs must set {' and '.join(missing)} "
                             f"(see utils.model_configs.resolve_sampling).")
        if sleep_level is not None and sleep_level not in SLEEP_LEVELS:
            raise ValueError(f"{model_name}: the sleep level must be None or one of {SLEEP_LEVELS}, got {sleep_level!r}.")
        self.copy_max_tokens: int = copy_max_tokens
        self.sleep_level: int | None = sleep_level
        self._engine: _Engine | None = None

    def _do_init(self):
        if self.sleep_level is None:
            engine = self._start_engine()
        else:
            key = _engine_key(self.model_name, self.model_kwargs, self.sleep_level)
            engine = _SLEEPING_ENGINES.get(key)
            if engine is None:
                engine = _SLEEPING_ENGINES[key] = self._start_engine()
            elif engine.asleep:
                self._wake_up(engine)
            engine.users += 1
        self._engine = engine
        self.model: LLM = engine.llm
        self.max_model_len: int = engine.max_model_len
        self.tokenizer: TokenizerLike = engine.tokenizer
        self.reasoning_markers: ReasoningMarkers | None = engine.reasoning_markers
        self.end_of_turn_ids: frozenset[int] = engine.end_of_turn_ids
        self.newline_ids: list[int] = engine.newline_ids

    def _start_engine(self) -> _Engine:
        """Start a vLLM engine for this model, read its markers and log the load."""
        start = time.perf_counter()
        engine_kwargs: dict[str, Any] = dict(self.model_kwargs or {})
        if self.sleep_level is not None:
            engine_kwargs["enable_sleep_mode"] = True
        # An engine-overrides entry may pin a model to some GPUs ("cuda_visible_devices": "1"), so that the models of
        # an all-awake council each run on their own GPU at tensor parallel 1: vLLM's engine processes read
        # CUDA_VISIBLE_DEVICES when they start, so it holds only while this engine starts
        devices = engine_kwargs.pop(VISIBLE_DEVICES_KEY, None)
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        if devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(devices)
        try:
            llm = LLM(model=self.model_name, trust_remote_code=True, **engine_kwargs)
        finally:
            if devices is not None:
                if previous is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = previous

        # How the reasoning closes and how a turn ends, read from the model's files.
        # The end-of-turn tokens come from the generation config that vLLM itself stops on,
        # which vLLM builds from config.json when generation_config.json is missing.
        tokenizer: TokenizerLike = llm.get_tokenizer()
        engine = _Engine(
            llm=llm,
            tokenizer=tokenizer,
            reasoning_markers=read_reasoning_markers(tokenizer, self.model_name),
            end_of_turn_ids=read_end_of_turn_ids(tokenizer, llm.llm_engine.model_config.try_get_generation_config()),
            newline_ids=_encode(tokenizer, "\n"),
            max_model_len=llm.llm_engine.model_config.max_model_len,
            sleep_level=self.sleep_level,
        )

        # Load time is logged apart from inference time. The markers, end-of-turn
        # tokens and newline tokens are logged so that they can be checked for each model.
        load_seconds = time.perf_counter() - start
        logger.info("Loaded %s in %.1f s; reasoning markers %s, end-of-turn tokens %s, newline tokens %s",
                    self.model_name, load_seconds, engine.reasoning_markers, sorted(engine.end_of_turn_ids),
                    engine.newline_ids)
        write_usage_record({
            "event": "load",
            "model": self.model_name,
            "stage": self._log_tag,
            "elapsed_s": round(load_seconds, 3),
            "max_model_len": engine.max_model_len,
            "sampling_kwargs": self.sampling_kwargs,
            "copy_max_tokens": self.copy_max_tokens,
            "reasoning_markers": asdict(engine.reasoning_markers) if engine.reasoning_markers is not None else None,
            "end_of_turn_ids": sorted(engine.end_of_turn_ids),
            "newline_ids": engine.newline_ids,
            "model_kwargs": self.model_kwargs,
            "sleep_level": self.sleep_level,
        })
        return engine

    def _put_to_sleep(self, engine: _Engine) -> None:
        """Put a shared engine to sleep at its level and log the time."""
        start = time.perf_counter()
        engine.llm.sleep(level=engine.sleep_level)
        engine.asleep = True
        self._write_sleep_record("sleep", engine, time.perf_counter() - start)

    def _wake_up(self, engine: _Engine) -> None:
        """Wake a sleeping engine and log the time.

        At level 2 the weights' memory wakes first and the weights are read again from the
        model's files, before the rest of the engine's memory wakes (vLLM's order for level 2).
        """
        start = time.perf_counter()
        if engine.sleep_level == 2:
            engine.llm.wake_up(tags=["weights"])
            engine.llm.collective_rpc("reload_weights")
        engine.llm.wake_up()
        engine.asleep = False
        self._write_sleep_record("wake", engine, time.perf_counter() - start)

    def _write_sleep_record(self, event: Literal["sleep", "wake"], engine: _Engine, seconds: float) -> None:
        logger.info("%s %s at sleep level %d in %.1f s", "Slept" if event == "sleep" else "Woke",
                    self.model_name, engine.sleep_level, seconds)
        write_usage_record({
            "event": event,
            "model": self.model_name,
            "stage": self._log_tag,
            "sleep_level": engine.sleep_level,
            "elapsed_s": round(seconds, 3),
        })

    def _check_copy_length(self, token_counts: list[int], prompt_indices: list[int], retry_index: int) -> None:
        """Raise a ValueError before a copy call is sent when a copy request has no room for its whole allowance.

        vLLM would run such a copy and cut it at the context's end, so its answer would
        depend on the prompt's length. The request is never skipped or retried, because a
        retry cannot shorten its prompt. Each such request is logged, and the error names the
        stage tag, the first rejected request with its prompt index, its token count and the
        limit, and the number of rejected requests, so that the operator can find the
        question, raise the context and resume the run.

        Args:
            token_counts: The prompt tokens of each copy request.
            prompt_indices: The index of each request's prompt in this call's prompts. In a
                retry, the call holds only the prompts that are sampled again.
            retry_index: The retry index of the call, which the error names.
        """
        room = self.copy_max_tokens
        rejected = [pos for pos, count in enumerate(token_counts) if count + room > self.max_model_len]
        if not rejected:
            return
        for pos in rejected:
            logger.error(
                "Stage '%s': the copy request of prompt %d for %s cannot run: %d prompt tokens + %d output "
                "tokens, max_model_len %d.",
                self._log_tag, prompt_indices[pos], self.model_name, token_counts[pos], room, self.max_model_len,
            )
        first = rejected[0]
        raise ValueError(
            f"Stage '{self._log_tag}', retry index {retry_index}: {len(rejected)} of {len(token_counts)} copy "
            f"requests for {self.model_name} cannot run. First: prompt {prompt_indices[first]}, "
            f"{token_counts[first]} prompt tokens + {room} output tokens, max_model_len {self.max_model_len}. "
            f"A request that does not fit the context is never skipped or retried, so the run stops. Raise the "
            f"context length (MAX_MODEL_LEN in utils/model_configs.py) and resume the run with --resume (in the "
            f"launchers RESUME=1). In a git checkout, the resume warns that the code changed."
        )

    def _continue(self, prompt_ids: Sequence[int], output_ids: Sequence[int]) -> _Continuation:
        """Build the copy request that continues one free output on tokens."""
        output = list(output_ids)
        # vLLM keeps the token that ended the turn in token_ids, so the copy drops it
        while output and output[-1] in self.end_of_turn_ids:
            output.pop()
        markers = self.reasoning_markers
        if ends_inside_reasoning(markers, prompt_ids, output):
            # A forced closure: the reasoning is closed and the copy follows directly, so
            # with no stated answer the JSON comes from the reasoning
            closure = list(cast(ReasoningMarkers, markers).closure)
            return _Continuation(list(prompt_ids) + output + closure + self.newline_ids,
                                 forced_closure=True, free_answer=None)
        # The stated answer follows the answer header; without one in the output (a model
        # without reasoning, or a template that closed the reasoning in the prompt) it is
        # the whole output
        start = max(answer_start(markers, output), 0) if markers is not None else 0
        free_answer = self.tokenizer.decode(output[start:], skip_special_tokens=True).strip()
        return _Continuation(list(prompt_ids) + output + self.newline_ids, forced_closure=False, free_answer=free_answer)

    def _parse_copy(self, output: Any, constraint: type[BaseModel], prompt_idx: int) -> BaseModel | None:
        """Validate one copy as it is, without any cleaning or repair. Log and return None on failure.

        A copy cut by its allowance is incomplete JSON, so it fails the validation too. The
        length check reserves room for the whole allowance, so the context cannot cut a copy.
        """
        try:
            return constraint.model_validate_json(output.text)
        except ValidationError as e:
            cause = (f"reached its length limit ({self.copy_max_tokens}-token allowance)"
                     if output.finish_reason == "length"
                     else f"did not validate (finish reason {output.finish_reason}: {e.errors()[0]['msg']})")
            logger.warning("Stage '%s': the copy of prompt %d for %s %s: %r",
                           self._log_tag, prompt_idx, self.model_name, cause, output.text[:300])
            return None

    def answer_batch(self,
                     prompts: list[str] | list[list[dict[str, str]]],
                     constraints: list[type[BaseModel]],
                     retry_index: int = 0,
                     sample_index: int | None = None) -> list[ConstrainedAnswer]:
        """Answer each prompt in two steps, a free answer and a greedy copy into its constraint.

        See Model.answer_batch for the arguments, the seeds and the
        order of the answers, and the module docstring for the two steps. A stated answer,
        the JSON object that ends a finished free answer, that fits its constraint is the
        answer, and no copy runs for it (see parse_stated_answer). The prompts are
        sent in chunks of max_batch_size, and each chunk's copies follow its free
        step, so the prefix cache still holds the free requests. One "free" and one "copy"
        usage record cover the whole batch, also when a copy's length check raises after
        some steps ran. Each answer also carries its own token counts (ConstrainedAnswer.tokens),
        its copy's text and, when a trace log is set, the id of its trace line.

        Raises:
            ValueError: Before a copy step is sent, if one of its requests has no room for
                its whole allowance (see _check_copy_length). vLLM itself refuses a free
                request that does not fit the context.
        """
        assert len(prompts) == len(constraints), "Number of prompts must match number of constraints."
        assert retry_index >= 0, "The retry index counts retries from 0."
        if not prompts:
            return []
        conversations = self.as_conversations(prompts)
        sampling_kwargs = cast(dict, self.sampling_kwargs)
        n: int = sampling_kwargs.get("n", 1)
        max_tokens: int = sampling_kwargs["max_tokens"]
        assert sample_index is None or 0 <= sample_index < n, f"Sample index {sample_index} is not one of {n} samples."
        # Sample i of try r has the seed base + r * n + i, the seed base + r of try r,
        # extended to n samples per prompt. vLLM seeds the i-th sample of a request with the
        # request's seed + i, so a call that draws all n samples starts at base + r * n, and a
        # retry of sample i alone starts at base + r * n + i. No retry then repeats the seed
        # of another sample of the same prompt.
        samples: int = n if sample_index is None else 1
        seed: int = sampling_kwargs["seed"] + retry_index * n + (sample_index or 0)
        call = _Call(constraints, samples, retry_index, sample_index, seed)
        free_params = SamplingParams(**{**sampling_kwargs, "n": samples, "seed": seed})

        answers: list[ConstrainedAnswer | None] = [None] * (len(prompts) * samples)
        # The usage records are written also when a copy's length check raises after earlier
        # chunks or this chunk's free step ran, so that the cost estimate counts their GPU time
        try:
            for chunk_start in range(0, len(prompts), self.max_batch_size):
                chunk = range(chunk_start, min(chunk_start + self.max_batch_size, len(prompts)))
                free = self._free_step(call, [conversations[idx] for idx in chunk], chunk, free_params)
                stated = self._stated_answers(call, free)
                # One trace line per answer keeps what its records do not: the whole free
                # output, reasoning and markers included, and the copy as the engine wrote it.
                # The lines are built only when a trace log is set, and each chunk
                # writes its lines at once.
                tracing: bool = trace_log_path() is not None
                prompt_hashes: dict[int, str] = {}
                try:
                    copies = self._copy_step(call, free, stated)
                except BaseException:
                    # The run stops before this chunk's copies (a request that does not fit the context, or an engine error). Its free
                    # outputs still reach the trace log, without a copy, so that their reasoning is
                    # kept where it helps most; no record points to these lines. An answer
                    # taken as stated needed no copy, so its line says so
                    if tracing:
                        write_trace_records([
                            self._trace_record(call, prompt_hashes, item, None,
                                               "stated" if stated[k] is not None else "not_run",
                                               _token_counts(item.free_request, item.free_output, None)
                                               if stated[k] is not None else None)
                            for k, item in enumerate(free)])
                    raise
                traced: list[tuple[int, dict[str, Any]]] = []
                for k, item in enumerate(free):
                    request_output = copies.get(k)
                    answers[item.out_idx] = answer = self._answer(call, item, stated[k], request_output)
                    if tracing:
                        copy_output = request_output.outputs[0] if request_output is not None else None
                        traced.append((item.out_idx, self._trace_record(call, prompt_hashes, item, copy_output,
                                                                        answer.status, answer.tokens)))
                if traced:
                    trace_ids = write_trace_records([record for _, record in traced])
                    for (out_idx, _), trace_id in zip(traced, trace_ids):
                        cast(ConstrainedAnswer, answers[out_idx]).trace_id = trace_id
        finally:
            if call.forced_closures:
                logger.info("Stage '%s': %d of %d free outputs of %s ended inside their reasoning and were closed "
                            "before the copy (forced closure)", self._log_tag, call.forced_closures,
                            len(call.free_usage.output_lengths), self.model_name)
            self._write_usage_record("free", call.free_usage, retry_index, sample_index, max_tokens,
                                     samples_per_prompt=samples, seed=seed,
                                     forced_closures=call.forced_closures,
                                     early_closures=call.early_closures)
            self._write_usage_record("copy", call.copy_usage, retry_index, sample_index, self.copy_max_tokens,
                                     failed_copies=call.failed_copies, stated_answers=call.stated_answers,
                                     stated_left_out_nulls=call.stated_left_out_nulls)
        return cast(list[ConstrainedAnswer], answers)

    def _free_step(self, call: _Call, conversations: list, chunk: range,
                   free_params: SamplingParams) -> list[_FreeOutput]:
        """Run one chunk's free step and build each output's copy request (see _continue)."""
        # The chat template as LLM.chat applies it, the model's own sampling
        start = time.perf_counter()
        if parallel_stages():
            # Merged with the free steps of the stages that run at once (see the module docstring)
            free_outputs = _engine_merger(cast(_Engine, self._engine)).submit("chat", conversations, free_params)
        else:
            free_outputs = self.model.chat(
                messages=conversations,  # type: ignore[arg-type]
                sampling_params=free_params,
                use_tqdm=True,
            )
        call.free_usage.add_outputs(free_outputs, time.perf_counter() - start)
        free: list[_FreeOutput] = []
        for idx, request_output in zip(chunk, free_outputs):
            assert request_output.prompt_token_ids is not None, "The copy needs the engine's prompt token IDs."
            assert len(request_output.outputs) == call.samples, \
                f"Expected {call.samples} outputs, got {len(request_output.outputs)}"
            for sample, output in enumerate(request_output.outputs):
                continuation = self._continue(request_output.prompt_token_ids, output.token_ids)
                if continuation.forced_closure:
                    call.forced_closures += 1
                    # An output that ended its turn inside its reasoning before
                    # its budget is closed like a budget cut, so that every copy follows a
                    # closed reasoning. The usage log counts these early closures.
                    if output.finish_reason != "length":
                        call.early_closures += 1
                        logger.warning("Stage '%s': output of prompt %d for %s ended inside its reasoning "
                                       "before its budget (finish reason %s)",
                                       self._log_tag, idx, self.model_name, output.finish_reason)
                free.append(_FreeOutput(idx * call.samples + sample, continuation, request_output, output))
        return free

    @staticmethod
    def _stated_answers(call: _Call, free: list[_FreeOutput]) -> list[BaseModel | None]:
        """The stated answer of each free output when it fits the request's format, else None.

        Only the outputs without one go to the copy. Finished means that the free step ended
        normally: a forced closure has no stated answer, and a budget cut has finish reason
        "length".
        """
        parsed = [parse_stated_answer(item.continuation.free_answer, item.free_output.finish_reason == "stop",
                                      call.constraints[item.out_idx // call.samples])
                  for item in free]
        stated: list[BaseModel | None] = [response for response, _ in parsed]
        call.stated_answers += sum(response is not None for response in stated)
        call.stated_left_out_nulls += sum(filled for _, filled in parsed)
        return stated

    def _copy_step(self, call: _Call, free: list[_FreeOutput],
                   stated: list[BaseModel | None]) -> dict[int, Any]:
        """Copy every output without a stated answer into its format; return the copy's request output by position.

        The copy is greedy, one sample, constrained by the request's own format. Every key
        not set here keeps vLLM's default, so no penalty applies. A copy needs room for its
        whole allowance, so an over-long copy stops the run instead of being cut.
        """
        to_copy: list[int] = [k for k, response in enumerate(stated) if response is None]
        if not to_copy:
            return {}
        self._check_copy_length([len(free[k].continuation.prompt_token_ids) for k in to_copy],
                                [free[k].out_idx // call.samples for k in to_copy], call.retry_index)
        start = time.perf_counter()
        copy_prompts = [{"prompt_token_ids": free[k].continuation.prompt_token_ids} for k in to_copy]
        copy_params = [SamplingParams(n=1, temperature=0.0, max_tokens=self.copy_max_tokens,
                                      structured_outputs=StructuredOutputsParams(
                                          **call.copy_formats[call.constraints[free[k].out_idx // call.samples]]))
                       for k in to_copy]
        if parallel_stages():
            # Merged with the copies of the stages that run at once (see the module docstring)
            copy_outputs = _engine_merger(cast(_Engine, self._engine)).submit("generate", copy_prompts, copy_params)
        else:
            copy_outputs = self.model.generate(copy_prompts, copy_params, use_tqdm=True)
        call.copy_usage.add_outputs(copy_outputs, time.perf_counter() - start)
        return dict(zip(to_copy, copy_outputs))

    def _answer(self, call: _Call, item: _FreeOutput, stated: BaseModel | None,
                request_output: Any | None) -> ConstrainedAnswer:
        """The answer of one free output: its stated answer when no copy ran, else its parsed copy."""
        prompt_idx = item.out_idx // call.samples
        copy_output = request_output.outputs[0] if request_output is not None else None
        status: CopyStatus
        if request_output is None:
            response = stated
            status = "stated"
        else:
            response = self._parse_copy(copy_output, call.constraints[prompt_idx], prompt_idx)
            if response is None:
                call.failed_copies += 1
            status = "copied" if response is not None else "copy_failed"
        return ConstrainedAnswer(response=response,
                                 status=status,
                                 free_answer=item.continuation.free_answer,
                                 forced_closure=item.continuation.forced_closure,
                                 tokens=_token_counts(item.free_request, item.free_output, request_output),
                                 copy_text=copy_output.text if copy_output is not None else None,
                                 finish_reason=item.free_output.finish_reason)

    def _trace_record(self, call: _Call, prompt_hashes: dict[int, str], item: _FreeOutput,
                      copy_output: Any | None, copy_status: str, tokens: TokenCounts | None) -> dict[str, Any]:
        """Build the trace line of one answer, without its trace id and time stamp.

        Args:
            prompt_hashes: The prompt hashes of the chunk so far, so that each prompt is hashed once.
            item: The answer's free output, with its place in the call: prompt
                out_idx // samples, sample out_idx % samples.
            copy_output: The copy's output, or None when no copy ran.
            copy_status: "copied" or "copy_failed"; "stated" when the stated answer already fit
                the format, so no copy ran; or "not_run" when the run stopped
                before the copy ran.
            tokens: The answer's token counts, or None when the run stopped before its copy.
        """
        prompt_idx, sample = divmod(item.out_idx, call.samples)
        free_output = item.free_output
        if prompt_idx not in prompt_hashes:
            prompt_hashes[prompt_idx] = _prompt_sha256(item.free_request.prompt_token_ids)
        return {
            "stage": self._log_tag,
            "model": self.model_name,
            "retry_index": call.retry_index,
            # The answer's sample within its prompt, and the seed that drew it. A call that
            # draws one sample of each prompt draws sample sample_index. (The usage log's
            # sample_index is the call's argument instead, None for a call that draws every sample.)
            "sample_index": (call.sample_index or 0) + sample,
            "seed": call.seed + sample,
            # The prompt's place in this call; a retry call holds only the retried prompts,
            # so prompt_sha256 is what joins a line to its prompt
            "prompt_index": prompt_idx,
            "prompt_sha256": prompt_hashes[prompt_idx],
            "free_output": self.tokenizer.decode(list(free_output.token_ids), skip_special_tokens=False),
            "free_answer": item.continuation.free_answer,
            "forced_closure": item.continuation.forced_closure,
            "free_finish_reason": free_output.finish_reason,
            "copy_text": copy_output.text if copy_output is not None else None,
            "copy_status": copy_status,
            "copy_finish_reason": copy_output.finish_reason if copy_output is not None else None,
            "tokens": asdict(tokens) if tokens is not None else None,
        }

    def _write_usage_record(self, call: str, usage: _CallUsage, retry_index: int, sample_index: int | None,
                            max_tokens: int, **counts: int) -> None:
        """Write the usage record of one call of a batch.

        output_lengths lists the length of every output, so that the log shows how
        often a role would reach a budget. sample_index is None for a call that draws
        every sample of each prompt. In the free record, forced_closures counts the outputs
        that ended inside their reasoning, and early_closures those of them that ended before
        their budget, which are closed like a budget cut. In the copy record,
        stated_answers counts the answers whose stated answer already fit the format, so
        that no copy ran for them, and stated_left_out_nulls those of them that
        left out a field that allows only null; requests counts only the copies
        that ran.
        """
        write_usage_record({
            "event": "generate",
            "call": call,
            "model": self.model_name,
            "stage": self._log_tag,
            "retry_index": retry_index,
            "sample_index": sample_index,
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "max_input_tokens": usage.max_input_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "output_tokens": sum(usage.output_lengths),
            "output_lengths": usage.output_lengths,
            "finish_reasons": dict(usage.finish_reasons),
            "max_tokens": max_tokens,
            **counts,
            "elapsed_s": round(usage.elapsed_s, 3),
        })

    def _do_close(self):
        engine = self._engine
        assert engine is not None
        self._engine = None
        del self.model
        del self.tokenizer
        if engine.sleep_level is not None:
            # The engine sleeps when the last instance that shares it closes
            engine.users -= 1
            if engine.users == 0:
                self._put_to_sleep(engine)
            return
        # Shut the engine down, then drop the references, collect garbage and empty the CUDA
        # cache, to free the GPU memory for the next engine. The last call only resets torch's
        # peak-memory statistics.
        engine.llm.llm_engine.engine_core.shutdown()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
