"""Run the same step for several models at once, when every model has its own engine that stays awake.

By default ABISS asks the models of a council one after the other, which a sleeping council requires: only one
engine is awake on the GPUs at a time. When every engine stays awake (the booth's light council, whose three
models stay loaded together), the engines are separate processes and the calls of different models can overlap:
the time of a stage becomes that of its slowest model instead of the sum over the models. The answers do not
change, because each model gets the same prompts with the same seeds.

The environment variable ABISS_PARALLEL_MODELS=1 turns it on (the gateway's resident worker sets it for a council
whose models all stay awake). Two instances of one model share one engine (models.model_vllm._SLEEPING_ENGINES),
which must not take two calls at once, so a group whose models repeat a name runs one model after the other.

ABISS_PARALLEL_STAGES=1, together with ABISS_PARALLEL_MODELS=1, goes one step further: the council stages of
validation run at once too (generators.generator.Generator.validate), so several stages call the same model, and
so the same engine, from different threads. Each engine then takes its calls through a RequestMerger, which merges
the calls that arrive together into one engine call: the GPUs see one large batch instead of several small ones
in turn, and each stage still gets its own outputs, sampled with its own settings and seeds.

ABISS_PARALLEL_BENCH=1, together with the two switches above, lets the benchmark overlap its phases
(benchmarks.benchmark.Benchmark.run): each tested system classifies while it answers the first step of the
conversations that show no predicted category, and the feedback of a conversation is graded as soon as it ends,
while the later steps run, instead of all at the end. The requests stay the same, each with its own seed, so the
results do not change; only the time does.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

PARALLEL_MODELS_ENV_VAR = "ABISS_PARALLEL_MODELS"
PARALLEL_STAGES_ENV_VAR = "ABISS_PARALLEL_STAGES"
PARALLEL_BENCH_ENV_VAR = "ABISS_PARALLEL_BENCH"
# How long the leader of a round waits for other calls to join it, in seconds (see RequestMerger)
MERGE_WINDOW_ENV_VAR = "ABISS_MERGE_WINDOW_S"
DEFAULT_MERGE_WINDOW_S = 0.25

M = TypeVar("M")
R = TypeVar("R")


def parallel_models() -> bool:
    """Whether the calls of different models may overlap (ABISS_PARALLEL_MODELS=1)."""
    return os.environ.get(PARALLEL_MODELS_ENV_VAR) == "1"


def parallel_stages() -> bool:
    """Whether the council stages of validation run at once (ABISS_PARALLEL_STAGES=1 with ABISS_PARALLEL_MODELS=1).

    The stages share the council's models, so the switch needs engines that stay awake, which
    ABISS_PARALLEL_MODELS=1 promises; alone it does nothing.
    """
    return parallel_models() and os.environ.get(PARALLEL_STAGES_ENV_VAR) == "1"


def parallel_bench() -> bool:
    """Whether the benchmark overlaps its phases (ABISS_PARALLEL_BENCH=1 with ABISS_PARALLEL_STAGES=1 and
    ABISS_PARALLEL_MODELS=1).

    The overlapped phases call one engine from several threads, which only the RequestMerger of
    ABISS_PARALLEL_STAGES makes safe; alone the switch does nothing.
    """
    return parallel_stages() and os.environ.get(PARALLEL_BENCH_ENV_VAR) == "1"


def merge_window_s() -> float:
    """The merge window of RequestMerger: ABISS_MERGE_WINDOW_S, or DEFAULT_MERGE_WINDOW_S."""
    value = os.environ.get(MERGE_WINDOW_ENV_VAR)
    return float(value) if value else DEFAULT_MERGE_WINDOW_S


# How many blocks of concurrent stages run now in this process (stages_at_once)
_STAGE_BLOCKS = 0
_STAGE_BLOCKS_LOCK = threading.Lock()


@contextmanager
def stages_at_once() -> Iterator[None]:
    """Marks the time in which validation stages run at once, the only time in which a merge window helps.

    Outside it, a call through a RequestMerger is sent without waiting, so the writers, the reruns of the
    replay and every other call of the process lose no time.
    """
    global _STAGE_BLOCKS
    with _STAGE_BLOCKS_LOCK:
        _STAGE_BLOCKS += 1
    try:
        yield
    finally:
        with _STAGE_BLOCKS_LOCK:
            _STAGE_BLOCKS -= 1


def _current_window_s() -> float:
    """The merge window of a round that starts now: merge_window_s() while stages run at once, else 0."""
    return merge_window_s() if _STAGE_BLOCKS > 0 else 0.0


def _distinct(models: Sequence[object]) -> bool:
    names = [os.path.realpath(n) if isinstance(n, str) and os.path.exists(n) else n
             for n in (getattr(m, "model_name", id(m)) for m in models)]
    return len(set(names)) == len(names)


def can_overlap(models: Sequence[object]) -> bool:
    """Whether map_models runs these models at once: the switch is on, and no two of them share an engine."""
    return parallel_models() and len(models) > 1 and _distinct(models)


def map_models(fn: Callable[[M], R], models: Sequence[M]) -> list[R]:
    """fn(model) for each model, in the models' order: at once when can_overlap, otherwise one after the other.

    An exception of any model is raised after every call has ended, as the first model's failure would be in turn.
    """
    if not can_overlap(models):
        return [fn(model) for model in models]
    with ThreadPoolExecutor(max_workers=len(models), thread_name_prefix="abiss-model") as pool:
        futures = [pool.submit(fn, model) for model in models]
        return [future.result() for future in futures]


@dataclass
class _Request:
    """One caller's engine call, waiting in a RequestMerger: its inputs, its parameters and, once served, its outputs."""
    kind: str
    inputs: list[Any]
    # One parameter object for every input, as the caller would pass it, or a list with one per input
    params: Any
    done: bool = False
    outputs: list[Any] | None = None
    error: BaseException | None = None


class RequestMerger:
    """Merges concurrent calls of one engine into one engine call, and gives each caller its own outputs.

    vLLM's offline LLM is not thread-safe: each LLM.chat or LLM.generate drives the engine loop until its own
    requests end and collects their outputs, so two threads must never call it at once. A lock alone would make
    the calls wait for each other, and the GPUs would again work on one small batch at a time. Instead every call
    goes through submit. The first caller of a round becomes its leader, waits the merge window so that the
    calls of the other stages can join, and sends every waiting call of one kind ("chat" or "generate") as one
    engine call, with one parameter object per input, so that each request keeps its caller's settings and seed
    (vLLM seeds each request from its own SamplingParams). The outputs come back in input order and are split
    by caller. Calls that arrive while the engine works wait for the next round, which one of them leads. A call
    that is alone of its kind in its round is sent exactly as its caller gave it.

    A merged call ends with its longest request, so a caller with short requests waits for the others' long
    ones; the stages still take about the time of the slowest of them instead of their sum. An error of an
    engine call reaches every caller of that call: one request that vLLM refuses, such as a prompt longer than
    the context, fails the merged call of every stage in it, and the run stops, as it would at that request in
    the sequential pipeline.

    Args:
        run: run(kind, inputs, params) makes one engine call and returns one output per input, in order.
            params is the caller's own object for a call alone in its round, else a list with one per input.
        window_s: The merge window, in seconds, or None for the window of the time (merge_window_s inside
            stages_at_once, else none), read at each round.
    """

    def __init__(self, run: Callable[[str, list[Any], Any], list[Any]], window_s: float | None = None) -> None:
        self._run = run
        self._window_s = window_s
        self._cond = threading.Condition()
        self._pending: list[_Request] = []
        self._busy = False
        # The engine calls made, for the tests
        self.engine_calls = 0

    def submit(self, kind: str, inputs: list[Any], params: Any) -> list[Any]:
        """Make one engine call of this kind for these inputs, merged with the concurrent calls of other threads.

        Returns:
            One output per input, in order, as the engine call alone would return them.

        Raises:
            Any error of the engine call that held these inputs.
        """
        request = _Request(kind, list(inputs), params)
        with self._cond:
            self._pending.append(request)
            while self._busy and not request.done:
                self._cond.wait()
            leader = not request.done
            if leader:
                self._busy = True
        if leader:
            try:
                window_s = self._window_s if self._window_s is not None else _current_window_s()
                if window_s > 0:
                    time.sleep(window_s)
                self._serve()
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()
        if request.error is not None:
            raise request.error
        assert request.outputs is not None, "A served request has its outputs."
        return request.outputs

    def _serve(self) -> None:
        """Serve every waiting call: one engine call per kind, the kind of the oldest call first."""
        with self._cond:
            batch, self._pending = self._pending, []
        for kind in dict.fromkeys(request.kind for request in batch):
            group = [request for request in batch if request.kind == kind]
            try:
                self._call(kind, group)
            except BaseException as error:  # every caller of the failed call gets its error
                for request in group:
                    request.error = error
            with self._cond:
                for request in group:
                    request.done = True
                self._cond.notify_all()

    def _call(self, kind: str, group: list[_Request]) -> None:
        self.engine_calls += 1
        if len(group) == 1:
            group[0].outputs = list(self._run(kind, group[0].inputs, group[0].params))
            return
        inputs: list[Any] = [item for request in group for item in request.inputs]
        params: list[Any] = [param for request in group
                             for param in (request.params if isinstance(request.params, list)
                                           else [request.params] * len(request.inputs))]
        logger.info("Merged %d concurrent %s calls into one engine call of %d requests", len(group), kind,
                    len(inputs))
        outputs = list(self._run(kind, inputs, params))
        if len(outputs) != len(inputs):
            raise RuntimeError(f"A merged {kind} call of {len(inputs)} requests returned {len(outputs)} outputs.")
        start = 0
        for request in group:
            request.outputs = outputs[start:start + len(request.inputs)]
            start += len(request.inputs)
