"""Where a running ABISS generation is, from two signals that the run writes as it goes.

- ``run/usage.jsonl`` (ABISS_USAGE_LOG): one JSON event per line. The ``load`` (in-process vLLM),
  ``connect`` (a council behind a server) and ``generate`` events carry ``"stage"``, the stage that asked the model (``time`` is when the event ended):
  ``question_generation`` and ``sql_generation`` while the candidates are written, then the name of
  a validation stage, maybe with ``_challenger`` or ``_confirmation``.
- ``run/intermediate/<db>/``: ``intermediate_initial.json`` when validation starts, then
  ``intermediate_after_<stage>.json`` when each step ends; every step writes its checkpoint, also
  when it had nothing to check (abiss/generators/generator.py, Generator.validate).

The generation log has no line that announces a stage, and the stages that use no model
(placeholder check, 1, 2 and 5) show only in the checkpoints, so both are read: the stage is the
highest of the stage whose model last worked and the stage after the last checkpoint.
"""
from __future__ import annotations

import json
import re
from enum import Enum
from typing import Iterable

from .jobs import COUNCILS


class Phase(str, Enum):
    QUEUED = "queued"
    SENDING = "sending"
    STARTING = "starting"
    GENERATING = "generating"
    VALIDATING = "validating"
    IMPORTING = "importing"
    # the questions are in the demo; the three systems talk with the simulated user on them (do_interaction.py)
    BENCHMARKING = "benchmarking"
    READY = "ready"
    FAILED = "failed"
    CANCELLED = "cancelled"


# abiss/generators/generator.py, Generator.__init__: the validation steps in order
STAGE_NUMBERS: dict[str, int] = {
    "duplicate_removal": 1,
    "sql_executability": 2,
    "category_conformance": 3,
    "gt_satisfaction": 4,
    "evidence_necessity": 5,
    "information_sufficiency": 6,
    "unsolvability_verification": 7,
    "feedback_quality_check": 8,
    "category_consistency": 9,
    "style_conformance": 10,
}
# The template-copy check runs before Stage 1: validation has started, with no stage number
PLACEHOLDER_STAGE = "placeholder_check"
LAST_STAGE = max(STAGE_NUMBERS.values())

_SUFFIXES = ("_challenger", "_confirmation")
# "connect" is the first event of a stage whose council runs behind a server (--council_backend
# openai_compatible, the resident council server): such a run writes no "load" events
# "wake" is the first event of a stage whose model sleeps between uses (vLLM sleep level 1, v4): written when it is awake
_MODEL_EVENTS = ("load", "connect", "wake", "generate")
_CHECKPOINT = re.compile(r"intermediate_(?:initial|after_(?P<stage>\w+))\.json")


def stage_number(name: str) -> int | None:
    """1-10 for a validation stage (tags of a stage's sub-rounds included), 0 for the placeholder
    check, None for anything else (the writing stages among them)."""
    for suffix in _SUFFIXES:
        name = name.removesuffix(suffix)
    if name == PLACEHOLDER_STAGE:
        return 0
    return STAGE_NUMBERS.get(name)


def _model_stages(usage_tail: str) -> Iterable[str]:
    """The stage tags of the model events; a tail may start inside a line, which is skipped."""
    for line in usage_tail.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") in _MODEL_EVENTS and isinstance(event.get("stage"), str):
            yield event["stage"]


def parse_progress(usage_tail: str, checkpoints: Iterable[str] = ()) -> tuple[Phase, int | None]:
    """GENERATING until validation starts (an initial or after_ checkpoint, or a model working for a
    validation stage), then VALIDATING with the stage running (None during the placeholder check).

    usage_tail: the end of run/usage.jsonl; checkpoints: the file names in run/intermediate/<db>/."""
    validating = False
    stage: int | None = None

    def reached(n: int) -> None:
        nonlocal stage
        if n > 0 and (stage is None or n > stage):
            stage = min(n, LAST_STAGE)

    for name in checkpoints:
        m = _CHECKPOINT.fullmatch(name)
        if m is None:
            continue
        done = m.group("stage")
        if done is None:  # intermediate_initial.json
            validating = True
            continue
        n = stage_number(done)
        if n is not None:
            validating = True
            reached(n + 1)  # the step after the one that ended
    for tag in _model_stages(usage_tail):
        n = stage_number(tag)
        if n is not None:
            validating = True
            reached(n)
    return (Phase.VALIDATING, stage) if validating else (Phase.GENERATING, None)


# The validation stages that ask no model (pre-check, 1, 2 and 5: see the module docstring)
_NO_MODEL_STAGES = {0, 1, 2, 5}


def model_loading(usage_tail: str, checkpoints: Iterable[str] = ()) -> bool:
    """Whether the current validation stage is loading its model: the checkpoints say that the stage started (the one
    before it ended) and no model event of that stage (or a later one) is in the usage log yet. In process, a stage's
    "load" event is written when the load ends, minutes after the stage starts."""
    ended = [stage_number(m.group("stage")) for m in map(_CHECKPOINT.fullmatch, checkpoints)
             if m is not None and m.group("stage") is not None]
    ended = [n for n in ended if n is not None]
    if not ended:
        return False
    current = max(ended) + 1
    if current in _NO_MODEL_STAGES or current > LAST_STAGE:
        return False
    worked = [n for n in (stage_number(t) for t in _model_stages(usage_tail)) if n is not None]
    return not any(n >= current for n in worked)


# The benchmark (do_interaction.py): the tags of its model events (ABISS docs/OUTPUTS.md, "Usage log")
BENCH_STEPS = {
    "system_classification": "{model} predicts the subcategories (Predicted mode)",
    "system_response": "{model} answers as the system under test",
    "user_label": "the simulated user labels the clarifications",
    "user_answer": "the simulated user answers the clarifications",
    "feedback_grading": "the council grades the feedback",
}
# The short names of the models of every council profile (jobs.COUNCILS), the paper's first: the profiles share no model,
# so a job's log names its own models whatever council the gateway runs now
SHORT_NAMES = {m: short for c in COUNCILS.values() for m, short in c.short_names.items()}
BENCH_PREFIX = "Benchmark"


def _short(model: object) -> str:
    name = str(model or "").rstrip("/").rsplit("/", 1)[-1]
    return SHORT_NAMES.get(name, name or "a model")


def benchmark_message(usage_tail: str) -> str:
    """Where a running benchmark is, from the tail of its usage log: the step of its latest model event, or the model
    that is loading (a load is written when it ends, minutes after it starts: a stage whose last event is a sleep is
    waiting for the next model)."""
    last = None
    for line in usage_tail.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") in ("load", "wake", "sleep", "generate", "connect"):
            last = event
    if last is None:
        return f"{BENCH_PREFIX}: loading the first model…"
    if last.get("event") == "sleep":
        return f"{BENCH_PREFIX}: switching models…"
    step = BENCH_STEPS.get(str(last.get("stage")))
    if step is None:
        return f"{BENCH_PREFIX}: running"
    return f"{BENCH_PREFIX}: " + step.format(model=_short(last.get("model")))
