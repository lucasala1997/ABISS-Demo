"""The stated-answer rule of the two-step protocol, without any engine.

A model's free answer that ends with a JSON object that fits the request's format is the
answer, and no copy runs for it. The rule is the same for every backend: models/model_vllm.py
applies it to the free answer after the reasoning, models/model_openai_compatible.py to the
visible answer of an OpenAI-compatible server, and models/model_provider_api.py to the
constrained answer of OpenAI's or Anthropic's API, where it checks the format that the
provider's looser schema does not enforce. The module imports neither vLLM nor torch,
so that a backend without them can use it. See parse_stated_answer for the rule.
"""
import json
import re
import types
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, RootModel, ValidationError


# Reads one JSON value at a given position and returns where it ends
_JSON_DECODER = json.JSONDecoder()
# A "{" that can start a JSON object: whitespace and then a key's quote or the closing brace.
# JSON whitespace is part of \s, so raw_decode can read no object at a "{" that this skips
_OBJECT_START = re.compile(r'\{\s*["}]')
# What may follow the JSON object that ends a stated answer: whitespace, or one closing
# markdown code fence and whitespace
_ANSWER_END = re.compile(r"\s*(?:```\s*)?\Z")


def _last_json_object(text: str) -> tuple[int, int] | None:
    """Return the start and end of the last top-level JSON object in a text, or None.

    The scan reads forward. At each "{" that can start an object and is not inside an
    object already read, it tries to read one JSON value with json.JSONDecoder.raw_decode,
    which reads JSON strings as strings, so a brace or a fence inside a string is no
    problem. A "{" where no object can be read, such as a brace in prose, is skipped. The
    objects that one object holds are never candidates, because the scan continues after
    the object's end.

    Each failed raw_decode counts the lines from the start of the text for its error, so
    the scan tries only a "{" that _OBJECT_START matches: a text full of bare braces then
    costs linear time. Text full of '{"' or of deep unclosed nesting still costs time that
    grows with the square of its length: at 64 KB, about 0.5 s and 3 s. A free answer within its token budget hardly reaches that, and only a
    finished answer is scanned.
    """
    last: tuple[int, int] | None = None
    position: int = 0
    while (match := _OBJECT_START.search(text, position)) is not None:
        start: int = match.start()
        try:
            _, end = _JSON_DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            # json.JSONDecodeError is a ValueError. A RecursionError comes only from text
            # nested deeper than Python's recursion limit, which no answer format has
            position = start + 1
            continue
        last = (start, end)
        position = end
    return last


def _without_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object for json.loads, and raise a ValueError when a key repeats.

    The copy's grammar never writes a key twice, while a JSON parser keeps the last value,
    so a stated answer with a repeated key does not fit the format.
    """
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"repeated key in a stated answer: {keys}")
    return dict(pairs)


def _validate_exactly(stated: Any, text: str, constraint: type[BaseModel]) -> BaseModel | None:
    """Validate a parsed stated answer strictly, and return it only if it keeps every value and JSON type.

    The validated answer, written back as JSON, must give the same values with the same JSON
    types: pydantic's equality would take true or 1.0 for a Literal of 1.
    """
    try:
        response = constraint.model_validate_json(text, strict=True, extra="forbid")
    except (ValueError, ValidationError):
        return None
    if json.dumps(stated, sort_keys=True) != json.dumps(response.model_dump(mode="json"), sort_keys=True):
        return None
    return response


def _object_shapes(constraint: type[BaseModel]) -> list[type[BaseModel]]:
    """Return the object models that a format accepts: each branch of a RootModel union, or the model itself."""
    if not issubclass(constraint, RootModel):
        return [constraint]
    root = constraint.model_fields["root"].annotation
    branches = get_args(root) if get_origin(root) in (Union, types.UnionType) else (root,)
    return [branch for branch in branches if isinstance(branch, type) and issubclass(branch, BaseModel)]


def _with_left_out_nulls(stated: Any, constraint: type[BaseModel]) -> list[dict[str, Any]]:
    """Return the stated object completed with null for each left-out field whose schema allows only null.

    One completion per object shape of the format whose fields include every stated key and
    that the stated object leaves such a field out of. A field that may hold anything else
    is never filled, so a left-out action or text still fails the validation.
    """
    if not isinstance(stated, dict):
        return []
    completions = []
    for shape in _object_shapes(constraint):
        if not set(stated) <= set(shape.model_fields):
            continue
        null_only = [name for name, info in shape.model_fields.items()
                     if info.annotation is type(None) and name not in stated]
        if null_only:
            completions.append({**stated, **dict.fromkeys(null_only)})
    return completions


def parse_stated_answer(free_answer: str | None, finished: bool,
                        constraint: type[BaseModel]) -> tuple[BaseModel | None, bool]:
    """Return the stated answer of a free answer when it fits the request's format, or None.

    The stated answer is the last top-level JSON object of a finished free answer, when
    only whitespace or one closing code fence follows it. Prose, an opening fence or
    a draft JSON may come before it. Text after it may revise it, so such an answer has no
    stated answer and goes to the copy. Only the last object counts, so an earlier object
    that fits never replaces a last one that does not. Every format of this code base is a
    JSON object, or a union of objects, so a JSON alone ends its answer and is accepted.

    The object is validated as it is, without any repair, and no more loosely than the
    copy's grammar: strict mode coerces no type, extra="forbid" allows no field outside the
    schema, a key may not repeat, and every value must keep its JSON type, so that true or
    1.0 is not taken for the integer 1. The keys may come in any order, which changes no
    value. A field with a default must be written out, which the grammar would not require,
    so such an answer goes to the copy. A left-out field whose schema allows only null
    counts as null, such as the unused fields of the tested systems' one-action format,
    which some models leave out.

    Args:
        free_answer: The visible answer after the reasoning (_Continuation.free_answer), or
            None after a forced closure, where the model stated no answer.
        finished: True when the free step ended normally (finish reason "stop"). An answer
            cut by its budget may stop inside its JSON or before a revision, so it has no
            stated answer.
        constraint: The request's format.

    Returns:
        The validated answer or None, and whether a left-out null field was read as null.
    """
    if free_answer is None or not finished:
        return None, False
    span = _last_json_object(free_answer)
    if span is None or _ANSWER_END.match(free_answer, span[1]) is None:
        return None, False
    text = free_answer[span[0]:span[1]]
    try:
        stated = json.loads(text, object_pairs_hook=_without_repeated_keys)
    except (ValueError, RecursionError):
        # A repeated key is a ValueError. json.loads runs a few frames deeper than the
        # scan's raw_decode, so an object nested just below the scan's limit can raise a
        # RecursionError here, and one such answer must not stop the run
        return None, False
    response = _validate_exactly(stated, text, constraint)
    if response is not None:
        return (response, False) if _holds_visible_text(response, constraint) else (None, False)
    for completed in _with_left_out_nulls(stated, constraint):
        response = _validate_exactly(completed, json.dumps(completed), constraint)
        if response is not None:
            return (response, True) if _holds_visible_text(response, constraint) else (None, False)
    return None, False


def _holds_visible_text(response: BaseModel, constraint: type[BaseModel]) -> bool:
    """Whether a stated answer keeps the rule of the format's copy grammar, when the format has one.

    A format with a COPY_GRAMMAR (the tested systems' one-action formats) requires its action
    text to hold a visible character, which its schema cannot express. A stated
    answer's text must hold a decoded character above U+0020, which is slightly stricter than
    the grammar, because the grammar accepts any escaped code point. An empty or blank action
    goes to the copy instead of becoming a failed turn. Every other format passes.
    """
    if not isinstance(getattr(constraint, "COPY_GRAMMAR", None), str):
        return True
    answer = getattr(response, "root", response)
    texts = [value for value in vars(answer).values() if isinstance(value, str)]
    return all(any(ord(character) > 0x20 for character in text) for text in texts)
