"""Lines of the pod's output shown to the visitor: the error of a failed run, without server paths."""
from __future__ import annotations

import re

# An absolute path in a message: the visitor sees only its last part (the full output stays in the logs)
_ABS_PATH = re.compile(r"(?<![\w<>.])(?:/[^\s/:'\"`]+)+")
_TRACEBACK = "Traceback (most recent call last):"


def strip_paths(line: str) -> str:
    return _ABS_PATH.sub(lambda m: m.group(0).rsplit("/", 1)[-1], line)


def last_error(log_tail: str | None) -> str:
    """The exception line of the last top-level traceback of a log (the line after its indented
    frames), else the last non-empty line; paths stripped. Lines that only carry a traceback inside
    another prefix (vLLM's worker logs) are not top-level."""
    lines = [l.rstrip() for l in re.split(r"[\r\n]+", log_tail or "")]
    starts = [i for i, l in enumerate(lines) if l == _TRACEBACK]
    if starts:
        for l in lines[starts[-1] + 1:]:
            if l and not l[0].isspace():
                return strip_paths(l.strip())
    for l in reversed(lines):
        if l.strip():
            return strip_paths(l.strip())
    return ""
