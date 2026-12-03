"""The error line a failed run shows the visitor, read from the end of generation.log."""
from abiss_gateway.text import last_error, strip_paths

# The shape of the real failed run of 21 Nov (sleep level 2): vLLM's own prefixed tracebacks, the
# top-level traceback of do_question_generation.py, then shutdown noise
VLLM_TAIL = "\n".join([
    "(EngineCore pid=1408996) ERROR 11-21 04:31:04 [core.py:1750] Traceback (most recent call last):",
    "(EngineCore pid=1408996) ERROR 11-21 04:31:04 [core.py:1750]   File \"/home/u/x.py\", line 3, in f",
    "(EngineCore pid=1408996) ERROR 11-21 04:31:04 [core.py:1750] RuntimeError: Worker failed",
    "Traceback (most recent call last):",
    '  File "/home/luca-sala/abiss-live/ABISS-dev/do_question_generation.py", line 412, in <module>',
    "    main()",
    "Exception: Call to wake_up method failed: Worker failed with error 'CUDA Error: out of memory at "
    "/workspace/csrc/cumem_allocator.cpp:163', please check the stack trace above for the root cause",
    "(EngineCore pid=1417554) INFO 11-21 04:31:09 [multiproc_executor.py:479] [shutdown] Executor: waiting",
    "CUDA Error: invalid argument at /workspace/csrc/cumem_allocator.cpp:249",
    "  warnings.warn('resource_tracker: There appear to be %d '",
    "",
])


def test_the_top_level_traceback_gives_the_line_shown():
    assert last_error(VLLM_TAIL) == (
        "Exception: Call to wake_up method failed: Worker failed with error 'CUDA Error: out of memory at "
        "cumem_allocator.cpp:163', please check the stack trace above for the root cause")


def test_the_last_of_chained_tracebacks():
    tail = "Traceback (most recent call last):\n  File \"a.py\"\nKeyError: 'x'\n\nDuring handling of the above " \
           "exception, another exception occurred:\n\nTraceback (most recent call last):\n  File \"b.py\"\n" \
           "    raise ValueError('boom')\nValueError: boom in stage 2\n"
    assert last_error(tail) == "ValueError: boom in stage 2"


def test_without_a_traceback_the_last_line():
    assert last_error("a\nlast words /home/u/secret/file.txt\n\n") == "last words file.txt"
    assert last_error("") == ""
    assert last_error(None) == ""


def test_strip_paths_keeps_relative_paths_and_placeholders():
    assert strip_paths("/Users/ab/x.sqlite is missing") == "x.sqlite is missing"
    assert strip_paths("<root>/<db_id>/<db_id>.sqlite and questions/a.json") == "<root>/<db_id>/<db_id>.sqlite and questions/a.json"
