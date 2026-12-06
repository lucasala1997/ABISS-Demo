# The annotation guides

These are the written guides that the LLM annotator (Claude Haiku) followed for the paper's three annotations. The tool asks human annotators the same rubric: `rubrics.py` holds each judgment's key, values and description, and `tests/test_rubrics.py` checks them against these files.

| File | Task | Haiku's original file |
|---|---|---|
| `guide_quality.md` | Question quality | `guide.md` of the quality annotation |
| `guide_turns.md` | Simulated-user turns | `guide_user_v4.md` |
| `guide_reference.md` | Reference check | `guide_reference.md` |

Every rubric sentence is verbatim. The files differ from the ones Haiku read only by these edits, which remove internal references:

- `guide_quality.md`: no edit.
- `guide_turns.md`: the version note at the top cited an internal decision in parentheses after "aligned the label definitions with the benchmark's rules". The citation is removed; the sentence is otherwise unchanged.
- `guide_reference.md`: the "Method" section gave the command line of a query helper script, with a path on the authors' machine. The command block is removed, and the sentence before it now ends by naming the tool's query box, which plays the helper's role: "In the annotation tool, the helper is the query box under each item: it runs one read-only query for at most three seconds and shows its first 30 rows."

The guides still describe the output that Haiku wrote (JSON files, `taxonomy.md`, `schemas/<db_id>.md`). In the tool, a human answers on screen instead; `rubrics.py` lists how each description reads there, and the test lists every difference.
