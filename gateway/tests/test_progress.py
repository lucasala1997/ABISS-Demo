"""parse_progress on the usage log and the checkpoints of the first real pod run (fixture run_bikeshare).

usage.jsonl gets one event per model load and per generate call, tagged with the stage that asked
for it ("time" is when the event ended); intermediate/<db>/ gets intermediate_initial.json when
validation starts and intermediate_after_<stage>.json when a step ends (every step writes its own,
abiss/generators/generator.py, Generator.validate). The stages that use no model (placeholder
check, 1 duplicate removal, 2 SQL executability, 5 evidence necessity) show only in the checkpoints.
"""
import json
from pathlib import Path

import pytest

from abiss_gateway.progress import STAGE_NUMBERS, Phase, model_loading, parse_progress

FIXTURE = Path(__file__).parent / "fixtures" / "run_bikeshare"
USAGE = (FIXTURE / "usage.jsonl").read_text(encoding="utf-8")
LINES = USAGE.splitlines(keepends=True)
CHECKPOINTS = sorted(p.name for p in (FIXTURE / "intermediate" / "bikeshare_toy").iterdir())
# The files a run has before validation starts
WRITING_FILES = [n for n in CHECKPOINTS if n.startswith("intermediate_gen_") or n == "generation_manifest.json"]

# abiss/generators/generator.py, Generator.__init__ (steps), in order; the placeholder check comes first
PIPELINE = ["placeholder_check", "duplicate_removal", "sql_executability", "category_conformance", "gt_satisfaction",
            "evidence_necessity", "information_sufficiency", "unsolvability_verification", "feedback_quality_check",
            "category_consistency", "style_conformance"]


def usage_before(stage: str, *, through_first: bool = False) -> str:
    """The usage log up to the first event of a stage (that event included with through_first)."""
    for i, line in enumerate(LINES):
        if json.loads(line).get("stage") == stage:
            return "".join(LINES[:i + 1] if through_first else LINES[:i])
    raise AssertionError(f"no event of {stage}")


def after(*done: str) -> list[str]:
    """The listing of intermediate/<db>/ once validation has started and the steps `done` have ended."""
    return sorted(WRITING_FILES + ["intermediate_initial.json"] + [f"intermediate_after_{s}.json" for s in done])


def test_the_stage_numbers_follow_the_pipeline_of_abiss():
    assert list(STAGE_NUMBERS) == PIPELINE[1:]
    assert list(STAGE_NUMBERS.values()) == list(range(1, 11))


def test_the_fixture_has_every_checkpoint():
    assert after(*PIPELINE) == CHECKPOINTS


def test_nothing_yet_is_generating():
    assert parse_progress("", []) == (Phase.GENERATING, None)


def test_writing_the_candidates_is_generating():
    usage = usage_before("category_conformance")
    assert '"question_generation"' in usage and '"sql_generation"' in usage
    assert parse_progress(usage, WRITING_FILES) == (Phase.GENERATING, None)


def test_the_initial_checkpoint_starts_validation_with_the_placeholder_check():
    assert parse_progress(usage_before("category_conformance"), after()) == (Phase.VALIDATING, None)


@pytest.mark.parametrize("done, stage", [
    (PIPELINE[:1], 1),   # placeholder check ended: duplicate removal runs
    (PIPELINE[:2], 2),   # SQL executability: no model, only its checkpoint shows it
    (PIPELINE[:3], 3),
    (PIPELINE[:5], 5),   # evidence necessity
    (PIPELINE[:10], 10),
    (PIPELINE, 10),      # every step ended: the run is writing its output
])
def test_the_checkpoints_give_the_stage_after_the_last_one_that_ended(done, stage):
    assert parse_progress(usage_before("category_conformance"), after(*done)) == (Phase.VALIDATING, stage)


def test_the_usage_log_gives_the_stage_whose_model_is_working():
    # the first load of category conformance ended; the last checkpoint is still that of SQL executability
    usage = usage_before("category_conformance", through_first=True)
    assert parse_progress(usage, after(*PIPELINE[:3])) == (Phase.VALIDATING, 3)
    # Stage 7 has a challenger round, tagged <stage>_challenger
    usage = usage_before("unsolvability_verification_challenger", through_first=True)
    assert parse_progress(usage, after(*PIPELINE[:6])) == (Phase.VALIDATING, 7)


def test_the_usage_log_alone_is_enough_when_the_listing_fails():
    usage = usage_before("feedback_quality_check", through_first=True)
    assert parse_progress(usage, []) == (Phase.VALIDATING, 8)


def test_the_highest_signal_wins():
    # a checkpoint ahead of the usage log (Stage 5 uses no model)
    usage = usage_before("gt_satisfaction", through_first=True)
    assert parse_progress(usage, after(*PIPELINE[:5])) == (Phase.VALIDATING, 5)


def test_the_whole_run():
    assert parse_progress(USAGE, CHECKPOINTS) == (Phase.VALIDATING, 10)


def test_a_tail_cut_inside_a_line_and_lines_of_no_stage_are_skipped():
    usage = usage_before("information_sufficiency", through_first=True)
    tail = usage[len(usage) // 3:]  # starts inside a line
    assert not tail.startswith("{")
    noise = 'not json\n[1, 2]\n{"event": "load"}\n{"event": "sampling_defaults", "stage": "style_conformance"}\n'
    assert parse_progress(tail + noise, []) == (Phase.VALIDATING, 6)


def test_other_files_in_the_folder_are_ignored():
    files = WRITING_FILES + ["intermediate_after_style_conformance.json.tmp", "notes.txt", "intermediate_after_unknown.json"]
    assert parse_progress("", files) == (Phase.GENERATING, None)


# --- A run whose council is behind the resident vLLM server (fixture run_resident) --------------
# --council_backend openai_compatible writes no load events: each stage's first event is "connect" (when the stage
# starts asking the server), then its "generate" events (when each call ended)
RESIDENT = Path(__file__).parent / "fixtures" / "run_resident"
R_USAGE = (RESIDENT / "usage.jsonl").read_text(encoding="utf-8")
R_LINES = R_USAGE.splitlines(keepends=True)
R_EVENTS = [json.loads(l) for l in R_LINES]


def test_the_resident_run_has_no_load_events():
    assert not [e for e in R_EVENTS if e.get("event") == "load"]
    assert {e["backend"] for e in R_EVENTS if e.get("event") == "connect"} == {"openai_compatible"}


def test_the_resident_run_as_a_whole():
    checkpoints = sorted(p.name for p in (RESIDENT / "intermediate" / "bikeshare_toy").iterdir())
    assert parse_progress(R_USAGE, checkpoints) == (Phase.VALIDATING, 10)


def test_the_resident_run_advances_stage_by_stage_on_its_usage_log_alone():
    """Each prefix of the usage log, with no checkpoint listing: the stage never goes back, and a stage shows from
    its connect event on, before its first call ends."""
    seen = []
    for i, event in enumerate(R_EVENTS):
        phase, stage = parse_progress("".join(R_LINES[:i + 1]))
        if event.get("event") == "connect":
            n = STAGE_NUMBERS.get(event["stage"].removesuffix("_challenger"))
            if n is None:
                assert phase is Phase.GENERATING
            else:
                assert (phase, stage) == (Phase.VALIDATING, n), event["stage"]
        seen.append(stage)
    stages = [s for s in seen if s is not None]
    assert stages == sorted(stages) and stages[-1] == 10
    assert {3, 4, 6, 7, 8, 9, 10} <= set(stages)


# --- M3: a stage whose model is still loading ---------------------------------------------------------------------

def test_a_validation_stage_whose_model_has_not_worked_yet_is_loading():
    from abiss_gateway.progress import model_loading
    usage = '{"event": "generate", "stage": "category_conformance"}\n'
    ckpts = ["intermediate_initial.json", "intermediate_after_placeholder_check.json",
             "intermediate_after_duplicate_removal.json", "intermediate_after_sql_executability.json",
             "intermediate_after_category_conformance.json"]
    assert parse_progress(usage, ckpts) == (Phase.VALIDATING, 4)
    assert model_loading(usage, ckpts) is True  # stage 4 has a checkpoint before it and no model event yet
    usage += '{"event": "load", "stage": "gt_satisfaction"}\n'
    assert model_loading(usage, ckpts) is False
    # stage 5 (evidence necessity) uses no model: never "loading"
    assert model_loading(usage, ckpts + ["intermediate_after_gt_satisfaction.json"]) is False
    # while the candidates are written: no
    assert model_loading('{"event": "generate", "stage": "question_generation"}\n', []) is False


def test_the_manager_names_the_loading_model_in_the_message(tmp_path):
    from abiss_gateway.manager import loading_message
    assert loading_message(4) == "Stage 4: loading the model…"


def test_a_wake_up_counts_as_the_stage_working_with_sleep_mode():
    import json as _json
    usage = _json.dumps({"event": "wake", "stage": "gt_satisfaction", "model": "m", "sleep_level": 1, "elapsed_s": 3.9})
    checkpoints = ["intermediate_initial.json", "intermediate_after_category_conformance.json"]
    assert parse_progress(usage, checkpoints) == (Phase.VALIDATING, 4)
    assert not model_loading(usage, checkpoints)
