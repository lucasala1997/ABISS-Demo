"""The candidates of a run at work (v4): partial imports of its checkpoints while it validates, through the GUI's
TypeScript importer (--partial), and the JobManager that runs them as the checkpoints appear."""
import json
import shutil
import time
from pathlib import Path

import pytest

from abiss_gateway import manager as manager_module
from abiss_gateway.importer import import_partial, import_run
from abiss_gateway.jobs import RunSettings
from abiss_gateway.manager import JobManager, Phase, partial_files
from abiss_gateway.pod import LocalPod

from test_importer import DEMO, GUI_DIR, RUN, TOY_DB  # noqa: F401
from test_manager import job_dir, sqlite_dir, stop_started_jobs, tick_until  # noqa: F401 (fixtures)

CKPT = RUN / "intermediate" / "bikeshare_toy"
needs_npm = pytest.mark.skipif(shutil.which("npm") is None or not (GUI_DIR / "node_modules").is_dir(),
                               reason="needs npm and the GUI's node_modules")


def test_partial_files_follow_the_run():
    assert partial_files([]) == ([], "", -1)
    assert partial_files(["intermediate_gen_0_a_questions.json"]) == ([], "", -1)  # its question step only: no SQL yet
    files, key, reached = partial_files(["intermediate_gen_0_a.json", "generation_manifest.json"])
    assert files == ["intermediate_gen_0_a.json", "generation_manifest.json"] and reached == -1
    names = ["intermediate_gen_0_a.json", "intermediate_gen_1_b.json", "intermediate_initial.json",
             "intermediate_after_placeholder_check.json", "intermediate_after_duplicate_removal.json",
             "intermediate_after_category_conformance.json", "generation_manifest.json"]
    files, key2, reached = partial_files(names)
    assert reached == 3 and files[-1] == "intermediate_after_category_conformance.json"
    assert "intermediate_initial.json" in files and key2 != key


def partial_run(tmp_path: Path, upto: str | None, gens: int = 3) -> Path:
    """The fixture run's checkpoint folder as a partial import downloads it, up to a step (None: the writers only)."""
    run = tmp_path / f"partial_{upto}_{gens}"
    (run / "intermediate").mkdir(parents=True)
    names = sorted(p.name for p in CKPT.iterdir())
    files, _, _ = partial_files(names[: len(names)])
    keep = [n for n in files if not n.startswith("intermediate_gen_")] + sorted(
        n for n in files if n.startswith("intermediate_gen_"))[:gens]
    if upto is None:
        keep = [n for n in keep if n.startswith("intermediate_gen_") or n == "generation_manifest.json"]
    for n in keep:
        if n.startswith("intermediate_after_"):
            continue
        shutil.copyfile(CKPT / n, run / "intermediate" / n)
    if upto is not None:
        shutil.copyfile(CKPT / f"intermediate_after_{upto}.json", run / "intermediate" / f"intermediate_after_{upto}.json")
    return run


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    shutil.copyfile(DEMO, d / "abiss_demo_data.json")
    return d


def rows_of(data_dir: Path, db: str) -> list[dict]:
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    return [r for r in demo["question_index"] if r["db_id"] == db]


@needs_npm
def test_partial_imports_show_the_candidates_pending_then_the_final_import_decides(data_dir, tmp_path):
    data = data_dir / "abiss_demo_data.json"
    import_partial(partial_run(tmp_path, None, gens=1), TOY_DB, data, GUI_DIR)
    first = rows_of(data_dir, "bikeshare_toy")
    assert first and {r["outcome"] for r in first} == {"pending"} and {r["validated_through"] for r in first} == {-1}
    assert len({r["generator_model"] for r in first}) == 1  # one writer finished
    import_partial(partial_run(tmp_path, "category_conformance"), TOY_DB, data, GUI_DIR)
    mid = rows_of(data_dir, "bikeshare_toy")
    assert len(mid) == 12 and "accepted" not in {r["outcome"] for r in mid}
    pending = [r for r in mid if r["outcome"] == "pending"]
    assert pending and {r["validated_through"] for r in pending} == {3}
    assert all(r["rejected_at_stage"] <= 3 for r in mid if r["outcome"] == "rejected")
    detail = json.loads(next((data_dir / "questions" / "Uploaded" / "bikeshare_toy").glob("*.json")).read_text())
    q = next(q for q in detail["questions"] if q["outcome"] == "pending")
    assert {s["outcome"] for s in q["validation"] if s["stage"] > 3} <= {"pending", "skipped"}
    import_run(RUN, TOY_DB, data, GUI_DIR)  # the final import replaces the partial one
    final = rows_of(data_dir, "bikeshare_toy")
    assert len(final) == 12 and "pending" not in {r["outcome"] for r in final}
    assert sum(r["outcome"] == "accepted" for r in final) == 5 and not any("validated_through" in r for r in final)


# --- the manager: partial imports as the checkpoints appear ------------------------------------------------------------

# run.sh: writes the fixture's checkpoints in the order of a run, a gate before each step, then the final files
STEPS = ["gen_0", "gen_all", "initial", "after_category_conformance", "final"]
RUN_SH = """#!/bin/bash
set -eu
gate() {{ n=0; while [ ! -f "$1" ]; do sleep 0.02; n=$((n+1)); [ $n -lt 1500 ] || exit 1; done; }}
C=run/intermediate/toy
mkdir -p run/logs run/questions $C
printf '{{"phase": "started", "exit_code": null}}\\n' > status.json
cp {ckpt}/generation_manifest.json $C/
gate go_gen_0; cp {ckpt}/intermediate_gen_0_gpt-oss-120b.json $C/
gate go_gen_all; cp {ckpt}/intermediate_gen_1_*.json {ckpt}/intermediate_gen_2_*.json $C/
gate go_initial; cp {ckpt}/intermediate_initial.json {ckpt}/intermediate_after_placeholder_check.json $C/
gate go_after_category_conformance; cp {ckpt}/intermediate_after_duplicate_removal.json {ckpt}/intermediate_after_sql_executability.json {ckpt}/intermediate_after_category_conformance.json $C/
gate go_final
cp {run}/questions/* run/questions/
echo '{{"event": "end", "outcome": "finished", "error_type": null}}' >> run/usage.jsonl
printf '{{"phase": "finished", "exit_code": 0}}\\n' > status.json
"""


class Imports:
    def __init__(self, fail_partial=False):
        self.partial: list[list[str]] = []
        self.final = 0
        self.dropped: list[str] = []
        self.fail_partial = fail_partial

    def on_partial(self, job, run_dir: Path) -> None:
        if self.fail_partial:
            raise RuntimeError("the importer refused the checkpoints")
        self.partial.append(sorted(p.name for p in (run_dir / "intermediate").iterdir()))

    def on_finished(self, job, run_dir: Path) -> None:
        self.final += 1

    def on_dropped(self, job) -> None:
        self.dropped.append(job.id)


def make(tmp_path, imp: Imports) -> JobManager:
    pod = LocalPod(tmp_path / "home")
    return JobManager(pod, tmp_path / "state", imp.on_finished, pod_home=str(pod.home), on_partial=imp.on_partial,
                      on_dropped=imp.on_dropped)


def script() -> str:
    return RUN_SH.format(ckpt=CKPT.resolve(), run=RUN.resolve())


def test_the_manager_imports_the_checkpoints_as_they_appear(tmp_path, sqlite_dir):  # noqa: F811
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script())
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.started is not None))
    for step, reached, n in (("gen_0", -1, 1), ("gen_all", -1, 2), ("initial", 0, 3), ("after_category_conformance", 3, 4)):
        (d / f"go_{step}").write_text("")
        job = tick_until(mgr, job.id, lambda j, n=n: len(imp.partial) >= n)
        assert job.partial_stage == reached, (step, job.partial_stage)
    assert imp.partial[0] == ["generation_manifest.json", "intermediate_gen_0_gpt-oss-120b.json"]
    assert "intermediate_after_category_conformance.json" in imp.partial[-1]
    mgr.tick()
    assert len(imp.partial) == 4  # nothing new: no import
    (d / "go_final").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert imp.final == 1 and imp.dropped == []


def test_a_cancelled_job_takes_its_partial_candidates_out_of_the_demo(tmp_path, sqlite_dir):  # noqa: F811
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script())
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.started is not None))
    (d / "go_gen_0").write_text("")
    tick_until(mgr, job.id, lambda j: j.partial_stage == -1)
    cancelled = mgr.cancel(job.id)
    assert cancelled.phase is Phase.CANCELLED and cancelled.partial_stage is None
    assert imp.dropped == [job.id]


def test_a_failing_partial_import_never_fails_the_job(tmp_path, sqlite_dir, monkeypatch):  # noqa: F811
    imp = Imports(fail_partial=True)
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script())
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.started is not None))
    for step in ("gen_0", "gen_all", "initial", "after_category_conformance"):
        (d / f"go_{step}").write_text("")
    time.sleep(0.3)
    for _ in range(10):
        mgr.tick()
    assert mgr.get(job.id).partial_stage is None and mgr.get(job.id).phase in (Phase.GENERATING, Phase.VALIDATING)
    (d / "go_final").write_text("")
    assert tick_until(mgr, job.id, lambda j: j.phase is Phase.READY).partial_stage is None
