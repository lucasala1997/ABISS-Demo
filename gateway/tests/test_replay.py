"""scripts/replay_run.sh, the replay pod: a run.sh that replays the fixture run (bikeshare_toy) without GPUs.

The manager runs it on a LocalPod like any operator-edited run.sh; the database is the one a visitor uploads (the CSV
export, converted by the gateway, so its SQLite file is not the fixture's), and the import is the real one.
"""
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

import pytest

from abiss_gateway.convert import convert_upload
from abiss_gateway.importer import make_on_finished
from abiss_gateway.jobs import RunSettings
from abiss_gateway.manager import JobManager, Phase
from abiss_gateway.pod import LocalPod

ROOT = Path(__file__).resolve().parents[2]
GUI_DIR = ROOT / "demo-gui-v3"
RUN = Path(__file__).parent / "fixtures" / "run_bikeshare"
TOY_DB = ROOT / "toy_db"
DEMO = GUI_DIR / "tests" / "fixtures" / "demo_april.json"
REPLAY = ROOT / "gateway" / "scripts" / "replay_run.sh"


RESIDENT = Path(__file__).parent / "fixtures" / "run_resident"


def replay_script(*, fixture: Path = RUN, step_s: float = 0, fail: str = "", pace: str = "", lead_s: float = 0,
                  tail_s: float = 0) -> str:
    """The replay run.sh with its settings edited, as the operator does in the GUI."""
    text = REPLAY.read_text(encoding="utf-8")
    for key, value in (("FIXTURE", str(fixture)), ("STEP_S", str(step_s)), ("FAIL", fail), ("PACE", pace),
                       ("LEAD_S", str(lead_s)), ("TAIL_S", str(tail_s))):
        text, n = re.subn(rf"^{key}=.*$", f"{key}='{value}'", text, count=1, flags=re.M)
        assert n == 1, key
    return text


@pytest.fixture
def uploaded(tmp_path) -> Path:
    """bikeshare_toy as a visitor uploads it: the CSV export, converted (no database_description/)."""
    root = tmp_path / "upload"
    convert_upload(TOY_DB / "exports" / "bikeshare_toy_csv.zip", root, "bikeshare_toy")
    return root / "bikeshare_toy"


def run_job(tmp_path: Path, sqlite_dir: Path, script: str, db_id: str = "bikeshare_toy", timeout: float = 90):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    shutil.copyfile(DEMO, data / "abiss_demo_data.json")
    state = tmp_path / "state"
    mgr = JobManager(LocalPod(tmp_path / "home"), state, make_on_finished(data_dir=data, gui_dir=GUI_DIR, state_dir=state))
    job = mgr.submit(db_id, sqlite_dir, RunSettings.mini_run(), script)
    seen = []
    end = time.time() + timeout
    while mgr.get(job.id).phase not in (Phase.READY, Phase.FAILED) and time.time() < end:
        mgr.tick()
        j = mgr.get(job.id)
        if not seen or seen[-1] != (j.phase, j.stage):
            seen.append((j.phase, j.stage))
        time.sleep(0.05)
    return mgr.get(job.id), seen, data, state


needs_npm = pytest.mark.skipif(shutil.which("npm") is None or not (GUI_DIR / "node_modules").is_dir(),
                               reason="needs npm and the GUI's node_modules")


@needs_npm
def test_the_replay_of_an_upload_ends_ready_with_the_runs_questions(tmp_path, uploaded):
    job, _, data, state = run_job(tmp_path, uploaded, replay_script())
    assert job.phase is Phase.READY, job.message
    demo = json.loads((data / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert sum(r["db_id"] == "bikeshare_toy" for r in demo["question_index"]) == 12
    with zipfile.ZipFile(state / "exports" / "bikeshare_toy.zip") as z:
        names = z.namelist()
    assert "database/bikeshare_toy/bikeshare_toy.sqlite" in names
    assert any(n.startswith("abiss_native/") for n in names)


def test_the_replay_advances_through_writing_and_every_stage(tmp_path, uploaded):
    """With a step of 0.3 s the polls see the writers, then validation stage after stage (never backwards)."""
    job, seen, _, _ = run_job(tmp_path, uploaded, replay_script(step_s=0.3) + "\nexit 1\n")
    phases = [p for p, _ in seen]
    assert Phase.GENERATING in phases and Phase.VALIDATING in phases
    assert phases.index(Phase.GENERATING) < phases.index(Phase.VALIDATING)
    stages = [s for p, s in seen if p is Phase.VALIDATING and s is not None]
    assert stages == sorted(stages) and len(set(stages)) >= 5 and stages[-1] == 10
    # the trailing "exit 1" makes it fail without the import: the progress is what this test checks
    assert job.phase is Phase.FAILED


def test_the_usage_log_ends_with_the_end_event_and_the_checkpoints_are_the_runs(tmp_path, uploaded):
    home = tmp_path / "home"
    job, _, _, _ = run_job(tmp_path, uploaded, replay_script() + "\nexit 1\n")
    run = home / "abiss-live" / "jobs" / job.id / "run"
    assert json.loads((run / "usage.jsonl").read_text().splitlines()[-1])["event"] == "end"
    assert (run / "usage.jsonl").read_text().splitlines() == (RUN / "usage.jsonl").read_text().splitlines()
    got = sorted(p.name for p in (run / "intermediate" / "bikeshare_toy").iterdir())
    assert got == sorted(p.name for p in (RUN / "intermediate" / "bikeshare_toy").iterdir())
    assert not list(run.rglob("*.part"))


def test_the_manifests_carry_the_hashes_of_the_jobs_database(tmp_path, uploaded):
    import hashlib
    home = tmp_path / "home"
    job, _, _, _ = run_job(tmp_path, uploaded, replay_script() + "\nexit 1\n")
    run = home / "abiss-live" / "jobs" / job.id / "run"
    want = hashlib.sha256((uploaded / "bikeshare_toy.sqlite").read_bytes()).hexdigest()
    for f in (run / "questions" / "questions_council_tracking.json", run / "intermediate" / "bikeshare_toy" / "generation_manifest.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        settings = d["run_manifest"]["settings"] if "run_manifest" in d else d["settings"]
        assert settings["database_sha256"] == {"bikeshare_toy": want}
        assert settings["column_descriptions_sha256"] == {"bikeshare_toy": None}


def test_fail_makes_a_failed_run_with_its_one_line_error(tmp_path, uploaded):
    job, seen, _, _ = run_job(tmp_path, uploaded, replay_script(fail="the replay fails on purpose"))
    assert job.phase is Phase.FAILED
    assert job.message == "RuntimeError: the replay fails on purpose"


def test_a_database_of_another_name_fails_with_a_clear_message(tmp_path, uploaded):
    other = tmp_path / "other"
    other.mkdir()
    shutil.copyfile(uploaded / "bikeshare_toy.sqlite", other / "bikeshare_fail.sqlite")
    job, _, _, _ = run_job(tmp_path, other, replay_script(), db_id="bikeshare_fail")
    assert job.phase is Phase.FAILED
    assert job.message == "RuntimeError: the replayed run is not a run on bikeshare_fail (upload the database under the fixture's name)"


def test_without_a_fixture_it_says_where_to_set_it(tmp_path, uploaded):
    job, _, _, _ = run_job(tmp_path, uploaded, replay_script(fixture=tmp_path / "nowhere"))
    assert job.phase is Phase.FAILED
    assert job.message == "RuntimeError: no run to replay at FIXTURE (set FIXTURE in run.sh)"


def test_with_pace_the_replay_follows_the_runs_own_clock_between_its_lead_and_tail(tmp_path, uploaded):
    """PACE 0.05 on run_resident (61 s from its first usage line to its end event): about 3 s of run, after a lead of
    1 s in which the job is still starting, and before a tail of 1 s; the writers, then the stages in order."""
    home = tmp_path / "home"
    t0 = time.time()
    job, seen, _, _ = run_job(tmp_path, uploaded, replay_script(fixture=RESIDENT, pace="0.05", lead_s=1, tail_s=1)
                              + "\nexit 1\n")
    took = time.time() - t0
    assert job.phase is Phase.FAILED  # the trailing "exit 1": the progress and the timing are what this test checks
    assert 61 * 0.05 + 2 <= took < 30
    phases = [p for p, _ in seen]
    assert phases[0] is Phase.STARTING and Phase.GENERATING in phases and Phase.VALIDATING in phases
    assert phases.index(Phase.GENERATING) < phases.index(Phase.VALIDATING)
    stages = [s for p, s in seen if p is Phase.VALIDATING and s is not None]
    assert stages == sorted(stages) and len(set(stages)) >= 4 and stages[-1] == 10
    run = home / "abiss-live" / "jobs" / job.id / "run"
    assert (run / "usage.jsonl").read_text().splitlines() == (RESIDENT / "usage.jsonl").read_text().splitlines()


# --- a collection: the replay of run_resident_multidb (one ABISS call on bikeshare_toy and healthtech_toy) -----------

MULTIDB = Path(__file__).parent / "fixtures" / "run_resident_multidb"


@pytest.fixture
def collection(tmp_path) -> Path:
    """A visitor's .zip of two databases as the gateway converts it: bikeshare_toy, its SQLite file alone (no
    descriptions), and healthtech_toy as a BIRD-shaped folder (its SQLite file and database_description/)."""
    from abiss_gateway.convert import convert_any
    src = tmp_path / "two.zip"
    with zipfile.ZipFile(src, "w") as z:
        z.write(TOY_DB / "bikeshare_toy" / "bikeshare_toy.sqlite", "bikeshare_toy/bikeshare_toy.sqlite")
        z.write(TOY_DB / "healthtech_toy" / "healthtech_toy.sqlite", "healthtech_toy/healthtech_toy.sqlite")
        for p in sorted((TOY_DB / "healthtech_toy" / "database_description").iterdir()):
            z.write(p, f"healthtech_toy/database_description/{p.name}")
    out = tmp_path / "upload"
    report = convert_any(src, out, "toys")
    assert [n for n, _ in report.databases] == ["bikeshare_toy", "healthtech_toy"]
    return out / "databases"


def run_collection(tmp_path: Path, root: Path, script: str, databases: list[str], timeout: float = 90):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    shutil.copyfile(DEMO, data / "abiss_demo_data.json")
    state = tmp_path / "state"
    mgr = JobManager(LocalPod(tmp_path / "home"), state, make_on_finished(data_dir=data, gui_dir=GUI_DIR, state_dir=state))
    job = mgr.submit("toys", root, RunSettings.mini_run(), script, databases=databases)
    seen = []
    end = time.time() + timeout
    while mgr.get(job.id).phase not in (Phase.READY, Phase.FAILED) and time.time() < end:
        mgr.tick()
        j = mgr.get(job.id)
        if not seen or seen[-1] != (j.phase, j.stage):
            seen.append((j.phase, j.stage))
        time.sleep(0.05)
    return mgr.get(job.id), seen, data, state


@needs_npm
def test_the_replay_of_a_collection_ends_ready_with_each_database_in_the_collection(tmp_path, collection):
    job, seen, data, state = run_collection(tmp_path, collection, replay_script(fixture=MULTIDB, step_s=0.2),
                                            ["bikeshare_toy", "healthtech_toy"])
    assert job.phase is Phase.READY, job.message
    stages = [s for p, s in seen if p is Phase.VALIDATING and s is not None]
    assert stages and stages == sorted(stages)  # the progress reads the call's one checkpoint folder
    demo = json.loads((data / "abiss_demo_data.json").read_text(encoding="utf-8"))
    rows = [r for r in demo["question_index"] if r["collection"] == "toys"]
    per_db = {db: (sum(r["db_id"] == db for r in rows), sum(r["db_id"] == db and r["outcome"] == "accepted" for r in rows))
              for db in ("toys.bikeshare_toy", "toys.healthtech_toy")}
    assert per_db == {"toys.bikeshare_toy": (4, 3), "toys.healthtech_toy": (4, 2)}
    assert sorted(p.name for p in (state / "exports").glob("*.zip")) == \
        ["toys.bikeshare_toy.zip", "toys.healthtech_toy.zip", "toys.zip"]
    run = tmp_path / "home" / "abiss-live" / "jobs" / job.id / "run"
    settings = json.loads((run / "intermediate" / "generation_manifest.json").read_text())["settings"]
    assert settings["column_descriptions_sha256"]["bikeshare_toy"] is None
    assert settings["column_descriptions_sha256"]["healthtech_toy"] is not None  # its descriptions came with it
    assert not (run / "intermediate" / "bikeshare_toy").exists()


def test_the_replay_of_a_collection_refuses_a_database_the_fixture_has_not(tmp_path, collection):
    (collection / "healthtech_toy").rename(collection / "other_toy")
    (collection / "other_toy" / "healthtech_toy.sqlite").rename(collection / "other_toy" / "other_toy.sqlite")
    job, _, _, _ = run_collection(tmp_path, collection, replay_script(fixture=MULTIDB),
                                  ["bikeshare_toy", "other_toy"])
    assert job.phase is Phase.FAILED
    assert job.message == ("RuntimeError: the replayed run is not a run on other_toy (upload the databases under the "
                           "fixture's names)")


# --- the collection of the video: toy_db/exports/nexora.zip uploaded as "DataHealth_DBs", replayed from the pod run ----

NEXORA = Path(__file__).parent / "fixtures" / "run_resident_nexora"


@needs_npm
def test_the_replay_of_nexora_uploaded_as_datahealth_dbs_ends_ready_under_that_name(tmp_path):
    from abiss_gateway.convert import CollectionReport, convert_any
    from abiss_gateway.server import clean_label, clean_name
    label, cid = clean_label("DataHealth_DBs"), clean_name("DataHealth_DBs")
    assert (label, cid) == ("DataHealth_DBs", "datahealth_dbs")
    report = convert_any(TOY_DB / "exports" / "nexora.zip", tmp_path / "upload", cid)
    assert isinstance(report, CollectionReport) and [n for n, _ in report.databases] == ["healthtech", "manufacturing"]
    data = tmp_path / "data"
    data.mkdir()
    shutil.copyfile(DEMO, data / "abiss_demo_data.json")
    state = tmp_path / "state"
    mgr = JobManager(LocalPod(tmp_path / "home"), state, make_on_finished(data_dir=data, gui_dir=GUI_DIR, state_dir=state))
    job = mgr.submit(cid, tmp_path / "upload" / "databases", RunSettings.mini_run(), replay_script(fixture=NEXORA),
                     databases=["healthtech", "manufacturing"], label=label)
    end = time.time() + 90
    while mgr.get(job.id).phase not in (Phase.READY, Phase.FAILED) and time.time() < end:
        mgr.tick()
        time.sleep(0.05)
    job = mgr.get(job.id)
    assert job.phase is Phase.READY, job.message
    assert job.label == "DataHealth_DBs" and job.id.endswith("-datahealth_dbs")
    demo = json.loads((data / "abiss_demo_data.json").read_text(encoding="utf-8"))
    coll = next(c for c in demo["collections"] if c["id"] == "datahealth_dbs")
    assert (coll["name"], coll["status"], coll["n_databases"]) == ("DataHealth_DBs", "upload", 2)
    rows = [r for r in demo["question_index"] if r["collection"] == "datahealth_dbs"]
    assert {r["db_id"] for r in rows} == {"datahealth_dbs.healthtech", "datahealth_dbs.manufacturing"}
    assert sorted(p.name for p in (state / "exports").glob("*.zip")) == \
        ["datahealth_dbs.healthtech.zip", "datahealth_dbs.manufacturing.zip", "datahealth_dbs.zip"]
    with zipfile.ZipFile(state / "exports" / "datahealth_dbs.zip") as z:
        assert "# ABISS benchmark for the collection `DataHealth_DBs`" in z.read("README.md").decode()
    per = {db: (sum(r["db_id"] == db for r in rows), sum(r["db_id"] == db and r["outcome"] == "accepted" for r in rows))
           for db in sorted({r["db_id"] for r in rows})}
    print("nexora as DataHealth_DBs:", per)
