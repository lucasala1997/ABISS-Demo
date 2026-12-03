"""import_run and the gateway's on_finished on the run of the first real pod job (bikeshare_toy).

The TypeScript importer of the GUI really runs (npm run import:run); the demo JSON is a copy of the
GUI's committed test fixture, in a temp folder, never demo-gui-v3/data.
"""
import json
import re
import shutil
import threading
import zipfile
from pathlib import Path

import pytest

from abiss_gateway import importer
from abiss_gateway.importer import ImportFailed, import_run, make_on_finished, public_line, run_date
from abiss_gateway.manager import Job, Phase

ROOT = Path(__file__).resolve().parents[2]
GUI_DIR = ROOT / "demo-gui-v3"
RUN = Path(__file__).parent / "fixtures" / "run_bikeshare"
TOY_DB = ROOT / "toy_db"
DEMO = GUI_DIR / "tests" / "fixtures" / "demo_april.json"

pytestmark = pytest.mark.skipif(shutil.which("npm") is None or not (GUI_DIR / "node_modules").is_dir(),
                                reason="needs npm and the GUI's node_modules")


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    shutil.copyfile(DEMO, d / "abiss_demo_data.json")
    return d


def snapshot(data_dir: Path) -> dict[str, bytes]:
    return {p.relative_to(data_dir).as_posix(): p.read_bytes() for p in sorted(data_dir.rglob("*")) if p.is_file()}


def renamed_run(tmp_path: Path, db: str, key: str) -> tuple[Path, Path]:
    """The fixture run as if it had run on a database named db (same SQLite file, other question ids),
    and a database root that holds <db>/<db>.sqlite."""
    run = tmp_path / f"run_{db}"
    shutil.copytree(RUN, run)
    for f in run.rglob("*.json"):
        text = f.read_text(encoding="utf-8").replace("bikeshare_toy", db)
        f.write_text(re.sub(r"q_[0-9a-f]", f"q_{key}", text), encoding="utf-8")
    (run / "intermediate" / "bikeshare_toy").rename(run / "intermediate" / db)
    root = tmp_path / f"db_{db}"
    (root / db).mkdir(parents=True)
    shutil.copyfile(TOY_DB / "bikeshare_toy" / "bikeshare_toy.sqlite", root / db / f"{db}.sqlite")
    shutil.copytree(TOY_DB / "bikeshare_toy" / "database_description", root / db / "database_description")
    return run, root


def test_run_date_is_the_day_the_run_ended():
    assert run_date(RUN) == "21 Nov 2026"


def test_the_error_shown_to_the_visitor_holds_no_server_path():
    line = ("Error: /Users/someone/abiss-live/toy_db/x_toy/x_toy.sqlite is missing: the import expects "
            "<root>/<db_id>/<db_id>.sqlite")
    assert public_line(line) == "x_toy.sqlite is missing: the import expects <root>/<db_id>/<db_id>.sqlite"
    assert public_line("questions/Uploaded/a.json would not validate") == "questions/Uploaded/a.json would not validate"


def test_import_run_puts_the_database_in_the_demo_json(data_dir):
    import_run(RUN, TOY_DB, data_dir / "abiss_demo_data.json", GUI_DIR)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    db = next(d for d in demo["databases"] if d["id"] == "bikeshare_toy")
    assert db["dataset"] == "Uploaded" and len(db["tables"]) == 5
    rows = [r for r in demo["question_index"] if r["db_id"] == "bikeshare_toy"]
    assert len(rows) == 12 and sum(r["outcome"] == "accepted" for r in rows) == 5
    assert {r["collection"] for r in rows} == {"Uploaded"}
    uploaded = next(c for c in demo["collections"] if c["id"] == "Uploaded")
    assert uploaded["status"] == "upload" and uploaded["n_databases"] == 1
    assert uploaded["source"] == "Uploaded at the booth, 21 Nov 2026"
    files = sorted((data_dir / "questions" / "Uploaded" / "bikeshare_toy").glob("*.json"))
    assert len(files) == 4
    # the run folder is left as it was downloaded (it goes into the export as abiss_native/)
    assert not (RUN / "intermediate" / "intermediate_initial.json").exists()


def test_a_second_import_of_the_same_run_changes_nothing_and_keeps_the_other_uploads(data_dir, tmp_path):
    other, other_root = renamed_run(tmp_path, "neighbour_toy", "f")
    import_run(other, other_root, data_dir / "abiss_demo_data.json", GUI_DIR)
    import_run(RUN, TOY_DB, data_dir / "abiss_demo_data.json", GUI_DIR)
    once = snapshot(data_dir)
    import_run(RUN, TOY_DB, data_dir / "abiss_demo_data.json", GUI_DIR)
    assert snapshot(data_dir) == once
    demo = json.loads(once["abiss_demo_data.json"])
    assert {r["db_id"] for r in demo["question_index"] if r["collection"] == "Uploaded"} == {"bikeshare_toy", "neighbour_toy"}
    assert next(c for c in demo["collections"] if c["id"] == "Uploaded")["n_databases"] == 2
    assert any(k.startswith("questions/Uploaded/neighbour_toy/") for k in once)
    assert any(k.startswith("questions/Uploaded/bikeshare_toy/") for k in once)


def test_a_failed_import_raises_and_leaves_the_json_alone(data_dir, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(RUN, broken)
    tracking = broken / "questions" / "questions_council_tracking.json"
    t = json.loads(tracking.read_text(encoding="utf-8"))
    t["stages"] = []  # the run's removals are gone: the kept questions no longer match
    tracking.write_text(json.dumps(t), encoding="utf-8")
    before = snapshot(data_dir)
    with pytest.raises(ImportFailed) as err:
        import_run(broken, TOY_DB, data_dir / "abiss_demo_data.json", GUI_DIR)
    assert str(err.value) and "\n" not in str(err.value)
    assert snapshot(data_dir) == before


def test_a_run_without_its_initial_checkpoint_is_refused(data_dir, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(RUN, broken)
    (broken / "intermediate" / "bikeshare_toy" / "intermediate_initial.json").unlink()
    with pytest.raises(ImportFailed, match="intermediate_initial.json"):
        import_run(broken, TOY_DB, data_dir / "abiss_demo_data.json", GUI_DIR)


def _job(db_id: str = "bikeshare_toy") -> Job:
    return Job(id="20261121-000000-bikeshare_toy", db_id=db_id, phase=Phase.IMPORTING, stage=None, message="",
               created=0.0, started=0.0, finished=None, settings={}, script="")


def _staged(state_dir: Path, job: Job) -> Path:
    """The manager's copy of the uploaded database: <state>/jobs/<id>/db/<db>/<db>.sqlite."""
    db = state_dir / "jobs" / job.id / "db" / job.db_id
    shutil.copytree(TOY_DB / "bikeshare_toy", db)
    run = state_dir / "jobs" / job.id / "run"
    shutil.copytree(RUN, run)
    return run


def test_on_finished_imports_the_job_and_builds_its_download(data_dir, tmp_path):
    state = tmp_path / "state"
    job = _job()
    run = _staged(state, job)
    on_finished = make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state)
    on_finished(job, run)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert any(d["id"] == "bikeshare_toy" and d["dataset"] == "Uploaded" for d in demo["databases"])
    out = state / "exports" / "bikeshare_toy.zip"
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "database/bikeshare_toy/bikeshare_toy.sqlite" in names
        assert "abiss_native/usage_summary.json" in names and "abiss_native/usage.jsonl" not in names  # M4: no raw log
        assert len(json.loads(zf.read("questions.json"))) == 5
    assert not list((state / "exports").glob("*.tmp"))
    # run twice (a restart while IMPORTING): the same data
    once = snapshot(data_dir)
    on_finished(job, run)
    assert snapshot(data_dir) == once


def test_on_finished_holds_the_data_lock(data_dir, tmp_path, monkeypatch):
    state = tmp_path / "state"
    job = _job()
    run = _staged(state, job)
    held = []
    monkeypatch.setattr(importer, "import_run", lambda *a: held.append(importer.DATA_LOCK.locked()))
    monkeypatch.setattr(importer, "build_export", lambda db, data, root, out, native, **kw: held.append(importer.DATA_LOCK.locked()) or out.write_bytes(b""))
    make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state)(job, run)
    assert held == [True, True]
    assert not importer.DATA_LOCK.locked()


def test_a_job_of_the_manager_ends_ready_and_in_the_demo(data_dir, tmp_path):
    """The whole path on a LocalPod: run.sh leaves the fixture run as its run folder, the manager
    downloads it and calls the real on_finished, which finds the staged database by itself."""
    import time
    from abiss_gateway.jobs import RunSettings
    from abiss_gateway.manager import JobManager
    from abiss_gateway.pod import LocalPod
    script = (f"#!/bin/bash\nset -eu\nmkdir -p run\ncp -R '{RUN}/.' run/\nrm -f run/status.json\n"
              "printf '{\"phase\": \"finished\", \"exit_code\": 0}\\n' > status.json\n")
    state = tmp_path / "state"
    mgr = JobManager(LocalPod(tmp_path / "home"), state,
                     make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state))
    job = mgr.submit("bikeshare_toy", TOY_DB / "bikeshare_toy", RunSettings.mini_run(), script)
    end = time.time() + 60
    while mgr.get(job.id).phase not in (Phase.READY, Phase.FAILED) and time.time() < end:
        mgr.tick()
        time.sleep(0.05)
    assert mgr.get(job.id).phase is Phase.READY, mgr.get(job.id).message
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert sum(r["db_id"] == "bikeshare_toy" for r in demo["question_index"]) == 12
    assert (state / "exports" / "bikeshare_toy.zip").is_file()


@pytest.mark.parametrize("source", ["bikeshare_toy.xlsx", "bikeshare_toy.sql"])
def test_import_of_a_database_converted_by_the_gateway(data_dir, tmp_path, source):
    """The database of a visitor's upload is what convert_upload writes (no database_description/):
    the run of such a database records its hash and no description hash."""
    import hashlib
    from abiss_gateway.convert import convert_upload
    root = tmp_path / "upload"
    report = convert_upload(TOY_DB / "exports" / source, root, "bikeshare_toy")
    assert not (root / "bikeshare_toy" / "database_description").exists()
    run = tmp_path / "run"
    shutil.copytree(RUN, run)
    tracking = run / "questions" / "questions_council_tracking.json"
    t = json.loads(tracking.read_text(encoding="utf-8"))
    settings = t["run_manifest"]["settings"]
    settings["database_sha256"]["bikeshare_toy"] = hashlib.sha256(report.db_path.read_bytes()).hexdigest()
    settings["column_descriptions_sha256"]["bikeshare_toy"] = None
    tracking.write_text(json.dumps(t), encoding="utf-8")
    import_run(run, root, data_dir / "abiss_demo_data.json", GUI_DIR)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    db = next(d for d in demo["databases"] if d["id"] == "bikeshare_toy")
    assert len(db["tables"]) == 5
    assert sum(r["db_id"] == "bikeshare_toy" for r in demo["question_index"]) == 12


def test_a_failed_download_build_does_not_fail_an_imported_job(data_dir, tmp_path, monkeypatch):
    """The zip is only a cache (the export endpoint builds it again): the job stays importable."""
    state = tmp_path / "state"
    job = _job()
    run = _staged(state, job)

    def boom(db, data, root, out, native, **kw):
        out.write_bytes(b"half")
        raise OSError("disk full")
    monkeypatch.setattr(importer, "build_export", boom)
    make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state)(job, run)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert any(d["id"] == "bikeshare_toy" for d in demo["databases"])
    assert list((state / "exports").iterdir()) == []


# --- A run of the one-model council behind the resident vLLM server (live mode, fixture run_resident) ----------
RESIDENT = Path(__file__).parent / "fixtures" / "run_resident"


def test_import_of_a_resident_server_run(data_dir, tmp_path):
    """--council_backend openai_compatible: no load events, the model named by its full path in the usage log; the
    import reads only the questions and the initial checkpoint, so the run imports as a vLLM run does."""
    before = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    # the experiment's database: the toy SQLite file without its descriptions (as the gateway converts an upload)
    root = tmp_path / "db"
    (root / "bikeshare_toy").mkdir(parents=True)
    shutil.copyfile(TOY_DB / "bikeshare_toy" / "bikeshare_toy.sqlite", root / "bikeshare_toy" / "bikeshare_toy.sqlite")
    import_run(RESIDENT, root, data_dir / "abiss_demo_data.json", GUI_DIR)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    rows = [r for r in demo["question_index"] if r["db_id"] == "bikeshare_toy"]
    assert len(rows) == 4 and sum(r["outcome"] == "accepted" for r in rows) == 3
    assert {r["generator_model"] for r in rows} == {"GPT-OSS-120B"}
    votes = {v["model"] for f in (data_dir / "questions" / "Uploaded" / "bikeshare_toy").glob("*.json")
             for q in json.loads(f.read_text(encoding="utf-8"))["questions"]
             for s in q.get("validation", []) for c in s.get("checks", []) for v in c.get("votes", [])}
    assert votes == {"GPT-OSS-120B"}  # the writer is also the only judge
    # the council of the demo stays the paper's; the run's writer joins the generators (a union: BIRD's stay)
    assert demo["models"]["council"] == before["models"]["council"]
    assert set(before["models"].get("generators", [])) | {"GPT-OSS-120B"} == set(demo["models"]["generators"])
    assert run_date(RESIDENT) == "21 Nov 2026"


# --- A collection: the real multi-DB run (resident GPT-OSS, --db_ids bikeshare_toy healthtech_toy, one mixed tree) ---
MULTIDB = Path(__file__).parent / "fixtures" / "run_resident_multidb"
# the two SQLite files of that run (the manifest's hashes; no database_description/, both description hashes null)
MULTIDB_DBS = ROOT / "notes" / "runs" / "exp-resident-multidb" / "db"


def _per_db(demo: dict, collection: str) -> dict[str, tuple[int, int]]:
    rows = [r for r in demo["question_index"] if r["collection"] == collection]
    return {db: (sum(r["db_id"] == db for r in rows), sum(r["db_id"] == db and r["outcome"] == "accepted" for r in rows))
            for db in sorted({r["db_id"] for r in rows})}


def test_import_of_the_multidb_run_splits_it_per_database_in_a_collection_of_its_own(data_dir):
    from abiss_gateway.importer import import_collection
    import_collection(MULTIDB, MULTIDB_DBS, data_dir / "abiss_demo_data.json", GUI_DIR, "toys",
                      ["bikeshare_toy", "healthtech_toy"])
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert _per_db(demo, "toys") == {"toys.bikeshare_toy": (4, 3), "toys.healthtech_toy": (4, 2)}
    dbs = {d["id"]: d for d in demo["databases"] if d["dataset"] == "toys"}
    assert {i: (d["name"], len(d["tables"])) for i, d in dbs.items()} == {
        "toys.bikeshare_toy": ("bikeshare_toy", 5), "toys.healthtech_toy": ("healthtech_toy", 8)}
    toys = next(c for c in demo["collections"] if c["id"] == "toys")
    assert (toys["name"], toys["status"], toys["n_databases"]) == ("toys", "upload", 2)
    assert toys["source"] == "Uploaded at the booth, 22 Nov 2026"
    for db in ("toys.bikeshare_toy", "toys.healthtech_toy"):
        files = list((data_dir / "questions" / "toys" / db).glob("*.json"))
        assert len(files) == 4 and all(json.loads(f.read_text())["db_id"] == db for f in files)
    # the run folder is left as downloaded: its own names (it goes into the collection's download)
    assert json.loads((MULTIDB / "questions" / "questions.json").read_text())[0]["db_id"] in ("bikeshare_toy",
                                                                                              "healthtech_toy")


def test_a_collection_never_touches_an_uploaded_database_of_the_same_name(data_dir, tmp_path):
    """Namespaced by collection: bikeshare_toy of Uploaded and toys › bikeshare_toy are two databases."""
    from abiss_gateway.importer import import_collection
    root = tmp_path / "db"
    (root / "bikeshare_toy").mkdir(parents=True)
    shutil.copyfile(TOY_DB / "bikeshare_toy" / "bikeshare_toy.sqlite", root / "bikeshare_toy" / "bikeshare_toy.sqlite")
    import_run(RESIDENT, root, data_dir / "abiss_demo_data.json", GUI_DIR)
    before = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    import_collection(MULTIDB, MULTIDB_DBS, data_dir / "abiss_demo_data.json", GUI_DIR, "toys",
                      ["bikeshare_toy", "healthtech_toy"])
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert _per_db(demo, "Uploaded") == _per_db(before, "Uploaded") == {"bikeshare_toy": (4, 3)}
    assert next(d for d in demo["databases"] if d["id"] == "bikeshare_toy") == \
        next(d for d in before["databases"] if d["id"] == "bikeshare_toy")
    # a second import of the same run changes nothing
    once = snapshot(data_dir)
    import_collection(MULTIDB, MULTIDB_DBS, data_dir / "abiss_demo_data.json", GUI_DIR, "toys",
                      ["bikeshare_toy", "healthtech_toy"])
    assert snapshot(data_dir) == once


def _collection_job() -> Job:
    return Job(id="20261122-000000-toys", db_id="toys", phase=Phase.IMPORTING, stage=None, message="", created=0.0,
               started=0.0, finished=None, settings={}, script="", databases=["bikeshare_toy", "healthtech_toy"])


def test_on_finished_of_a_collection_imports_it_and_builds_a_download_per_database_and_one_for_the_collection(
        data_dir, tmp_path):
    state = tmp_path / "state"
    job = _collection_job()
    shutil.copytree(MULTIDB_DBS, state / "jobs" / job.id / "db")
    run = state / "jobs" / job.id / "run"
    shutil.copytree(MULTIDB, run)
    make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state)(job, run)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert _per_db(demo, "toys") == {"toys.bikeshare_toy": (4, 3), "toys.healthtech_toy": (4, 2)}
    assert sorted(p.name for p in (state / "exports").iterdir()) == \
        ["toys.bikeshare_toy.zip", "toys.healthtech_toy.zip", "toys.zip"]
    with zipfile.ZipFile(state / "exports" / "toys.zip") as zf:
        names = zf.namelist()
        assert "databases/bikeshare_toy/bikeshare_toy.sqlite" in names and "databases/healthtech_toy/healthtech_toy.sqlite" in names
        assert "questions/questions.json" in names and "--db_ids bikeshare_toy healthtech_toy" in zf.read("README.md").decode()
        assert len(json.loads(zf.read("benchmark/healthtech_toy/questions.json"))) == 2
    with zipfile.ZipFile(state / "exports" / "toys.healthtech_toy.zip") as zf:
        assert "database/healthtech_toy/healthtech_toy.sqlite" in zf.namelist()
        assert len(json.loads(zf.read("questions.json"))) == 2
        # the facts of the run (one model behind the resident server, its commit and date), not the demo's council
        readme = zf.read("README.md").decode()
        assert "one-model council behind a resident vLLM server" in readme and "22 Nov 2026" in readme
        assert "Validation council: GPT-OSS-120B (one model" in readme and "Qwen" not in readme
        assert not any(n.startswith("abiss_native/") for n in zf.namelist())
        assert "vote_GPT-OSS-120B" in zf.read("validation.csv").decode().splitlines()[0]
        assert "Qwen" not in zf.read("validation.csv").decode().splitlines()[0]
    with zipfile.ZipFile(state / "exports" / "toys.zip") as zf:
        # the command to generate again carries the run's own settings (from its manifest)
        readme = zf.read("README.md").decode()
        assert "--categories AnswerableWithoutEvidence StructureAmbiguityAttachment LexicalVagueness MissingSchemaRelationships" in readme
        assert "--styles formal --difficulties simple --n_samples 1" in readme and "--model_names /models/gpt-oss-120b" in readme


# --- fix round 1, item 2: a database of the job for which nothing was written still comes in (0 / 0) -------------------

def _with_an_empty_database(tmp_path: Path) -> tuple[Path, Path]:
    """The multi-DB run as if its protocol had a third database, empty_toy, for which the writers wrote nothing: in the
    run's settings (db_ids, its hashes), not in any question."""
    import hashlib
    import sqlite3
    run = tmp_path / "run"
    shutil.copytree(MULTIDB, run)
    root = tmp_path / "db"
    shutil.copytree(MULTIDB_DBS, root)
    (root / "empty_toy").mkdir()
    con = sqlite3.connect(root / "empty_toy" / "empty_toy.sqlite")
    con.execute("CREATE TABLE things (id INTEGER PRIMARY KEY, name TEXT)")
    con.commit()
    con.close()
    digest = hashlib.sha256((root / "empty_toy" / "empty_toy.sqlite").read_bytes()).hexdigest()
    for f in (run / "questions" / "questions_council_tracking.json", run / "intermediate" / "generation_manifest.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        settings = d["run_manifest"]["settings"] if "run_manifest" in d else d["settings"]
        settings["db_ids"].append("empty_toy")
        settings["database_sha256"]["empty_toy"] = digest
        settings["column_descriptions_sha256"]["empty_toy"] = None
        f.write_text(json.dumps(d), encoding="utf-8")
    return run, root


def test_a_database_of_the_collection_with_no_candidate_is_imported_with_0_written(data_dir, tmp_path):
    state = tmp_path / "state"
    job = Job(id="20261122-000000-toys", db_id="toys", phase=Phase.IMPORTING, stage=None, message="", created=0.0,
              started=0.0, finished=None, settings={}, script="",
              databases=["bikeshare_toy", "empty_toy", "healthtech_toy"])
    run, root = _with_an_empty_database(tmp_path)
    shutil.copytree(root, state / "jobs" / job.id / "db")
    shutil.copytree(run, state / "jobs" / job.id / "run")
    make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state)(job, state / "jobs" / job.id / "run")
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    empty = next(d for d in demo["databases"] if d["id"] == "toys.empty_toy")
    assert empty["dataset"] == "toys" and empty["name"] == "empty_toy" and [t["name"] for t in empty["tables"]] == ["things"]
    assert _per_db(demo, "toys") == {"toys.bikeshare_toy": (4, 3), "toys.healthtech_toy": (4, 2)}  # no row of its own
    assert next(c for c in demo["collections"] if c["id"] == "toys")["n_databases"] == 3
    # its download is an empty benchmark with its database
    with zipfile.ZipFile(state / "exports" / "toys.empty_toy.zip") as zf:
        assert json.loads(zf.read("questions.json")) == [] and "database/empty_toy/empty_toy.sqlite" in zf.namelist()
        assert "Candidates: 0; accepted: 0" in zf.read("README.md").decode()


@pytest.mark.parametrize("collection", [False, True])
def test_a_run_that_wrote_no_candidate_fails_its_import_visibly(data_dir, tmp_path, collection):
    """One database or a whole collection without a single candidate: the job fails ("Import failed: ...")."""
    from abiss_gateway.importer import import_collection
    run = tmp_path / "run"
    shutil.copytree(MULTIDB if collection else RESIDENT, run)
    for f in run.rglob("intermediate_initial.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["questions"] = []
        f.write_text(json.dumps(d), encoding="utf-8")
    (run / "questions" / "questions.json").write_text("[]", encoding="utf-8")
    before = snapshot(data_dir)
    with pytest.raises(ImportFailed, match="no candidate"):
        if collection:
            import_collection(run, MULTIDB_DBS, data_dir / "abiss_demo_data.json", GUI_DIR, "toys",
                              ["bikeshare_toy", "healthtech_toy"])
        else:
            import_run(run, TOY_DB, data_dir / "abiss_demo_data.json", GUI_DIR)
    assert snapshot(data_dir) == before


# --- display names: the collection, or the database of a single upload, is shown as the visitor typed it -------------

def test_the_label_names_the_collection_and_the_single_database_in_the_demo(data_dir, tmp_path):
    from abiss_gateway.importer import import_collection
    import_collection(MULTIDB, MULTIDB_DBS, data_dir / "abiss_demo_data.json", GUI_DIR, "datahealth_dbs",
                      ["bikeshare_toy", "healthtech_toy"], label="DataHealth_DBs")
    root = tmp_path / "db"
    (root / "bikeshare_toy").mkdir(parents=True)
    shutil.copyfile(TOY_DB / "bikeshare_toy" / "bikeshare_toy.sqlite", root / "bikeshare_toy" / "bikeshare_toy.sqlite")
    import_run(RESIDENT, root, data_dir / "abiss_demo_data.json", GUI_DIR, label="BikeShare_Toy")
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    coll = next(c for c in demo["collections"] if c["id"] == "datahealth_dbs")
    assert coll["name"] == "DataHealth_DBs"
    assert {d["id"]: d["name"] for d in demo["databases"] if d["dataset"] == "datahealth_dbs"} == {
        "datahealth_dbs.bikeshare_toy": "bikeshare_toy", "datahealth_dbs.healthtech_toy": "healthtech_toy"}
    single = next(d for d in demo["databases"] if d["id"] == "bikeshare_toy")
    assert single["name"] == "BikeShare_Toy" and single["dataset"] == "Uploaded"
    assert next(c for c in demo["collections"] if c["id"] == "Uploaded")["name"] == "Uploaded"


def test_on_finished_names_the_download_by_the_label(data_dir, tmp_path):
    state = tmp_path / "state"
    job = Job(id="20261122-000000-datahealth_dbs", db_id="datahealth_dbs", phase=Phase.IMPORTING, stage=None, message="",
              created=0.0, started=0.0, finished=None, settings={}, script="",
              databases=["bikeshare_toy", "healthtech_toy"], label="DataHealth_DBs")
    shutil.copytree(MULTIDB_DBS, state / "jobs" / job.id / "db")
    shutil.copytree(MULTIDB, state / "jobs" / job.id / "run")
    make_on_finished(data_dir=data_dir, gui_dir=GUI_DIR, state_dir=state)(job, state / "jobs" / job.id / "run")
    with zipfile.ZipFile(state / "exports" / "datahealth_dbs.zip") as zf:
        assert "# ABISS benchmark for the collection `DataHealth_DBs`" in zf.read("README.md").decode()
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    assert next(c for c in demo["collections"] if c["id"] == "datahealth_dbs")["name"] == "DataHealth_DBs"
