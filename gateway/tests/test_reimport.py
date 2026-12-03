"""python -m abiss_gateway.reimport on a job that failed to import: tmp state dir, the fixture run, the real importer."""
import dataclasses
import json
import shutil
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from abiss_gateway import reimport as rm
from abiss_gateway.manager import Job, Phase

ROOT = Path(__file__).resolve().parents[2]
GUI_DIR = ROOT / "demo-gui-v3"
RUN = Path(__file__).parent / "fixtures" / "run_bikeshare"
TOY_DB = ROOT / "toy_db"
DEMO = GUI_DIR / "tests" / "fixtures" / "demo_april.json"
JOB_ID = "20261121-000000-bikeshare_toy"

needs_npm = pytest.mark.skipif(shutil.which("npm") is None or not (GUI_DIR / "node_modules").is_dir(),
                               reason="needs npm and the GUI's node_modules")


@pytest.fixture
def env(tmp_path):
    state, data = tmp_path / "state", tmp_path / "data"
    data.mkdir()
    shutil.copyfile(DEMO, data / "abiss_demo_data.json")
    shutil.copytree(TOY_DB / "bikeshare_toy", state / "jobs" / JOB_ID / "db" / "bikeshare_toy")
    shutil.copytree(RUN, state / "jobs" / JOB_ID / "run")
    job = Job(id=JOB_ID, db_id="bikeshare_toy", phase=Phase.FAILED, stage=10, message="Import failed: boom",
              created=1.0, started=2.0, finished=3.0, settings={"models": ["gpt-oss-120b"]}, script="")
    (state / "jobs.json").write_text(json.dumps({"jobs": [{**dataclasses.asdict(job), "phase": "failed"}]}, indent=1))
    return state, data


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@needs_npm
def test_reimport_imports_the_run_and_marks_the_job_ready(env):
    state, data = env
    rm.main([JOB_ID, "--port", str(_free_port()), "--state-dir", str(state), "--data-dir", str(data), "--gui-dir", str(GUI_DIR)])
    job = json.loads((state / "jobs.json").read_text())["jobs"][0]
    assert job["phase"] == "ready" and job["message"] == "Ready" and job["id"] == JOB_ID
    assert job["settings"] == {"models": ["gpt-oss-120b"]} and job["finished"] != 3.0
    demo = json.loads((data / "abiss_demo_data.json").read_text())
    assert any(d["id"] == "bikeshare_toy" and d["dataset"] == "Uploaded" for d in demo["databases"])
    assert (state / "exports" / "bikeshare_toy.zip").is_file()
    assert not list(state.glob("*.tmp"))


@needs_npm
def test_a_failing_import_leaves_the_job_as_it_was(env):
    state, data = env
    (state / "jobs" / JOB_ID / "run" / "intermediate" / "bikeshare_toy" / "intermediate_initial.json").unlink()
    before = (state / "jobs.json").read_bytes()
    with pytest.raises(SystemExit, match="failed"):
        rm.main([JOB_ID, "--port", str(_free_port()), "--state-dir", str(state), "--data-dir", str(data), "--gui-dir", str(GUI_DIR)])
    assert (state / "jobs.json").read_bytes() == before


def test_it_refuses_while_a_gateway_answers(env):
    state, data = env

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    before = (state / "jobs.json").read_bytes()
    try:
        with pytest.raises(SystemExit, match="stop it first"):
            rm.main([JOB_ID, "--port", str(srv.server_port), "--state-dir", str(state), "--data-dir", str(data), "--gui-dir", str(GUI_DIR)])
    finally:
        srv.shutdown()
    assert (state / "jobs.json").read_bytes() == before
    assert not (state / "exports").exists()


def test_unknown_job_and_missing_run(env):
    state, data = env
    args = ["--port", str(_free_port()), "--state-dir", str(state), "--data-dir", str(data), "--gui-dir", str(GUI_DIR)]
    with pytest.raises(SystemExit, match="no job"):
        rm.main(["nope", *args])
    shutil.rmtree(state / "jobs" / JOB_ID / "run")
    with pytest.raises(SystemExit, match="not downloaded"):
        rm.main([JOB_ID, *args])


@pytest.mark.parametrize("phase", ["queued", "generating", "importing", "cancelled"])
def test_only_a_failed_or_ready_job_is_imported_again(env, phase):
    state, data = env
    jobs = json.loads((state / "jobs.json").read_text())
    jobs["jobs"][0]["phase"] = phase
    (state / "jobs.json").write_text(json.dumps(jobs))
    before = (state / "jobs.json").read_bytes()
    with pytest.raises(SystemExit, match="only a failed or ready"):
        rm.main([JOB_ID, "--port", str(_free_port()), "--state-dir", str(state), "--data-dir", str(data), "--gui-dir", str(GUI_DIR)])
    assert (state / "jobs.json").read_bytes() == before
    assert not (state / "exports").exists()


@needs_npm
def test_reimport_of_a_collection_imports_every_database_and_its_downloads(tmp_path):
    state, data = tmp_path / "state", tmp_path / "data"
    data.mkdir()
    shutil.copyfile(DEMO, data / "abiss_demo_data.json")
    job_id = "20261122-000000-toys"
    shutil.copytree(ROOT / "notes" / "runs" / "exp-resident-multidb" / "db", state / "jobs" / job_id / "db")
    shutil.copytree(Path(__file__).parent / "fixtures" / "run_resident_multidb", state / "jobs" / job_id / "run")
    job = Job(id=job_id, db_id="toys", phase=Phase.FAILED, stage=10, message="Import failed: boom", created=1.0,
              started=2.0, finished=3.0, settings={"models": ["gpt-oss-120b"]}, script="",
              databases=["bikeshare_toy", "healthtech_toy"])
    (state / "jobs.json").write_text(json.dumps({"jobs": [{**dataclasses.asdict(job), "phase": "failed"}]}, indent=1))
    rm.main([job_id, "--port", str(_free_port()), "--state-dir", str(state), "--data-dir", str(data), "--gui-dir", str(GUI_DIR)])
    assert json.loads((state / "jobs.json").read_text())["jobs"][0]["phase"] == "ready"
    demo = json.loads((data / "abiss_demo_data.json").read_text())
    assert sorted(d["id"] for d in demo["databases"] if d["dataset"] == "toys") == ["toys.bikeshare_toy", "toys.healthtech_toy"]
    assert sorted(p.name for p in (state / "exports").glob("*.zip")) == \
        ["toys.bikeshare_toy.zip", "toys.healthtech_toy.zip", "toys.zip"]
