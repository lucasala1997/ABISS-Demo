"""HTTP API on Starlette's TestClient, a LocalPod and a tiny fixture data folder."""
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from abiss_gateway.manager import Phase
from abiss_gateway.pod import LocalPod
from abiss_gateway.server import create_app

BIKESHARE = Path.home() / "abiss-live/toy_db/exports/bikeshare_toy_csv.zip"
SLEEP_RUN = "#!/bin/bash\nmkdir -p run/logs\nsleep 30\n"
# the Host the gateway accepts (TrustedHostMiddleware): TestClient's default "testserver" is refused
BASE = "http://127.0.0.1"


def tc(app, **kw):
    """A client of the app as the GUI is: on 127.0.0.1, with the operator token when the app has one."""
    token = app.state.operator_token
    return TestClient(app, base_url=BASE, headers={"X-Operator-Token": token} if token else {}, **kw)


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    (d / "questions" / "BIRD" / "financial").mkdir(parents=True)
    demo = {
        "models": {"council": [], "generators": []},
        "validation_stages": [],
        "databases": [{"id": "financial", "dataset": "BIRD"}, {"id": "Spider_db", "dataset": "Spider"}],
        "collections": [{"id": "BIRD", "n_databases": 1}],
        "question_index": [],
    }
    (d / "abiss_demo_data.json").write_text(json.dumps(demo))
    return d


@pytest.fixture
def gui_dist(tmp_path):
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text("<html>ABISS</html>")
    (d / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("secret")
    return d


def make_app(tmp_path, data_dir, gui_dist, operator=False, on_finished=None):
    pod = LocalPod(tmp_path / "home")
    return create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=pod,
                      operator=operator, on_finished=on_finished, poll_interval=None)


@pytest.fixture
def app(tmp_path, data_dir, gui_dist):
    a = make_app(tmp_path, data_dir, gui_dist)
    yield a
    stop_all(tmp_path, a)


@pytest.fixture
def op_app(tmp_path, data_dir, gui_dist):
    a = make_app(tmp_path, data_dir, gui_dist, operator=True)
    yield a
    stop_all(tmp_path, a)


def stop_all(tmp_path, app):
    home = tmp_path / "home"
    for pid_file in home.glob("abiss-live/jobs/*/run/pid"):
        LocalPod(home).stop(str(pid_file.parent.parent.relative_to(home)))


@pytest.fixture
def client(app):
    return tc(app)


@pytest.fixture
def op_client(op_app):
    return tc(op_app)


def upload(client, name="bikeshare_toy", path=BIKESHARE, filename=None):
    with open(path, "rb") as f:
        return client.post("/api/uploads", files={"file": (filename or Path(path).name, f)}, data={"name": name})


def small_csv(tmp_path, text="id,v\n1,a\n2,b\n"):
    p = tmp_path / "t.csv"
    p.write_text(text)
    return p


# --- health and settings ---------------------------------------------------------------------

def test_health(client, op_client):
    assert client.get("/api/health").json() == {"pod": "ok", "operator": False, "council_server": False,
                                                "resident": False, "operator_ok": False}
    assert op_client.get("/api/health").json()["operator"] is True


def test_health_pod_unreachable(tmp_path, data_dir, gui_dist):
    a = make_app(tmp_path, data_dir, gui_dist)
    a.state.manager.pod.alive = lambda: False
    assert tc(a).get("/api/health").json()["pod"] == "unreachable"


def test_settings(client):
    s = client.get("/api/settings").json()
    assert s["defaults"]["styles"] == ["formal"] and s["defaults"]["n_samples"] == 1
    assert len(s["models"]) == 3 and len(s["categories"]) == 13
    assert s["styles"] == ["formal", "colloquial", "interrogative"]
    assert s["difficulties"][0] == "simple"
    assert s["n_samples_range"] == [1, 3]
    assert s["category_kinds"]["LexicalVagueness"] == "ambiguous"
    assert s["category_kinds"]["AnswerableWithoutEvidence"] == "answerable"
    assert set(s["category_kinds"]) == set(s["categories"])


# --- uploads ---------------------------------------------------------------------------------

def test_upload_bikeshare_csv_zip(client):
    r = upload(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["db_id"] == "bikeshare_toy" and body["source_format"] == "csv"  # a zip of CSV files
    assert body["upload_id"]
    assert len(body["tables"]) == 5
    trips = next(t for t in body["tables"] if t["name"] == "trips")
    inferred_fk = [k for k in trips["keys"] if k["kind"] == "foreign" and k["inferred"]]
    assert len(inferred_fk) == 4
    assert all(k["references"]["table"] and k["references"]["column"] for k in inferred_fk)
    assert trips["rows"] > 0 and trips["columns"] and trips["columns"][0]["name"]


def test_upload_name_clash_with_demo_database(client):
    r = upload(client, name="financial")
    assert r.status_code == 400 and "financial" in r.json()["error"]


def test_name_clash_is_case_insensitive_after_lowercasing(client):
    assert upload(client, name="Financial").status_code == 400


def test_upload_name_clash_with_existing_upload(client):
    assert upload(client).status_code == 200
    r = upload(client)
    assert r.status_code == 400 and "already" in r.json()["error"]


def test_name_with_spaces_is_sanitised(client, tmp_path):
    r = upload(client, name="  My Bike Share ", path=small_csv(tmp_path))
    assert r.status_code == 200 and r.json()["db_id"] == "my_bike_share"


def test_name_with_accents_is_sanitised(client, tmp_path):
    r = upload(client, name="Café Rides", path=small_csv(tmp_path))
    assert r.status_code == 200 and r.json()["db_id"] == "cafe_rides"


@pytest.mark.parametrize("name", ["名前", "1abc", "a", "x" * 50, "a-b", "", "../etc"])
def test_bad_names_are_refused_with_a_message(client, tmp_path, name):
    r = upload(client, name=name, path=small_csv(tmp_path))
    assert r.status_code == 400
    assert "name" in r.json()["error"].lower()


def test_conversion_error_is_400(client, tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    r = upload(client, name="okname", path=bad)
    assert r.status_code == 400 and "Unsupported" in r.json()["error"]
    # nothing is left behind: the name is free again
    assert upload(client, name="okname", path=small_csv(tmp_path)).status_code == 200


def test_missing_file_is_400(client):
    r = client.post("/api/uploads", data={"name": "abc"})
    assert r.status_code == 400 and "error" in r.json()


# --- script preview and jobs -----------------------------------------------------------------

def test_script_preview(client):
    up = upload(client).json()
    r = client.post("/api/script", json={"upload_id": up["upload_id"], "settings": {}})
    assert r.status_code == 200
    body = r.json()
    # the Results tile counts candidates (an ambiguous pair once); the writers write questions (both readings)
    assert (body["candidates"], body["questions"]) == (9, 12)
    assert "--db_ids bikeshare_toy" in body["script"] and "BASH_SOURCE" in body["script"]


def test_script_preview_bad_settings_and_upload(client):
    up = upload(client).json()
    r = client.post("/api/script", json={"upload_id": up["upload_id"], "settings": {"styles": ["bogus"]}})
    assert r.status_code == 400 and "bogus" in r.json()["error"]
    assert client.post("/api/script", json={"upload_id": "nope", "settings": {}}).status_code == 404
    assert client.post("/api/script", json={"upload_id": "../x", "settings": {}}).status_code == 404


def test_script_without_operator_is_403(client):
    up = upload(client).json()
    r = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN})
    assert r.status_code == 403
    assert client.get("/api/jobs").json() == []


def test_script_in_operator_mode_is_used(op_client):
    up = upload(op_client).json()
    r = op_client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN})
    assert r.status_code == 200 and r.json()["script"] == SLEEP_RUN


def test_submit_job_defaults_to_mini_run(client):
    up = upload(client).json()
    job = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    assert job["phase"] == "queued" and job["db_id"] == "bikeshare_toy"
    assert job["settings"]["categories"][0] == "AnswerableWithoutEvidence"
    assert "--db_ids bikeshare_toy" in job["script"]


def test_submit_job_bad_settings_is_400(client):
    up = upload(client).json()
    r = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {"n_samples": 9}})
    assert r.status_code == 400
    r = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {"nonsense": 1}})
    assert r.status_code == 400
    assert client.post("/api/jobs", json={"upload_id": "zzz", "settings": {}}).status_code == 404


def test_two_jobs_one_queued(op_client, op_app):
    a = upload(op_client, name="first_db", path=small_csv(op_app.state.state_dir.parent)).json()
    b = upload(op_client, name="second_db", path=small_csv(op_app.state.state_dir.parent)).json()
    for up in (a, b):
        r = op_client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN})
        assert r.status_code == 200
    op_app.state.manager.tick()
    phases = [j["phase"] for j in op_client.get("/api/jobs").json()]
    assert phases.count("queued") == 1 and len(phases) == 2


def test_cancel(op_client, op_app):
    up = upload(op_client).json()
    job = op_client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN}).json()
    op_app.state.manager.tick()
    r = op_client.post(f"/api/jobs/{job['id']}/cancel")
    assert r.status_code == 200 and r.json()["phase"] == "cancelled"
    assert op_client.post("/api/jobs/nope/cancel").status_code == 404


def test_cancel_finished_job_is_409(client, app):
    up = upload(client).json()
    job = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(job["id"], phase=Phase.READY)
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 409


# --- delete ----------------------------------------------------------------------------------

def test_delete_upload(client, app):
    up = upload(client).json()
    r = client.delete("/api/uploads/bikeshare_toy")
    assert r.status_code == 200
    assert not (app.state.state_dir / "uploads" / up["upload_id"]).exists()
    assert upload(client).status_code == 200  # the name is free again


def test_delete_refused_while_a_job_is_active(client, app):
    up = upload(client).json()
    client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}})
    assert client.delete("/api/uploads/bikeshare_toy").status_code == 409
    assert (app.state.state_dir / "uploads" / up["upload_id"]).exists()


def test_delete_unknown_or_demo_database_is_404(client):
    assert client.delete("/api/uploads/nothing").status_code == 404
    assert client.delete("/api/uploads/financial").status_code == 404


def test_delete_of_an_upload_never_imported_leaves_the_data_file_alone(client, data_dir):
    # the dialog removes an upload it did not start: the demo JSON (also written by the importer) is not rewritten
    data_file = data_dir / "abiss_demo_data.json"
    before, mtime = data_file.read_bytes(), data_file.stat().st_mtime_ns
    upload(client)
    assert client.delete("/api/uploads/bikeshare_toy").status_code == 200
    assert data_file.read_bytes() == before and data_file.stat().st_mtime_ns == mtime


def test_delete_removes_db_from_v3_data(op_client, data_dir):
    # imported: the database has a finished benchmark, which only the operator removes (I4)
    client = op_client
    upload(client)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text())
    demo["databases"].append({"id": "bikeshare_toy", "dataset": "Uploaded"})
    demo["question_index"].append({"id": "q1", "collection": "Uploaded", "db_id": "bikeshare_toy"})
    demo["question_index"].append({"id": "q2", "collection": "BIRD", "db_id": "financial"})
    (data_dir / "abiss_demo_data.json").write_text(json.dumps(demo))
    qdir = data_dir / "questions" / "Uploaded" / "bikeshare_toy"
    qdir.mkdir(parents=True)
    (qdir / "x.json").write_text("{}")
    assert client.delete("/api/uploads/bikeshare_toy").status_code == 200
    after = json.loads((data_dir / "abiss_demo_data.json").read_text())
    assert [d["id"] for d in after["databases"]] == ["financial", "Spider_db"]
    assert [q["id"] for q in after["question_index"]] == ["q2"]
    assert not qdir.exists()


# --- export ----------------------------------------------------------------------------------

def mark_imported(data_dir, db_id="bikeshare_toy"):
    """What the importer of a finished job leaves: the database in the demo data, under Uploaded."""
    f = data_dir / "abiss_demo_data.json"
    demo = json.loads(f.read_text())
    demo["databases"].append({"id": db_id, "dataset": "Uploaded"})
    f.write_text(json.dumps(demo))


def test_export_of_an_upload_that_was_never_imported_is_refused(client, data_dir):
    upload(client)
    r = client.get("/api/export/bikeshare_toy.zip")
    assert r.status_code == 409 and "no finished benchmark" in r.json()["error"]
    mark_imported(data_dir)
    assert client.get("/api/export/bikeshare_toy.zip").status_code == 200


def test_export_uploaded_database(client, data_dir):
    upload(client)
    mark_imported(data_dir)
    r = client.get("/api/export/bikeshare_toy.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert "bikeshare_toy" in r.headers["content-disposition"]
    import io
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        assert "database/bikeshare_toy/bikeshare_toy.sqlite" in zf.namelist()
        assert "questions.json" in zf.namelist()


def test_export_cache_rebuilt_when_data_is_newer(client, app, data_dir):
    upload(client)
    mark_imported(data_dir)
    client.get("/api/export/bikeshare_toy.zip")
    cached = app.state.state_dir / "exports" / "bikeshare_toy.zip"
    assert cached.is_file()
    import os
    os.utime(cached, (1, 1))
    client.get("/api/export/bikeshare_toy.zip")
    assert cached.stat().st_mtime > 1000


def test_export_demo_database_and_unknown(client):
    assert client.get("/api/export/financial.zip").status_code == 200
    assert client.get("/api/export/unknown.zip").status_code == 404
    # a collection of the demo is not a database: no empty benchmark under its name
    assert client.get("/api/export/BIRD.zip").status_code == 404
    assert client.get("/api/export/a%2Fb.zip").status_code == 404


# --- static ----------------------------------------------------------------------------------

def test_data_and_gui_are_served(client):
    assert client.get("/data/abiss_demo_data.json").json()["databases"][0]["id"] == "financial"
    assert client.get("/").text == "<html>ABISS</html>"
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/some/route").text == "<html>ABISS</html>"  # index.html fallback


def test_static_does_not_leave_the_folders(client):
    for path in ("/data/%2e%2e/secret.txt", "/data/..%2fsecret.txt", "/%2e%2e/secret.txt",
                 "/..%2fsecret.txt", "/data/%2e%2e%2f%2e%2e%2fsecret.txt", "/%2e%2e%2f%2e%2e%2fsecret.txt"):
        r = client.get(path)
        assert "secret" not in r.text, path
        assert r.status_code in (400, 404) or r.text == "<html>ABISS</html>", (path, r.status_code)
    assert client.get("/api/nothing").status_code == 404


def test_traversal_filename_writes_nothing_outside_uploads(client, app, tmp_path):
    with open(small_csv(tmp_path), "rb") as f:
        r = client.post("/api/uploads", files={"file": ("../../evil.csv", f)}, data={"name": "okname"})
    assert r.status_code == 200
    assert not (tmp_path / "evil.csv").exists() and not (tmp_path / "state" / "evil.csv").exists()
    up = app.state.state_dir / "uploads"
    assert {p.parent for p in up.rglob("*") if p.is_file()} <= {d for d in up.rglob("*") if d.is_dir()} | {up}
    assert not [p for p in tmp_path.rglob("evil*")]


# --- hardening -------------------------------------------------------------------------------

def test_concurrent_deletes_and_uploads_do_not_hang(client, app, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    upload(client)
    csv = small_csv(tmp_path)

    def delete(_):
        return client.delete("/api/uploads/bikeshare_toy").status_code

    def up(i):
        return upload(client, name=f"extra_{i}", path=csv).status_code

    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(delete, i) for i in range(3)] + [ex.submit(up, i) for i in range(3)]
        codes = [f.result(timeout=20) for f in futs]
    assert sorted(codes[:3]) == [200, 404, 404]
    assert codes[3:] == [200, 200, 200]


def test_content_length_over_the_cap_is_413(client, monkeypatch):
    monkeypatch.setattr("abiss_gateway.server.MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr("abiss_gateway.server.FORM_OVERHEAD", 100)
    r = client.post("/api/uploads", files={"file": ("a.csv", b"x" * 5000)}, data={"name": "okname"})
    assert r.status_code == 413 and "larger" in r.json()["error"]


def test_chunked_body_over_the_cap_is_413(client, monkeypatch):
    monkeypatch.setattr("abiss_gateway.server.MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr("abiss_gateway.server.FORM_OVERHEAD", 100)
    boundary = "xBOUNDARYx"
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="name"\r\n\r\nokname\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.csv"\r\n\r\n').encode()

    def body():  # a generator: no Content-Length, sent chunked
        yield head
        for _ in range(10):
            yield b"x" * 500
        yield f"\r\n--{boundary}--\r\n".encode()

    r = client.post("/api/uploads", content=body(), headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413


def test_two_files_are_refused(client, tmp_path):
    p = small_csv(tmp_path)
    r = client.post("/api/uploads", files=[("file", ("a.csv", p.read_bytes())), ("file", ("b.csv", p.read_bytes()))],
                    data={"name": "okname"})
    assert r.status_code == 400


def test_unreadable_demo_json_refuses_uploads(client, data_dir, tmp_path):
    (data_dir / "abiss_demo_data.json").write_text("{not json")
    r = upload(client, name="financial", path=small_csv(tmp_path))
    assert r.status_code == 503 and "cannot be read" in r.json()["error"]
    (data_dir / "abiss_demo_data.json").unlink()
    assert upload(client, name="financial", path=small_csv(tmp_path)).status_code == 503


@pytest.mark.parametrize("name", ["名前db", "straße", "naïve名"])
def test_non_latin_characters_are_refused_not_dropped(client, tmp_path, name):
    r = upload(client, name=name, path=small_csv(tmp_path))
    assert r.status_code == 400 and "Invalid database name" in r.json()["error"]


def test_conversion_failure_does_not_leak_internals(client, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("/Users/secret/path exploded")
    monkeypatch.setattr("abiss_gateway.server.convert_any", boom)
    r = upload(client, name="okname", path=small_csv(tmp_path))
    assert r.status_code == 400 and "secret" not in r.json()["error"] and "RuntimeError" not in r.json()["error"]


def test_operator_with_public_host_is_refused():
    from abiss_gateway.__main__ import main
    with pytest.raises(SystemExit) as e:
        main(["--operator", "--host", "0.0.0.0", "--pod", "local:/tmp/x"])
    assert "loopback" in str(e.value)


# --- poll thread -----------------------------------------------------------------------------

def test_poll_thread_survives_exceptions(tmp_path, data_dir, gui_dist):
    import threading
    import time
    a = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state",
                   pod=LocalPod(tmp_path / "home"), poll_interval=0.01)
    calls = []
    done = threading.Event()

    def tick():
        calls.append(1)
        if len(calls) >= 3:
            done.set()
        raise RuntimeError("boom")

    a.state.manager.tick = tick
    with tc(a):
        assert done.wait(5), "the thread stopped after the first exception"
    assert len(calls) >= 3


def test_interrupted_conversion_does_not_block_the_name(tmp_path, data_dir, gui_dist):
    (tmp_path / "state" / "uploads" / "abcdef012345").mkdir(parents=True)
    (tmp_path / "state" / "uploads" / "abcdef012345" / ".reserved").write_text("okname")
    c = tc(make_app(tmp_path, data_dir, gui_dist))
    assert upload(c, name="okname", path=small_csv(tmp_path)).status_code == 200


# --- retry and forget (Task 7 fix round 1) ---------------------------------------------------

def failed_job(client, app, phase=Phase.FAILED, **submit):
    up = upload(client).json()
    job = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {"n_samples": 2}, **submit}).json()
    app.state.manager._update(job["id"], phase=phase, message="boom")
    return job


def test_retry_failed_job(client, app):
    old = failed_job(client, app)
    r = client.post(f"/api/jobs/{old['id']}/retry")
    assert r.status_code == 201
    new = r.json()
    assert new["id"] != old["id"] and new["phase"] == "queued"
    assert new["db_id"] == old["db_id"] and new["settings"] == old["settings"]
    # a regenerated run.sh, for the new job (not an operator script, so not the old text)
    assert f"job {new['id']}:" in new["script"] and f"job {old['id']}:" not in new["script"]
    assert [j["id"] for j in client.get("/api/jobs").json()] == [new["id"]]


def test_retry_of_a_job_that_failed_at_the_import_imports_it_again(client, app):
    old = failed_job(client, app)
    app.state.manager._update(old["id"], message="Import failed: the importer refused the run", generation_done=True)
    r = client.post(f"/api/jobs/{old['id']}/retry")
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["id"] == old["id"] and job["phase"] == "importing"
    assert [j["id"] for j in client.get("/api/jobs").json()] == [old["id"]]  # kept: reimport needs its entry


def test_retry_cancelled_job(client, app):
    old = failed_job(client, app, phase=Phase.CANCELLED)
    assert client.post(f"/api/jobs/{old['id']}/retry").status_code == 201


@pytest.mark.parametrize("phase", [Phase.READY, Phase.QUEUED, Phase.VALIDATING, Phase.IMPORTING])
def test_retry_of_a_job_not_failed_or_cancelled_is_409(client, app, phase):
    old = failed_job(client, app, phase=phase)
    assert client.post(f"/api/jobs/{old['id']}/retry").status_code == 409
    assert [j["id"] for j in client.get("/api/jobs").json()] == [old["id"]]


def test_retry_unknown_job_is_404(client):
    assert client.post("/api/jobs/nope/retry").status_code == 404


def test_retry_reuses_an_operator_script_only_in_operator_mode(tmp_path, data_dir, gui_dist, op_client, op_app):
    old = failed_job(op_client, op_app, script=SLEEP_RUN)
    visitor = tc(make_app(tmp_path, data_dir, gui_dist))  # same state folder, no operator mode
    assert visitor.post(f"/api/jobs/{old['id']}/retry").status_code == 403
    r = op_client.post(f"/api/jobs/{old['id']}/retry")
    assert r.status_code == 201 and r.json()["script"] == SLEEP_RUN


def test_retry_when_the_upload_is_gone_is_404(client, app):
    old = failed_job(client, app)
    meta = app.state.uploads.by_db(old["db_id"])
    import shutil
    shutil.rmtree(app.state.uploads.root / meta["upload_id"])
    assert client.post(f"/api/jobs/{old['id']}/retry").status_code == 404


def test_delete_drops_the_finished_jobs_of_the_database(op_client, op_app):
    client, app = op_client, op_app  # a READY job: the operator removes it (I4)
    first = failed_job(client, app)
    up = app.state.uploads.by_db("bikeshare_toy")
    second = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(second["id"], phase=Phase.READY)
    other_up = upload(client, name="other_db", path=small_csv(app.state.state_dir.parent)).json()
    other = client.post("/api/jobs", json={"upload_id": other_up["upload_id"], "settings": {}}).json()
    assert client.delete("/api/uploads/bikeshare_toy").status_code == 200
    assert [j["id"] for j in client.get("/api/jobs").json()] == [other["id"]]
    for j in (first, second):
        assert not (app.state.state_dir / "jobs" / j["id"]).exists()


# --- Task 10: data lock, replay-database exports, wiring ----------------------------------------

def test_delete_waits_for_the_data_lock(op_client, data_dir):
    client = op_client  # an imported database: the operator removes it (I4)
    import threading
    import time
    from abiss_gateway.importer import DATA_LOCK
    upload(client)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text())
    demo["databases"].append({"id": "bikeshare_toy", "dataset": "Uploaded"})
    (data_dir / "abiss_demo_data.json").write_text(json.dumps(demo))
    result = {}
    with DATA_LOCK:  # an import is rewriting the demo JSON
        t = threading.Thread(target=lambda: result.setdefault("r", client.delete("/api/uploads/bikeshare_toy")))
        t.start()
        time.sleep(0.3)
        assert t.is_alive() and "r" not in result
        assert any(d["id"] == "bikeshare_toy" for d in json.loads((data_dir / "abiss_demo_data.json").read_text())["databases"])
    t.join(5)
    assert result["r"].status_code == 200
    assert not any(d["id"] == "bikeshare_toy" for d in json.loads((data_dir / "abiss_demo_data.json").read_text())["databases"])


def _db_root(tmp_path, name, db_id):
    root = tmp_path / name
    (root / db_id).mkdir(parents=True)
    con = sqlite3.connect(root / db_id / f"{db_id}.sqlite")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    con.commit()
    con.close()
    return root


def _zip_of(client, db_id):
    import io
    r = client.get(f"/api/export/{db_id}.zip")
    assert r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    return zf.namelist(), zf.read("README.md").decode()


def test_export_of_a_demo_database_takes_its_sqlite_from_the_first_db_root_that_has_it(tmp_path, data_dir, gui_dist):
    empty = tmp_path / "empty_root"
    empty.mkdir()
    root = _db_root(tmp_path, "spider_root", "Spider_db")
    other = _db_root(tmp_path, "other_root", "Spider_db")
    a = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                   poll_interval=None, db_roots=[empty, root, other])
    names, readme = _zip_of(tc(a), "Spider_db")
    assert "database/Spider_db/Spider_db.sqlite" in names
    assert "not included" not in readme


def test_export_of_a_demo_database_without_its_sqlite_says_where_to_get_it(client):
    names, readme = _zip_of(client, "financial")
    assert not any(n.startswith("database/") for n in names)
    assert "not included" in readme and "https://bird-bench.github.io/" in readme
    _, readme = _zip_of(client, "Spider_db")
    assert "not included" in readme and "https://yale-lily.github.io/spider" in readme


def test_cached_exports_of_demo_databases_are_dropped_at_start(tmp_path, data_dir, gui_dist):
    a = make_app(tmp_path, data_dir, gui_dist)
    c = tc(a)
    upload(c)
    mark_imported(data_dir)
    c.get("/api/export/bikeshare_toy.zip")
    c.get("/api/export/financial.zip")
    exports = tmp_path / "state" / "exports"
    assert {p.name for p in exports.glob("*.zip")} == {"bikeshare_toy.zip", "financial.zip"}
    # a new start may have other --db-root folders: the zips of the demo databases are built again
    make_app(tmp_path, data_dir, gui_dist)
    assert {p.name for p in exports.glob("*.zip")} == {"bikeshare_toy.zip"}


def test_main_plugs_in_the_importer_and_the_db_roots(tmp_path, monkeypatch):
    import abiss_gateway.__main__ as main_module
    seen = {}
    monkeypatch.setattr(main_module, "create_app", lambda **kw: seen.setdefault("app", kw))
    monkeypatch.setattr(main_module, "make_on_finished", lambda **kw: seen.setdefault("importer", kw) and "the importer")
    monkeypatch.setattr(main_module.uvicorn, "run", lambda *a, **k: None)
    main_module.main(["--pod", f"local:{tmp_path / 'home'}", "--state-dir", str(tmp_path / "state"),
                      "--data-dir", str(tmp_path / "data"), "--gui-dir", str(tmp_path / "gui"),
                      "--db-root", str(tmp_path / "a"), "--db-root", str(tmp_path / "b")])
    assert seen["importer"] == {"data_dir": tmp_path / "data", "gui_dir": tmp_path / "gui", "state_dir": tmp_path / "state"}
    assert seen["app"]["on_finished"] == "the importer"
    assert seen["app"]["db_roots"] == [tmp_path / "a", tmp_path / "b"]


def test_main_defaults(tmp_path, monkeypatch):
    import abiss_gateway.__main__ as main_module
    seen = {}
    monkeypatch.setattr(main_module, "create_app", lambda **kw: seen.setdefault("app", kw))
    monkeypatch.setattr(main_module, "make_on_finished", lambda **kw: seen.setdefault("importer", kw) and "the importer")
    monkeypatch.setattr(main_module.uvicorn, "run", lambda *a, **k: None)
    main_module.main(["--pod", f"local:{tmp_path / 'home'}"])
    assert seen["importer"]["gui_dir"] == Path.home() / "abiss-live" / "demo-gui-v3"
    assert seen["app"]["db_roots"] == []


# --- the poll thread wakes up for a new job ----------------------------------------------------

def _left_the_queue(c, job_id, within=5.0) -> bool:
    import time
    end = time.time() + within
    while time.time() < end:
        if next(j for j in c.get("/api/jobs").json() if j["id"] == job_id)["phase"] != "queued":
            return True
        time.sleep(0.05)
    return False


def test_a_new_job_starts_without_waiting_for_the_next_poll(tmp_path, data_dir, gui_dist):
    """A lone job does not sit in the queue ("Queued: one database at a time…") for a whole poll interval."""
    a = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                   operator=True, poll_interval=60)
    try:
        with tc(a) as c:
            up = upload(c).json()
            job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN}).json()
            assert _left_the_queue(c, job["id"])
    finally:
        stop_all(tmp_path, a)


def test_a_retried_job_starts_without_waiting_for_the_next_poll(tmp_path, data_dir, gui_dist):
    a = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                   operator=True, poll_interval=60)
    a.state.manager.pod.stop_grace = 1
    try:
        with tc(a) as c:
            up = upload(c).json()
            job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN}).json()
            assert _left_the_queue(c, job["id"])
            assert c.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
            new = c.post(f"/api/jobs/{job['id']}/retry").json()
            assert _left_the_queue(c, new["id"])
    finally:
        stop_all(tmp_path, a)


def test_retry_of_an_import_cancelled_by_a_misclick_imports_the_same_job_again(app, client, tmp_path):
    """Fix wave 2 follow-up: Retry of a CANCELLED job whose generation finished answers 200 with the same job."""
    up = upload(client, name="misclick_db", path=small_csv(tmp_path)).json()
    job = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(job["id"], phase=Phase.CANCELLED, started=1.0, finished=2.0, generation_done=True)
    r = client.post(f"/api/jobs/{job['id']}/retry")
    assert r.status_code == 200, r.text
    assert r.json()["id"] == job["id"] and r.json()["phase"] == "importing"


# --- a collection: a .zip of several databases ------------------------------------------------------------------------

def collection_zip(tmp_path, names=("alpha", "beta"), extra: dict | None = None) -> Path:
    """A BIRD-shaped archive: <db>/<db>.sqlite with database_description/ for each name."""
    db = tmp_path / "one.sqlite"
    if not db.exists():
        con = sqlite3.connect(db)
        con.executescript("CREATE TABLE stations (station_id INTEGER PRIMARY KEY, name TEXT);"
                          "CREATE TABLE trips (trip_id INTEGER PRIMARY KEY, station_id INTEGER REFERENCES stations);"
                          "INSERT INTO stations VALUES (1, 'a');")
        con.commit()
        con.close()
    p = tmp_path / f"coll_{len(names)}.zip"
    with zipfile.ZipFile(p, "w") as z:
        for n in names:
            z.write(db, f"dev/{n}/{n}.sqlite")
            z.writestr(f"dev/{n}/database_description/stations.csv", "original_column_name,column_description\nname,x\n")
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return p


def test_upload_of_a_collection_lists_each_database_with_its_tables(client, app, tmp_path):
    r = upload(client, name="Toys", path=collection_zip(tmp_path))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["db_id"] == "toys" and body["collection"] is True and body["source_format"] == "collection"
    assert [d["db_id"] for d in body["databases"]] == ["alpha", "beta"]
    assert all([t["name"] for t in d["tables"]] == ["stations", "trips"] for d in body["databases"])
    assert body["tables"] == []  # a schema per database, not one
    root = app.state.state_dir / "uploads" / body["upload_id"] / "databases"
    assert (root / "alpha" / "alpha.sqlite").is_file() and (root / "beta" / "database_description" / "stations.csv").is_file()


def test_a_collection_of_six_is_refused_for_a_visitor_and_accepted_for_the_operator(client, op_client, tmp_path):
    six = collection_zip(tmp_path, names=tuple(f"db_{i}" for i in "abcdef"))
    r = upload(client, name="six", path=six)
    assert r.status_code == 400 and "6 databases" in r.json()["error"] and "at most 5" in r.json()["error"]
    r = upload(op_client, name="six", path=six)
    assert r.status_code == 200 and len(r.json()["databases"]) == 6


@pytest.mark.parametrize("limit, ok", [(6, True), (3, True), (2, False)])
def test_the_limit_of_databases_per_upload_is_a_setting(tmp_path, data_dir, gui_dist, limit, ok):
    a = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                   poll_interval=None, max_upload_databases=limit)
    r = upload(tc(a), name="three", path=collection_zip(tmp_path, names=("a1", "b2", "c3")))
    assert (r.status_code == 200) is ok, r.text


def test_a_collection_with_a_broken_database_is_refused_naming_it(client, tmp_path):
    r = upload(client, name="toys", path=collection_zip(tmp_path, extra={"dev/broken/broken.sqlite": "not sqlite"}))
    assert r.status_code == 400 and r.json()["error"].startswith("Database 'broken'")


def test_a_collection_cannot_take_the_name_of_a_collection_or_a_database_of_the_demo(client, tmp_path):
    for name in ("bird", "financial"):
        r = upload(client, name=name, path=collection_zip(tmp_path))
        assert r.status_code == 400 and "already used" in r.json()["error"]


def test_the_script_and_the_job_of_a_collection_count_every_database(client, tmp_path):
    up = upload(client, name="toys", path=collection_zip(tmp_path)).json()
    r = client.post("/api/script", json={"upload_id": up["upload_id"], "settings": {}})
    assert r.status_code == 200
    assert r.json()["candidates"] == 18 and r.json()["questions"] == 24  # the mini run (9 / 12), twice
    assert "--db_ids alpha beta" in r.json()["script"]
    r = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}})
    assert r.status_code == 200, r.text
    assert r.json()["db_id"] == "toys" and r.json()["databases"] == ["alpha", "beta"]


def test_a_visitor_may_queue_a_whole_collection_with_the_default_settings(client, tmp_path):
    three = collection_zip(tmp_path, names=("a1", "b2", "c3"))
    up = upload(client, name="toys", path=three).json()
    r = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}})
    assert r.status_code == 200, r.text
    assert r.json()["databases"] == ["a1", "b2", "c3"]


def mark_collection_imported(data_dir, name="toys", dbs=("alpha", "beta")):
    f = data_dir / "abiss_demo_data.json"
    demo = json.loads(f.read_text())
    demo["collections"].append({"id": name, "name": name, "status": "upload", "n_databases": len(dbs)})
    for db in dbs:
        demo["databases"].append({"id": f"{name}.{db}", "dataset": name, "name": db})
        demo["question_index"].append({"id": f"q_{db}", "collection": name, "db_id": f"{name}.{db}"})
        q = data_dir / "questions" / name / f"{name}.{db}"
        q.mkdir(parents=True)
        (q / "x.json").write_text("{}")
    f.write_text(json.dumps(demo))


def test_export_of_a_collection_and_of_one_of_its_databases(client, data_dir, tmp_path):
    upload(client, name="toys", path=collection_zip(tmp_path))
    assert client.get("/api/export/toys.zip").status_code == 409
    mark_collection_imported(data_dir)
    import io
    r = client.get("/api/export/toys.zip")
    assert r.status_code == 200 and "toys_abiss_benchmark.zip" in r.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        assert {"databases/alpha/alpha.sqlite", "databases/beta/beta.sqlite", "README.md"} <= set(zf.namelist())
    r = client.get("/api/export/toys.alpha.zip")
    assert r.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        assert "database/alpha/alpha.sqlite" in zf.namelist()
    assert client.get("/api/export/toys.gamma.zip").status_code == 404


def test_delete_of_an_imported_collection_removes_its_databases_its_questions_and_its_entry(client, op_client, data_dir,
                                                                                            tmp_path, op_app):
    upload(op_client, name="toys", path=collection_zip(tmp_path))
    mark_collection_imported(data_dir)
    op_client.get("/api/export/toys.zip")
    op_client.get("/api/export/toys.alpha.zip")
    r = op_client.delete("/api/uploads/toys")
    assert r.status_code == 200, r.text
    after = json.loads((data_dir / "abiss_demo_data.json").read_text())
    assert [d["id"] for d in after["databases"]] == ["financial", "Spider_db"]
    assert [c["id"] for c in after["collections"]] == ["BIRD"]
    assert after["question_index"] == []
    assert not (data_dir / "questions" / "toys").exists()
    assert list((op_app.state.state_dir / "exports").glob("toys*")) == []


def test_a_visitor_cannot_remove_an_imported_collection(client, data_dir, tmp_path):
    upload(client, name="toys", path=collection_zip(tmp_path))
    mark_collection_imported(data_dir)
    assert client.delete("/api/uploads/toys").status_code == 403


def test_the_downloads_of_a_collection_stay_cached_across_a_restart(tmp_path, data_dir, gui_dist):
    a = make_app(tmp_path, data_dir, gui_dist)
    upload(tc(a), name="toys", path=collection_zip(tmp_path))
    mark_collection_imported(data_dir)
    tc(a).get("/api/export/toys.zip")
    tc(a).get("/api/export/toys.alpha.zip")
    make_app(tmp_path, data_dir, gui_dist)
    assert sorted(p.name for p in (tmp_path / "state" / "exports").glob("*.zip")) == ["toys.alpha.zip", "toys.zip"]


def test_main_has_the_limit_of_databases_per_upload(tmp_path, monkeypatch):
    import abiss_gateway.__main__ as main_module
    seen = {}
    monkeypatch.setattr(main_module, "create_app", lambda **kw: seen.setdefault("app", kw))
    monkeypatch.setattr(main_module.uvicorn, "run", lambda *a, **k: None)
    main_module.main(["--pod", f"local:{tmp_path / 'home'}"])
    assert seen["app"]["max_upload_databases"] == 5
    seen.clear()
    main_module.main(["--pod", f"local:{tmp_path / 'home'}", "--max-upload-databases", "11", "--max-upload-mb", "2000"])
    assert seen["app"]["max_upload_databases"] == 11 and seen["app"]["max_upload_mb"] == 2000
    # fix round 1, item 8: at least one database (and one MB)
    for flag in ("--max-upload-databases", "--max-upload-mb"):
        for bad in ("0", "-1", "x"):
            with pytest.raises(SystemExit):
                main_module.main(["--pod", f"local:{tmp_path / 'home'}", flag, bad])


def test_retry_of_a_failed_collection_job_runs_every_database_again(client, app, tmp_path):
    up = upload(client, name="toys", path=collection_zip(tmp_path)).json()
    old = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(old["id"], phase=Phase.FAILED, finished=1.0, message="boom")
    r = client.post(f"/api/jobs/{old['id']}/retry")
    assert r.status_code == 201, r.text
    assert r.json()["databases"] == ["alpha", "beta"] and "--db_ids alpha beta" in app.state.manager.get(r.json()["id"]).script


# --- fix round 1, item 3: no collection may take a name the importer treats as a collection of its own ----------------

@pytest.mark.parametrize("name", ["uploaded", "Uploaded", "UPLOADED", "spider", "BIRD"])
def test_a_name_the_importer_treats_as_a_collection_is_refused_on_a_fresh_demo(tmp_path, gui_dist, name):
    """A demo with no Uploaded entry yet, and Spider with paper results only: Uploaded (any case), the collections and
    the datasets of the paper results are taken."""
    d = tmp_path / "fresh"
    d.mkdir()
    (d / "abiss_demo_data.json").write_text(json.dumps({
        "models": {"council": [], "generators": []}, "validation_stages": [], "databases": [],
        "collections": [{"id": "BIRD", "name": "BIRD", "status": "replay", "n_databases": 0}], "question_index": [],
        "paper_results": {"ablation": {"bird": {}, "spider": {}}}}))
    a = make_app(tmp_path, d, gui_dist)
    for path in (collection_zip(tmp_path), small_csv(tmp_path)):
        r = upload(tc(a), name=name, path=path)
        assert r.status_code == 400 and "already used" in r.json()["error"], r.text


# --- fix round 1, item 10: a local run of many databases (--operator, --max-upload-mb) --------------------------------

def test_max_upload_mb_raises_every_size_limit_of_an_upload_and_the_settings_say_it(tmp_path, data_dir, gui_dist):
    a = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                   poll_interval=None, max_upload_mb=2000)
    assert tc(a).get("/api/settings").json()["max_upload_mb"] == 2000
    assert a.state.limits.unpacked_bytes == 2000 * 2**20 and a.state.limits.db_bytes >= 2000 * 2**20
    assert a.state.limits.deadline_s >= 300
    default = make_app(tmp_path / "d", data_dir, gui_dist)
    assert tc(default).get("/api/settings").json()["max_upload_mb"] == 200


def test_the_operator_has_no_database_count_nor_candidate_cap(op_client, tmp_path):
    names = tuple(f"db_{c}" for c in "abcdefghijk")  # BIRD's 11
    up = upload(op_client, name="bird_dev", path=collection_zip(tmp_path, names=names)).json()
    assert len(up["databases"]) == 11
    r = op_client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}})
    assert r.status_code == 200, r.text  # 11 x 12 candidates: no cap for the operator


# --- fix round 2: --max-upload-mb reaches a lone file too (a .sql dump not in a .zip) ---------------------------------

def test_max_upload_mb_raises_the_limits_of_a_lone_sql_dump_as_of_a_zipped_one(tmp_path, data_dir, gui_dist, monkeypatch):
    """A dump just above the default database size (made small here): refused by default, accepted with the flag, as a
    lone .sql and inside a .zip alike."""
    import abiss_gateway.convert as convert
    monkeypatch.setattr(convert, "MAX_DB_BYTES", 64 * 1024)
    dump = tmp_path / "big.sql"
    dump.write_text("CREATE TABLE t (x TEXT);\nINSERT INTO t WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 "
                    "FROM c WHERE n < 2000) SELECT printf('%0100d', n) FROM c;\n")
    zipped = tmp_path / "big.zip"
    with zipfile.ZipFile(zipped, "w") as z:
        z.write(dump, "big.sql")
    default = make_app(tmp_path / "default", data_dir, gui_dist)
    raised = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "raised", pod=LocalPod(tmp_path / "home"),
                        poll_interval=None, max_upload_mb=1)  # databases up to max(64 KiB, 3 MiB)
    for i, path in enumerate((dump, zipped)):
        r = upload(tc(default), name=f"big_default_{i}", path=path)
        assert r.status_code == 400 and "larger than" in r.json()["error"], r.text
        r = upload(tc(raised), name=f"big_raised_{i}", path=path)
        assert r.status_code == 200, r.text


# --- display names: the name a visitor typed keeps its case on screen; the id stays lowercase -------------------------

def test_the_typed_name_keeps_its_case_as_the_label_and_the_id_is_lowercase(client, app, tmp_path):
    from abiss_gateway.server import clean_label, clean_name
    assert clean_label("  DataHealth DBs ") == "DataHealth_DBs" and clean_name("  DataHealth DBs ") == "datahealth_dbs"
    assert clean_label("Città Sanità") == "Citta_Sanita"
    r = upload(client, name="DataHealth DBs", path=collection_zip(tmp_path))
    assert r.status_code == 200, r.text
    assert r.json()["db_id"] == "datahealth_dbs" and r.json()["label"] == "DataHealth_DBs"
    assert (app.state.state_dir / "uploads" / r.json()["upload_id"] / "databases").is_dir()
    # APFS does not tell the two apart: one name
    again = upload(client, name="datahealth_dbs", path=collection_zip(tmp_path))
    assert again.status_code == 400 and "already used" in again.json()["error"]
    job = client.post("/api/jobs", json={"upload_id": r.json()["upload_id"], "settings": {}}).json()
    assert job["db_id"] == "datahealth_dbs" and job["label"] == "DataHealth_DBs" and job["id"].endswith("-datahealth_dbs")
    saved = json.loads((app.state.state_dir / "jobs.json").read_text())["jobs"][0]
    assert saved["label"] == "DataHealth_DBs"
    single = upload(client, name="BikeShare", path=small_csv(tmp_path)).json()
    assert single["db_id"] == "bikeshare" and single["label"] == "BikeShare"


def test_a_job_of_a_jobs_json_without_a_label_has_none(tmp_path, data_dir, gui_dist):
    a = make_app(tmp_path, data_dir, gui_dist)
    up = upload(tc(a), name="Toy", path=small_csv(tmp_path)).json()
    job = tc(a).post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    stop_all(tmp_path, a)
    f = tmp_path / "state" / "jobs.json"
    data = json.loads(f.read_text())
    del data["jobs"][0]["label"]
    f.write_text(json.dumps(data))
    b = make_app(tmp_path, data_dir, gui_dist)
    assert next(j for j in tc(b).get("/api/jobs").json() if j["id"] == job["id"])["label"] is None
    stop_all(tmp_path, b)


def test_the_readme_of_a_download_names_the_upload_by_its_label_and_the_zip_file_by_its_id(client, data_dir, tmp_path):
    import io
    upload(client, name="DataHealth DBs", path=collection_zip(tmp_path))
    mark_collection_imported(data_dir, "datahealth_dbs")
    r = client.get("/api/export/datahealth_dbs.zip")
    assert r.status_code == 200 and "datahealth_dbs_abiss_benchmark.zip" in r.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        readme = zf.read("README.md").decode()
    assert "# ABISS benchmark for the collection `DataHealth_DBs`" in readme
    assert "--db_name datahealth_dbs" in readme  # the commands keep the id
    upload(client, name="BikeShare", path=small_csv(tmp_path))
    mark_imported(data_dir, "bikeshare")
    with zipfile.ZipFile(io.BytesIO(client.get("/api/export/bikeshare.zip").content)) as zf:
        assert "# ABISS benchmark for database `BikeShare`" in zf.read("README.md").decode()


# --- keys confirmed or corrected by the visitor (CSV and Excel) -------------------------------------------------------

def _keys_of(meta, table):
    return {(k["kind"], k["column"], (k["references"] or {}).get("table"), bool(k.get("inferred")), bool(k.get("chosen")))
            for t in meta["tables"] if t["name"] == table for k in t["keys"]}


def test_the_visitor_corrects_the_inferred_keys_of_a_csv_upload(client):
    up = upload(client).json()
    trips = next(t for t in up["tables"] if t["name"] == "trips")
    assert any(k["inferred"] for k in trips["keys"])
    fks = {k["column"]: k["references"] for k in trips["keys"] if k["kind"] == "foreign"}
    # keep the primary key, drop every foreign key but the first
    first = sorted(fks)[0]
    pk = next(k["column"] for k in trips["keys"] if k["kind"] == "primary")
    r = client.post("/api/keys", json={"upload_id": up["upload_id"], "tables": {"trips": {
        "primary_key": pk, "foreign_keys": {first: fks[first]}}}})
    assert r.status_code == 200, r.text
    keys = _keys_of(r.json(), "trips")
    assert keys == {("primary", pk, None, False, True), ("foreign", first, fks[first]["table"], False, True)}
    # the other tables keep their inferred keys, and the upload's meta holds the change
    stations = next(t for t in r.json()["tables"] if t["name"] == "stations")
    assert all(k["inferred"] and not k.get("chosen") for k in stations["keys"])
    job = client.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}})
    assert job.status_code == 200, job.text
    # after the job is submitted the keys stay as they are
    again = client.post("/api/keys", json={"upload_id": up["upload_id"], "tables": {"trips": {"primary_key": None}}})
    assert again.status_code == 409


def test_keys_that_do_not_hold_are_refused_and_change_nothing(client):
    up = upload(client).json()
    r = client.post("/api/keys", json={"upload_id": up["upload_id"], "tables": {"trips": {"primary_key": "bike_id"}}})
    assert r.status_code == 400 and "cannot be the primary key" in r.json()["error"]
    r = client.post("/api/keys", json={"upload_id": up["upload_id"], "tables": {"nope": {"primary_key": None}}})
    assert r.status_code == 400 and "No table" in r.json()["error"]
    assert client.post("/api/keys", json={"upload_id": "nope", "tables": {}}).status_code == 404


def test_the_keys_of_a_sqlite_upload_are_declared_and_cannot_be_changed(client, tmp_path):
    import sqlite3
    db = tmp_path / "decl.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    con.commit()
    con.close()
    up = upload(client, name="declared", path=db).json()
    r = client.post("/api/keys", json={"upload_id": up["upload_id"], "tables": {"t": {"primary_key": None}}})
    assert r.status_code == 400 and "CSV and Excel" in r.json()["error"]


# --- a smaller system under test (gateway --extra-system) ----------------------------------------------------------------

def test_a_smaller_system_is_offered_and_accepted_only_with_extra_system_and_a_benchmark(tmp_path, data_dir, gui_dist):
    def app_with(sub, **kw):
        return create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / sub / "state",
                          pod=LocalPod(tmp_path / sub / "home"), poll_interval=None, **kw)
    bench = lambda job, path: None  # noqa: E731
    offered = tc(app_with("on", extra_system=True, on_benchmark=bench))
    assert offered.get("/api/settings").json()["extra_systems"] == ["Qwen2.5-7B-Instruct"]
    assert offered.get("/api/settings").json()["defaults"]["extra_systems"] == []
    for sub, kw in (("off", {"on_benchmark": bench}), ("nobench", {"extra_system": True})):
        c = tc(app_with(sub, **kw))
        assert c.get("/api/settings").json()["extra_systems"] == []
        up = upload(c).json()
        r = c.post("/api/jobs", json={"upload_id": up["upload_id"],
                                      "settings": {"extra_systems": ["Qwen2.5-7B-Instruct"]}})
        assert r.status_code == 400 and "--extra-system" in r.json()["error"], (sub, r.text)
    up = upload(offered).json()
    r = offered.post("/api/script", json={"upload_id": up["upload_id"],
                                          "settings": {"extra_systems": ["Qwen2.5-32B-Instruct"]}})
    assert r.status_code == 400 and "Unknown smaller system" in r.json()["error"]
    r = offered.post("/api/script", json={"upload_id": up["upload_id"],
                                          "settings": {"extra_systems": ["Qwen2.5-7B-Instruct"]}})
    assert r.status_code == 200, r.text
