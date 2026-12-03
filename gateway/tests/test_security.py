"""Final-review fixes of the HTTP API: the operator token (I5), Host/Origin/Content-Type checks (I5), removal of a
finished database (I4), what a visitor may queue (I7), the sweep of old uploads (I7), run.sh hidden from visitors (M8),
and a .sql upload refused over HTTP (C1)."""
import json
import os
import time

import pytest
from starlette.testclient import TestClient

from abiss_gateway.manager import Phase
from abiss_gateway.pod import LocalPod
from abiss_gateway.server import create_app

from test_server import BASE, SLEEP_RUN, data_dir, gui_dist, small_csv, stop_all, tc, upload  # noqa: F401


def make(tmp_path, data_dir, gui_dist, operator=False, **kw):  # noqa: F811
    return create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                      operator=operator, poll_interval=None, **kw)


@pytest.fixture
def op_app(tmp_path, data_dir, gui_dist):  # noqa: F811
    a = make(tmp_path, data_dir, gui_dist, operator=True)
    yield a
    stop_all(tmp_path, a)


@pytest.fixture
def app(tmp_path, data_dir, gui_dist):  # noqa: F811
    a = make(tmp_path, data_dir, gui_dist)
    yield a
    stop_all(tmp_path, a)


def no_token(app):
    return TestClient(app, base_url=BASE)


def wrong_token(app):
    return TestClient(app, base_url=BASE, headers={"X-Operator-Token": "guess"})


# --- I5: the operator token ------------------------------------------------------------------------------------

def test_operator_mode_has_a_random_token_and_plain_mode_none(app, op_app, tmp_path, data_dir, gui_dist):
    assert app.state.operator_token is None
    token = op_app.state.operator_token
    assert isinstance(token, str) and len(token) >= 20
    assert make(tmp_path, data_dir, gui_dist, operator=True).state.operator_token != token


def test_health_says_whether_the_token_is_right(op_app):
    assert tc(op_app).get("/api/health").json()["operator_ok"] is True
    assert wrong_token(op_app).get("/api/health").json()["operator_ok"] is False
    assert no_token(op_app).get("/api/health").json() == {"pod": "ok", "operator": True, "council_server": False,
                                                         "resident": False, "operator_ok": False}


@pytest.mark.parametrize("client_of", [no_token, wrong_token])
def test_an_edited_script_needs_the_token(op_app, client_of):
    c = client_of(op_app)
    up = upload(c).json()
    r = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN})
    assert r.status_code == 403 and "operator token" in r.json()["error"]
    assert tc(op_app).post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {},
                                               "script": SLEEP_RUN}).status_code == 200


def test_the_retry_of_an_edited_script_needs_the_token(op_app):
    c = tc(op_app)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN}).json()
    op_app.state.manager._update(job["id"], phase=Phase.FAILED, message="boom")
    assert no_token(op_app).post(f"/api/jobs/{job['id']}/retry").status_code == 403
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 201


def test_the_stop_of_the_council_server_needs_the_token(op_app):
    calls = []
    op_app.state.manager.pod.stop = lambda cwd: calls.append(cwd)
    assert wrong_token(op_app).post("/api/council-server/stop").status_code == 403
    assert calls == []
    assert tc(op_app).post("/api/council-server/stop").status_code == 200


def test_main_prints_the_token_once_and_passes_it_and_the_hosts(tmp_path, monkeypatch, capsys):
    import abiss_gateway.__main__ as main_module
    seen = {}
    monkeypatch.setattr(main_module, "create_app", lambda **kw: seen.setdefault("app", kw))
    monkeypatch.setattr(main_module, "make_on_finished", lambda **kw: None)
    monkeypatch.setattr(main_module.uvicorn, "run", lambda *a, **k: None)
    main_module.main(["--pod", f"local:{tmp_path / 'home'}", "--operator"])
    token = seen["app"]["operator_token"]
    assert token and capsys.readouterr().out.count(token) == 1
    assert {"127.0.0.1", "localhost"} <= set(seen["app"]["allowed_hosts"])
    seen.clear()
    main_module.main(["--pod", f"local:{tmp_path / 'home'}"])
    assert seen["app"]["operator_token"] is None


# --- I5: Host, Origin, Content-Type ---------------------------------------------------------------------------

def test_a_foreign_host_header_is_refused(app):
    assert TestClient(app, base_url="http://evil.example").get("/api/health").status_code == 400
    assert TestClient(app, base_url="http://localhost:8765").get("/api/health").status_code == 200
    assert tc(app).get("/api/health").status_code == 200


def test_an_unsafe_request_from_a_foreign_origin_is_refused(app):
    c = tc(app)
    up = upload(c).json()
    r = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}},
               headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    assert c.delete("/api/uploads/bikeshare_toy", headers={"Origin": "null"}).status_code == 403
    r = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}},
               headers={"Origin": "http://127.0.0.1"})
    assert r.status_code == 200


def test_an_origin_on_another_port_or_scheme_of_the_same_host_is_refused(app):
    """Fix wave 2, item 6: the Origin must be the scheme, host and port that the request came to (any page served on
    localhost:<another port> is another site)."""
    c = TestClient(app, base_url="http://127.0.0.1:8765")
    up = upload(c).json()
    job = {"upload_id": up["upload_id"], "settings": {}}
    for origin in ("http://127.0.0.1:3000", "http://127.0.0.1", "https://127.0.0.1:8765", "http://localhost:8765",
                   "http://127.0.0.1:notaport"):
        assert c.post("/api/script", json=job, headers={"Origin": origin}).status_code == 403, origin
    assert c.post("/api/script", json=job, headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200
    # the default port may be written or left out
    plain = TestClient(app, base_url="http://127.0.0.1")
    for origin in ("http://127.0.0.1", "http://127.0.0.1:80"):
        assert plain.post("/api/script", json=job, headers={"Origin": origin}).status_code == 200, origin
    # the GUI's dev server (vite, port 5173) proxies /api with its own Host: the page and the request agree
    dev = TestClient(app, base_url="http://localhost:5173")
    assert dev.post("/api/script", json=job, headers={"Origin": "http://localhost:5173"}).status_code == 200


def test_json_endpoints_need_the_json_content_type(app):
    c = tc(app)
    up = upload(c).json()
    body = json.dumps({"upload_id": up["upload_id"], "settings": {}})
    for url in ("/api/jobs", "/api/script"):
        r = c.post(url, content=body, headers={"Content-Type": "text/plain"})
        assert r.status_code == 415 and "application/json" in r.json()["error"]
    assert c.get("/api/jobs").json() == []


# --- I4: a finished database is removed by the operator only --------------------------------------------------

def _ready_db(c, app, data_dir):  # noqa: F811
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(job["id"], phase=Phase.READY)
    f = data_dir / "abiss_demo_data.json"
    demo = json.loads(f.read_text())
    demo["databases"].append({"id": "bikeshare_toy", "dataset": "Uploaded"})
    f.write_text(json.dumps(demo))
    return job


def test_a_visitor_cannot_remove_a_finished_database(app, data_dir):  # noqa: F811
    c = tc(app)
    _ready_db(c, app, data_dir)
    r = c.delete("/api/uploads/bikeshare_toy")
    assert r.status_code == 403 and "operator" in r.json()["error"]
    assert app.state.uploads.by_db("bikeshare_toy") is not None


def test_the_operator_removes_a_finished_database_with_the_token(op_app, data_dir):  # noqa: F811
    _ready_db(tc(op_app), op_app, data_dir)
    assert no_token(op_app).delete("/api/uploads/bikeshare_toy").status_code == 403
    assert tc(op_app).delete("/api/uploads/bikeshare_toy").status_code == 200


def test_a_visitor_still_removes_a_failed_or_unstarted_upload(app):
    c = tc(app)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(job["id"], phase=Phase.FAILED, message="boom")
    assert c.delete("/api/uploads/bikeshare_toy").status_code == 200


# --- I7: what a visitor may queue -----------------------------------------------------------------------------

def test_a_visitor_run_is_capped_in_candidates(app, op_app):
    from abiss_gateway.server import MAX_VISITOR_CANDIDATES
    assert MAX_VISITOR_CANDIDATES == 24
    big = {"styles": ["formal", "colloquial", "interrogative"]}  # 36 candidates
    c = tc(app)
    up = upload(c).json()
    for url in ("/api/script", "/api/jobs"):
        r = c.post(url, json={"upload_id": up["upload_id"], "settings": big})
        assert r.status_code == 400 and "at most 24 candidates" in r.json()["error"] and "36" in r.json()["error"]
    o = tc(op_app)  # same state folder: another name
    up = upload(o, name="operator_db").json()
    assert o.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": big}).status_code == 200


def test_one_queued_or_running_job_per_database(app):
    c = tc(app)
    up = upload(c).json()
    assert c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).status_code == 200
    r = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}})
    assert r.status_code == 409 and "already queued or running" in r.json()["error"]


def test_the_queue_of_visitors_is_bounded(app, tmp_path):
    from abiss_gateway.server import MAX_QUEUED
    c = tc(app)
    codes = []
    for i in range(MAX_QUEUED + 1):
        up = upload(c, name=f"db_{i}", path=small_csv(tmp_path)).json()
        codes.append(c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}))
    assert [r.status_code for r in codes] == [200] * MAX_QUEUED + [409]
    assert "queue is full" in codes[-1].json()["error"]


def test_old_uploads_without_a_job_are_swept_and_the_others_kept(tmp_path, data_dir, gui_dist):  # noqa: F811
    from abiss_gateway.server import UPLOAD_TTL_S
    a = make(tmp_path, data_dir, gui_dist)
    c = tc(a)
    stale = upload(c, name="stale_db", path=small_csv(tmp_path)).json()
    fresh = upload(c, name="fresh_db", path=small_csv(tmp_path)).json()
    with_job = upload(c, name="job_db", path=small_csv(tmp_path)).json()
    c.post("/api/jobs", json={"upload_id": with_job["upload_id"], "settings": {}})
    imported = upload(c, name="plan_b", path=small_csv(tmp_path)).json()
    f = data_dir / "abiss_demo_data.json"
    demo = json.loads(f.read_text())
    demo["databases"].append({"id": "plan_b", "dataset": "Uploaded"})
    f.write_text(json.dumps(demo))
    old = time.time() - UPLOAD_TTL_S - 60
    for up in (stale, with_job, imported):
        os.utime(a.state.uploads.root / up["upload_id"] / "meta.json", (old, old))
    assert a.state.sweep_uploads() == ["stale_db"]
    assert {m["db_id"] for m in a.state.uploads.metas()} == {"fresh_db", "job_db", "plan_b"}
    # at start too
    os.utime(a.state.uploads.root / fresh["upload_id"] / "meta.json", (old, old))
    make(tmp_path, data_dir, gui_dist)
    assert {m["db_id"] for m in a.state.uploads.metas()} == {"job_db", "plan_b"}
    stop_all(tmp_path, a)


# --- M8: run.sh is not shown to visitors ----------------------------------------------------------------------

def test_the_job_list_hides_run_sh_from_visitors(op_app):
    o = tc(op_app)
    up = upload(o).json()
    o.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": SLEEP_RUN})
    assert [j["script"] for j in no_token(op_app).get("/api/jobs").json()] == [""]
    assert [j["script"] for j in o.get("/api/jobs").json()] == [SLEEP_RUN]


# --- C1 over HTTP ---------------------------------------------------------------------------------------------

def test_a_sql_upload_with_attach_is_refused_with_one_line(app, tmp_path):
    victim = tmp_path / "History"
    victim.write_bytes(b"")
    src = tmp_path / "dump.sql"
    src.write_text(f"ATTACH DATABASE '{victim}' AS v;\nCREATE TABLE t AS SELECT 1 AS x;\n")
    r = upload(tc(app), name="evil_db", path=src)
    assert r.status_code == 400 and "ATTACH" in r.json()["error"] and "not allowed" in r.json()["error"]
    assert app.state.uploads.by_db("evil_db") is None


# --- I8: a removed database leaves the pod too; the end-of-day cleanup -----------------------------------------

def test_delete_removes_the_pod_copies_of_the_jobs_of_the_database(app, tmp_path):
    c = tc(app)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    pod_copy = tmp_path / "home" / "abiss-live" / "jobs" / job["id"]
    (pod_copy / "run").mkdir(parents=True)
    other = tmp_path / "home" / "abiss-live" / "jobs" / "another-job"
    other.mkdir(parents=True)
    app.state.manager._update(job["id"], phase=Phase.FAILED, message="boom")
    assert c.delete("/api/uploads/bikeshare_toy").status_code == 200
    assert not pod_copy.exists() and other.is_dir()


def test_delete_succeeds_when_the_pod_cannot_be_reached(app):
    from abiss_gateway.pod import BridgeError
    c = tc(app)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    app.state.manager._update(job["id"], phase=Phase.FAILED, message="boom")

    def unreachable(job_id):
        raise BridgeError("tab closed")
    app.state.manager.pod.remove_job_dir = unreachable
    assert c.delete("/api/uploads/bikeshare_toy").status_code == 200


def test_a_retried_generation_leaves_no_orphan_on_the_laptop_or_the_pod(app, tmp_path):
    """The retry drops the old job: its staged database and its pod copy go with it, or neither the delete nor the
    end-of-day cleanup could ever find them (they walk the jobs of jobs.json)."""
    c = tc(app)
    up = upload(c).json()
    old = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    pod_copy = tmp_path / "home" / "abiss-live" / "jobs" / old["id"]
    (pod_copy / "run").mkdir(parents=True)
    app.state.manager._update(old["id"], phase=Phase.FAILED, message="boom", started=1.0)
    assert (app.state.state_dir / "jobs" / old["id"] / "db").is_dir()
    assert c.post(f"/api/jobs/{old['id']}/retry").status_code == 201
    assert not (app.state.state_dir / "jobs" / old["id"]).exists()
    assert not pod_copy.exists()


# --- fix wave 2, item 4: what a visitor may upload -----------------------------------------------------------------

def test_a_visitor_has_at_most_three_uploads_without_a_run(app, op_app, tmp_path):
    from abiss_gateway.server import MAX_PENDING_UPLOADS
    assert MAX_PENDING_UPLOADS == 3
    c = tc(app)
    ups = [upload(c, name=f"wait_{i}", path=small_csv(tmp_path)) for i in range(3)]
    assert [r.status_code for r in ups] == [200] * 3
    r = upload(c, name="wait_3", path=small_csv(tmp_path))
    assert r.status_code == 429 and "\n" not in r.json()["error"] and "3 uploads" in r.json()["error"]
    assert not any("wait_3" in str(p) for p in (tmp_path / "state" / "uploads").glob("*/*"))  # nothing kept
    # one of them gets its run: room for one more
    assert c.post("/api/jobs", json={"upload_id": ups[0].json()["upload_id"], "settings": {}}).status_code == 200
    assert upload(c, name="wait_3", path=small_csv(tmp_path)).status_code == 200
    # the operator is not limited (same state folder)
    assert upload(tc(op_app), name="operator_db", path=small_csv(tmp_path)).status_code == 200


def test_a_visitor_upload_over_the_storage_cap_is_refused(tmp_path, data_dir, gui_dist):  # noqa: F811
    from abiss_gateway.server import MAX_UPLOAD_STORAGE
    assert MAX_UPLOAD_STORAGE == 2**30
    a = make(tmp_path, data_dir, gui_dist, max_upload_storage=30_000)
    c = tc(a)
    rows = "".join(f"{i},{'x' * 40}\n" for i in range(800))  # about 36 KB
    r = upload(c, name="too_much", path=small_csv(tmp_path, "id,v\n" + rows))
    assert r.status_code == 413 and "\n" not in r.json()["error"] and "uploads" in r.json()["error"]
    # the source fits, but not with its converted database
    rows = "".join(f"{i},{'x' * 40}\n" for i in range(400))  # about 18 KB, its SQLite about as much
    r = upload(c, name="converted_too_big", path=small_csv(tmp_path, "id,v\n" + rows))
    assert r.status_code == 413 and "\n" not in r.json()["error"]
    assert list((tmp_path / "state" / "uploads").iterdir()) == []
    assert upload(c, name="small_db", path=small_csv(tmp_path)).status_code == 200


def test_the_operator_is_not_held_by_the_storage_cap(tmp_path, data_dir, gui_dist):  # noqa: F811
    a = make(tmp_path, data_dir, gui_dist, operator=True, max_upload_storage=1000)
    rows = "".join(f"{i},{'x' * 40}\n" for i in range(800))
    assert upload(tc(a), name="big_db", path=small_csv(tmp_path, "id,v\n" + rows)).status_code == 200
    assert upload(no_token(a), name="visitor_db", path=small_csv(tmp_path)).status_code == 413


# --- fix wave 2 follow-up: jobless uploads must not block the booth -----------------------------------------------

def _age(app, up, seconds):
    t = time.time() - seconds
    os.utime(app.state.uploads.root / up["upload_id"] / "meta.json", (t, t))


def test_a_full_set_of_jobless_uploads_makes_room_by_evicting_the_oldest_one_past_10_min(app, tmp_path):
    c = tc(app)
    ups = [upload(c, name=f"wait_{i}", path=small_csv(tmp_path)).json() for i in range(3)]
    _age(app, ups[0], 20 * 60)
    _age(app, ups[1], 11 * 60)
    r = upload(c, name="wait_3", path=small_csv(tmp_path))
    assert r.status_code == 200, r.text
    left = {m["db_id"] for m in app.state.uploads.metas()}
    assert left == {"wait_1", "wait_2", "wait_3"}  # only the oldest went


def test_when_no_jobless_upload_is_10_min_old_the_refusal_says_when_to_try_again(app, tmp_path):
    c = tc(app)
    ups = [upload(c, name=f"wait_{i}", path=small_csv(tmp_path)).json() for i in range(3)]
    _age(app, ups[1], 6 * 60)  # makes room in 4 min
    r = upload(c, name="wait_3", path=small_csv(tmp_path))
    assert r.status_code == 429
    msg = r.json()["error"]
    assert "\n" not in msg and "3 uploads" in msg and "about 4 min" in msg, msg


def test_the_operators_uploads_use_no_visitor_slot_and_are_never_evicted(op_app, tmp_path):
    o, v = tc(op_app), no_token(op_app)
    mine = [upload(o, name=f"op_{i}", path=small_csv(tmp_path)).json() for i in range(3)]
    for up in mine:
        _age(op_app, up, 30 * 60)
    visitors = [upload(v, name=f"wait_{i}", path=small_csv(tmp_path)) for i in range(3)]
    assert [r.status_code for r in visitors] == [200] * 3
    r = upload(v, name="wait_3", path=small_csv(tmp_path))
    assert r.status_code == 429  # the visitors' three are young; the operator's old ones are not theirs to evict
    assert {f"op_{i}" for i in range(3)} <= {m["db_id"] for m in op_app.state.uploads.metas()}
    assert upload(o, name="op_3", path=small_csv(tmp_path)).status_code == 200


def test_jobless_visitor_uploads_go_after_15_min_swept_every_2_min_the_operators_later(op_app, tmp_path):
    from abiss_gateway.server import OPERATOR_UPLOAD_TTL_S, SWEEP_EVERY_S, UPLOAD_TTL_S
    assert (UPLOAD_TTL_S, SWEEP_EVERY_S, OPERATOR_UPLOAD_TTL_S) == (15 * 60, 120, 2 * 3600)
    o, v = tc(op_app), no_token(op_app)
    visitor = upload(v, name="visitor_db", path=small_csv(tmp_path)).json()
    mine = upload(o, name="operator_db", path=small_csv(tmp_path)).json()
    _age(op_app, visitor, 16 * 60)
    _age(op_app, mine, 16 * 60)
    assert op_app.state.sweep_uploads() == ["visitor_db"]
    _age(op_app, mine, 2 * 3600 + 60)
    assert op_app.state.sweep_uploads() == ["operator_db"]


# --- fix wave 2 follow-up: the storage cap counts jobless uploads only; a nearly full disk refuses ----------------

def test_the_storage_cap_counts_only_jobless_uploads(tmp_path, data_dir, gui_dist):  # noqa: F811
    a = make(tmp_path, data_dir, gui_dist, max_upload_storage=30_000)
    c = tc(a)
    rows = "id,v\n" + "".join(f"{i},{'x' * 40}\n" for i in range(150))  # about 7 KB, with its SQLite under 30 KB
    first = upload(c, name="first_db", path=small_csv(tmp_path, rows))
    assert first.status_code == 200, first.text
    assert c.post("/api/jobs", json={"upload_id": first.json()["upload_id"], "settings": {}}).status_code == 200
    used = sum(p.stat().st_size for p in (tmp_path / "state" / "uploads").rglob("*") if p.is_file())
    assert 2 * used > 30_000  # two of them would pass the cap if every upload counted
    second = upload(c, name="second_db", path=small_csv(tmp_path, rows))
    assert second.status_code == 200, second.text


def test_an_upload_is_refused_when_the_disk_is_nearly_full(op_app, tmp_path, monkeypatch):
    from collections import namedtuple

    from abiss_gateway import server
    assert server.MIN_FREE_DISK == 2 * 2**30
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(server.shutil, "disk_usage", lambda p: usage(10 * 2**30, 9 * 2**30, 2**30))
    for client in (no_token(op_app), tc(op_app)):
        r = upload(client, name="full_disk", path=small_csv(tmp_path))
        assert r.status_code == 507 and "\n" not in r.json()["error"] and "disk" in r.json()["error"]
    assert list((tmp_path / "state" / "uploads").iterdir()) == []
    monkeypatch.setattr(server.shutil, "disk_usage", lambda p: usage(10 * 2**40, 0, 5 * 2**40))
    assert upload(no_token(op_app), name="room_db", path=small_csv(tmp_path)).status_code == 200
