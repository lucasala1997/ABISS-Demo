"""The HTTP API in the live mode (create_app(council_server=True)): one-model settings, the run.sh of the server,
retry, and the operator's stop of the council server."""
import pytest
from starlette.testclient import TestClient

from abiss_gateway.jobs import BACKEND_SERVER, MODELS
from abiss_gateway.manager import Phase
from abiss_gateway.pod import LocalPod
from abiss_gateway.server import create_app

from test_server import data_dir, gui_dist, stop_all, tc, upload  # noqa: F401  (fixtures)


def make(tmp_path, data_dir, gui_dist, *, council_server=True, operator=False):
    return create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state",
                      pod=LocalPod(tmp_path / "home", stop_grace=2), operator=operator, poll_interval=None,
                      council_server=council_server)


@pytest.fixture
def live(tmp_path, data_dir, gui_dist):  # noqa: F811
    a = make(tmp_path, data_dir, gui_dist)
    yield a
    stop_all(tmp_path, a)


def test_health_and_settings_say_live_mode(tmp_path, data_dir, gui_dist, live):  # noqa: F811
    c = tc(live)
    assert c.get("/api/health").json()["council_server"] is True
    s = c.get("/api/settings").json()
    assert s["council_server"] is True
    assert s["defaults"]["models"] == ["gpt-oss-120b"]
    assert s["models"] == list(MODELS)  # I6: the models measured behind the server (all three)
    plain = tc(make(tmp_path, data_dir, gui_dist, council_server=False))
    assert plain.get("/api/health").json()["council_server"] is False
    assert plain.get("/api/settings").json()["council_server"] is False
    assert len(plain.get("/api/settings").json()["defaults"]["models"]) == 3


def test_live_mode_jobs_have_one_model_and_the_server_run_sh(live):
    c = tc(live)
    up = upload(c).json()
    r = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {"models": ["gpt-oss-120b", "Qwen3.5-122B-A10B-FP8"]}})
    assert r.status_code == 400 and "exactly one model" in r.json()["error"]
    # I6: the live mode serves each measured model (all three), nothing else
    r = c.post("/api/script", json={"upload_id": up["upload_id"], "settings": {"models": ["Qwen3.5-122B-A10B-FP8"]}})
    assert r.status_code == 200 and 'serve.sh" start Qwen3.5-122B-A10B-FP8' in r.json()["script"]
    r = c.post("/api/script", json={"upload_id": up["upload_id"], "settings": {"models": ["nope"]}})
    assert r.status_code == 400 and "Unknown model" in r.json()["error"]
    preview = c.post("/api/script", json={"upload_id": up["upload_id"], "settings": {"models": ["gpt-oss-120b"]}}).json()
    assert "serve.sh\" start gpt-oss-120b" in preview["script"] and preview["candidates"] == 4
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()  # defaults: one model
    assert job["settings"]["models"] == ["gpt-oss-120b"] and job["backend"] == BACKEND_SERVER
    assert "--council_backend openai_compatible" in job["script"] and job["edited"] is False


def test_retry_of_a_live_mode_job_is_not_an_edited_script(live):
    c = tc(live)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    live.state.manager._update(job["id"], phase=Phase.FAILED, message="boom")
    r = c.post(f"/api/jobs/{job['id']}/retry")
    assert r.status_code == 201, r.text
    assert "serve.sh\" start gpt-oss-120b" in r.json()["script"]


def test_retry_of_a_job_of_an_older_jobs_json_is_not_edited(tmp_path, data_dir, gui_dist):  # noqa: F811
    """A failed job of a gateway before the live mode: no backend nor edited fields, the old in-process run.sh."""
    from abiss_gateway.jobs import legacy_run_script
    a = make(tmp_path, data_dir, gui_dist, council_server=False)
    c = tc(a)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    m = a.state.manager
    m._update(job["id"], phase=Phase.FAILED, script=legacy_run_script(job["id"], job["db_id"]), edited=None)
    assert m.is_edited(m.get(job["id"])) is False
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 201


def test_stop_of_the_council_server_is_for_the_operator_only(tmp_path, data_dir, gui_dist):  # noqa: F811
    visitor = tc(make(tmp_path, data_dir, gui_dist))
    assert visitor.post("/api/council-server/stop").status_code == 403
    op = make(tmp_path, data_dir, gui_dist, operator=True)
    calls = []
    op.state.manager.pod.stop = lambda cwd: calls.append(cwd)
    r = tc(op).post("/api/council-server/stop")
    assert r.status_code == 200 and r.json() == {"stopped": False}
    assert calls == ["abiss-live/server"]


def test_stop_of_the_council_server_waits_for_the_running_job(tmp_path, data_dir, gui_dist):  # noqa: F811
    op = make(tmp_path, data_dir, gui_dist, operator=True)
    c = tc(op)
    up = upload(c).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
    op.state.manager._update(job["id"], phase=Phase.GENERATING)
    r = c.post("/api/council-server/stop")
    assert r.status_code == 409 and "cancel it" in r.json()["error"]
