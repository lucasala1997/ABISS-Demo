"""Fix wave 2, I2 residual: the leftover process group of an ended job (a stop that did not reach the pod, or a group
that outlived its stop) holds the queue until it is gone, also when the job's pod folder would be removed by a retry, a
delete, the end-of-day cleanup, or when the job was cancelled. Everything on a LocalPod: the groups really run."""
import json
import os
import signal
import time

import pytest

from abiss_gateway import cleanup
from abiss_gateway.jobs import RunSettings
from abiss_gateway.manager import JobManager, Phase
from abiss_gateway.pod import BridgeError, LocalPod, _group_alive
from abiss_gateway.server import create_app

from test_manager import FAKE_RUN, FlakyPod, Recorder, sqlite_dir, tick_until  # noqa: F401
from test_server import data_dir, gui_dist, small_csv, tc, upload  # noqa: F401

# run.sh fails at once and leaves a child behind (a vLLM worker that outlives run.sh)
LEFTOVER = """#!/bin/bash
mkdir -p run/logs
( sleep 30 ) &
printf '{"phase": "failed", "exit_code": 1}\\n' > status.json
exit 1
"""


class StopPod(FlakyPod):
    """stop_mode "ok": the real stop; "fail": BridgeError (the pod does not answer); "noop": the stop returns but the
    group lives on (a process that outlives SIGKILL)."""

    def __init__(self, inner):
        self.stop_mode = "ok"
        super().__init__(inner)

    def __getattr__(self, name):
        if name == "stop" and self.stop_mode == "fail":
            def stop(cwd):
                raise BridgeError("stop: tab closed")
            return stop
        if name == "stop" and self.stop_mode == "noop":
            return lambda cwd: None
        return super().__getattr__(name)


@pytest.fixture
def groups():
    """The pgids a test records: killed at the end whatever happened."""
    seen: list[int] = []
    yield seen
    for pgid in seen:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def pod_dir(home, job_id):
    return home / "abiss-live" / "jobs" / job_id


def pgid_of(home, job_id) -> int:
    return int((pod_dir(home, job_id) / "run" / "pid").read_text().strip())


def kill(pgid):
    os.killpg(pgid, signal.SIGKILL)
    end = time.time() + 5
    while _group_alive(pgid) and time.time() < end:
        time.sleep(0.05)


def booth_app(tmp_path, data_dir, gui_dist, pod):  # noqa: F811
    return create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=pod, operator=True,
                      poll_interval=None)


def failed_with_leftover(tmp_path, app, pod, groups, name="linger_db"):
    """A job of an upload that FAILED while its stop could not reach the pod: its group lives on (pgid returned)."""
    c = tc(app)
    up = upload(c, name=name, path=small_csv(tmp_path)).json()
    pod.stop_mode = "fail"
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": LEFTOVER}).json()
    tick_until(app.state.manager, job["id"], lambda j: j.phase is Phase.FAILED)
    pgid = pgid_of(pod.inner.home, job["id"])
    groups.append(pgid)
    assert _group_alive(pgid)
    return c, up, job["id"], pgid


def test_a_retry_stops_the_leftover_group_before_the_new_job_starts(tmp_path, data_dir, gui_dist, groups):  # noqa: F811
    pod = StopPod(LocalPod(tmp_path / "home"))
    app = booth_app(tmp_path, data_dir, gui_dist, pod)
    c, _up, old, pgid = failed_with_leftover(tmp_path, app, pod, groups)
    pod.stop_mode = "ok"  # the pod answers again
    r = c.post(f"/api/jobs/{old}/retry")
    assert r.status_code == 201, r.text
    new = r.json()["id"]
    tick_until(app.state.manager, new, lambda j: j.phase is not Phase.QUEUED)
    assert not _group_alive(pgid)  # never two runs on the GPUs
    assert not pod_dir(tmp_path / "home", old).exists()


def test_a_retry_keeps_the_folder_of_a_group_that_lives_on_and_the_queue_waits(tmp_path, data_dir, gui_dist, groups):  # noqa: F811
    pod = StopPod(LocalPod(tmp_path / "home"))
    app = booth_app(tmp_path, data_dir, gui_dist, pod)
    mgr = app.state.manager
    c, _up, old, pgid = failed_with_leftover(tmp_path, app, pod, groups)
    pod.stop_mode = "noop"  # the stop returns, the group outlives it
    r = c.post(f"/api/jobs/{old}/retry")
    assert r.status_code == 201, r.text
    new = r.json()["id"]
    assert pod_dir(tmp_path / "home", old).is_dir()  # its pid file is the only handle on the group
    for _ in range(3):
        mgr.tick()
        assert mgr.get(new).phase is Phase.QUEUED
    # a restart of the gateway: the old job is no longer in jobs.json, its group still holds the queue
    again = JobManager(pod, tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"))
    assert old in again._lingering
    kill(pgid)
    tick_until(mgr, new, lambda j: j.phase is not Phase.QUEUED)
    assert not pod_dir(tmp_path / "home", old).exists()  # removed once its group is gone


def test_a_delete_keeps_the_folder_of_a_group_that_lives_on_and_the_queue_waits(tmp_path, data_dir, gui_dist, groups):  # noqa: F811
    pod = StopPod(LocalPod(tmp_path / "home"))
    app = booth_app(tmp_path, data_dir, gui_dist, pod)
    mgr = app.state.manager
    c, _up, old, pgid = failed_with_leftover(tmp_path, app, pod, groups)
    pod.stop_mode = "noop"
    assert c.delete("/api/uploads/linger_db").status_code == 200
    assert pod_dir(tmp_path / "home", old).is_dir()
    up2 = upload(c, name="next_db", path=small_csv(tmp_path)).json()
    new = c.post("/api/jobs", json={"upload_id": up2["upload_id"], "settings": {}, "script": FAKE_RUN}).json()["id"]
    for _ in range(3):
        mgr.tick()
        assert mgr.get(new).phase is Phase.QUEUED
    kill(pgid)
    tick_until(mgr, new, lambda j: j.phase is not Phase.QUEUED)
    assert not pod_dir(tmp_path / "home", old).exists()


def test_a_delete_stops_the_leftover_group_before_the_next_job_starts(tmp_path, data_dir, gui_dist, groups):  # noqa: F811
    pod = StopPod(LocalPod(tmp_path / "home"))
    app = booth_app(tmp_path, data_dir, gui_dist, pod)
    c, _up, old, pgid = failed_with_leftover(tmp_path, app, pod, groups)
    pod.stop_mode = "ok"
    assert c.delete("/api/uploads/linger_db").status_code == 200
    up2 = upload(c, name="next_db", path=small_csv(tmp_path)).json()
    new = c.post("/api/jobs", json={"upload_id": up2["upload_id"], "settings": {}, "script": FAKE_RUN}).json()["id"]
    tick_until(app.state.manager, new, lambda j: j.phase is not Phase.QUEUED)
    assert not _group_alive(pgid)


def test_the_end_of_day_cleanup_keeps_a_living_group_and_the_next_gateway_waits_for_it(tmp_path, data_dir, gui_dist, groups,  # noqa: F811
                                                                                      sqlite_dir, capsys):  # noqa: F811
    pod = StopPod(LocalPod(tmp_path / "home"))
    app = booth_app(tmp_path, data_dir, gui_dist, pod)
    _c, _up, old, pgid = failed_with_leftover(tmp_path, app, pod, groups)
    del app  # the gateway is stopped for the cleanup
    pod.stop_mode = "noop"
    cleanup.end_of_day(pod=pod, state_dir=tmp_path / "state", data_dir=data_dir, keep=set())
    assert pod_dir(tmp_path / "home", old).is_dir()
    assert old in capsys.readouterr().out  # the operator is told
    assert json.loads((tmp_path / "state" / "jobs.json").read_text())["jobs"] == []
    mgr = JobManager(pod, tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"))
    new = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    for _ in range(3):
        mgr.tick()
        assert mgr.get(new.id).phase is Phase.QUEUED
    kill(pgid)
    tick_until(mgr, new.id, lambda j: j.phase is not Phase.QUEUED)
    assert not pod_dir(tmp_path / "home", old).exists()


def test_the_cleanup_of_a_running_job_whose_group_survives_its_stop_keeps_it(tmp_path, data_dir, gui_dist, groups,  # noqa: F811
                                                                           sqlite_dir):  # noqa: F811
    """cleanup.py stops the run of a gateway that stopped mid-job: a group that outlives the stop holds the queue."""
    pod = StopPod(LocalPod(tmp_path / "home"))
    app = booth_app(tmp_path, data_dir, gui_dist, pod)
    c = tc(app)
    up = upload(c, name="linger_db", path=small_csv(tmp_path)).json()
    job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}, "script": FAKE_RUN}).json()
    tick_until(app.state.manager, job["id"], lambda j: j.phase is Phase.GENERATING)
    pgid = pgid_of(tmp_path / "home", job["id"])
    groups.append(pgid)
    del app
    pod.stop_mode = "noop"
    cleanup.end_of_day(pod=pod, state_dir=tmp_path / "state", data_dir=data_dir, keep=set())
    assert pod_dir(tmp_path / "home", job["id"]).is_dir()
    mgr = JobManager(pod, tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"))
    new = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    mgr.tick()
    assert mgr.get(new.id).phase is Phase.QUEUED
    kill(pgid)
    tick_until(mgr, new.id, lambda j: j.phase is not Phase.QUEUED)


def test_a_cancel_whose_group_survives_the_stop_holds_the_queue(tmp_path, sqlite_dir, groups):  # noqa: F811
    pod = StopPod(LocalPod(tmp_path / "home"))
    mgr = JobManager(pod, tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"))
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    tick_until(mgr, first.id, lambda j: j.phase is Phase.GENERATING)
    pgid = pgid_of(tmp_path / "home", first.id)
    groups.append(pgid)
    pod.stop_mode = "noop"
    assert mgr.cancel(first.id).phase is Phase.CANCELLED
    for _ in range(3):
        mgr.tick()
        assert mgr.get(second.id).phase is Phase.QUEUED
    kill(pgid)
    tick_until(mgr, second.id, lambda j: j.phase is not Phase.QUEUED)
