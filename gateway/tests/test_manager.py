"""JobManager on a LocalPod: the pod home is a temp folder, run.sh really runs there."""
import json
import sqlite3
import time
from pathlib import Path

import pytest

from abiss_gateway import progress
from abiss_gateway.jobs import RunSettings, SettingsError
from abiss_gateway.manager import Job, JobManager, Phase
from abiss_gateway.pod import BridgeError, LocalPod

T = "2026-11-21 15:30:00,123"

# An operator-style run.sh with paths relative to the job folder (its cwd). It waits for a
# file named "go" before it finishes, so that a test sees the running phases; a gate gives up
# after about 20 s, so that a test that never opens it leaves no process behind.
FAKE_RUN = f"""#!/bin/bash
set -eu
gate() {{ n=0; while [ ! -f "$1" ]; do sleep 0.02; n=$((n+1)); [ $n -lt 1000 ] || exit 1; done; }}
echo x >> launches
mkdir -p run/logs run/questions run/intermediate/toy
printf '{{"phase": "started", "exit_code": null}}\\n' > status.json
echo '{{"event": "load", "stage": "question_generation"}}' >> run/usage.jsonl
gate go
echo '{{}}' > run/intermediate/toy/intermediate_initial.json
echo '{{}}' > run/intermediate/toy/intermediate_after_placeholder_check.json
gate go2
echo '[]' > run/questions/questions.json
echo '{{"event": "end", "outcome": "finished", "error_type": null}}' >> run/usage.jsonl
printf '{{"phase": "finished", "exit_code": 0}}\\n' > status.json
"""

FAILING_RUN = """#!/bin/bash
mkdir -p run/logs
printf '{"phase": "started", "exit_code": null}\\n' > status.json
echo "Traceback (most recent call last):" >> run/logs/generation.log
echo "ValueError: boom in stage 2" >> run/logs/generation.log
echo "" >> run/logs/generation.log
printf '{"phase": "failed", "exit_code": 3}\\n' > status.json
exit 3
"""


@pytest.fixture(autouse=True)
def stop_started_jobs(tmp_path):
    """Stop every run.sh that a test started and left running."""
    yield
    home = tmp_path / "home"
    for pid_file in home.glob("abiss-live/jobs/*/run/pid"):
        LocalPod(home).stop(str(pid_file.parent.parent.relative_to(home)))


@pytest.fixture
def sqlite_dir(tmp_path):
    d = tmp_path / "upload" / "toy"
    (d / "database_description").mkdir(parents=True)
    con = sqlite3.connect(d / "toy.sqlite")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    con.commit()
    con.close()
    (d / "database_description" / "t.csv").write_text("original_column_name,column_description\nid,the id\n")
    return d


class Recorder:
    def __init__(self):
        self.calls: list[tuple[Job, Path]] = []

    def __call__(self, job: Job, run_dir: Path) -> None:
        assert job.phase is Phase.IMPORTING
        assert (run_dir / "questions" / "questions.json").is_file()
        self.calls.append((job, run_dir))


class FlakyPod:
    """A LocalPod whose named methods raise BridgeError while they are in `failing`."""

    def __init__(self, inner: LocalPod):
        self.inner = inner
        self.failing: set[str] = set()
        self.fail_after: set[str] = set()  # run the call, then raise (a lost response)

    def __getattr__(self, name):
        target = getattr(self.inner, name)

        def call(*args, **kwargs):
            if name in self.failing:
                raise BridgeError(f"{name}: tab closed")
            result = target(*args, **kwargs)
            if name in self.fail_after:
                self.fail_after.discard(name)
                raise BridgeError(f"{name}: response lost")
            return result
        return call


def job_dir(job: Job) -> str:
    return f"abiss-live/jobs/{job.id}"


def tick_until(mgr: JobManager, job_id: str, pred, timeout: float = 10.0) -> Job:
    end = time.time() + timeout
    while time.time() < end:
        mgr.tick()
        job = mgr.get(job_id)
        if pred(job):
            return job
        time.sleep(0.02)
    raise AssertionError(f"timed out, job is {mgr.get(job_id)}")


def make(tmp_path, pod=None, on_finished=None):
    pod = pod or LocalPod(tmp_path / "home")
    home = pod.inner.home if isinstance(pod, FlakyPod) else pod.home
    return JobManager(pod, tmp_path / "state", on_finished or Recorder(), pod_home=str(home))


def test_phase_is_the_progress_phase():
    assert Phase is progress.Phase
    assert Phase("ready") is Phase.READY


def test_submit_queues_and_persists(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    assert job.phase is Phase.QUEUED and job.db_id == "toy" and job.stage is None
    assert job.started is None and job.finished is None and job.connection_ok
    assert job.id.endswith("-toy")
    assert job.settings["models"] == list(RunSettings.mini_run().models)
    assert job.script == FAKE_RUN
    saved = json.loads((tmp_path / "state" / "jobs.json").read_text())
    assert [j["id"] for j in saved["jobs"]] == [job.id] and saved["jobs"][0]["phase"] == "queued"
    # The inputs are staged in the state folder: the upload folder may go away
    staged = tmp_path / "state" / "jobs" / job.id / "db" / "toy"
    assert (staged / "toy.sqlite").is_file() and (staged / "database_description" / "t.csv").is_file()
    assert mgr.jobs() == [job] and mgr.get(job.id) == job


def test_submit_without_script_uses_run_script(tmp_path, sqlite_dir):
    from abiss_gateway.jobs import run_script
    job = make(tmp_path).submit("toy", sqlite_dir, RunSettings.mini_run())
    assert job.script == run_script(job.id, "toy")


def test_submit_refuses_bad_settings_and_missing_sqlite(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    bad = RunSettings(("nope",), ("LexicalVagueness",), ("formal",), ("simple",))
    with pytest.raises(SettingsError):
        mgr.submit("toy", sqlite_dir, bad)
    with pytest.raises(ValueError, match="toy.sqlite"):
        mgr.submit("toy", tmp_path, RunSettings.mini_run())
    with pytest.raises(SettingsError):
        mgr.submit("bad id", sqlite_dir, RunSettings.mini_run())
    assert mgr.jobs() == []


def test_job_ids_are_unique(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    ids = {mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN).id for _ in range(3)}
    assert len(ids) == 3


def test_submit_to_ready(tmp_path, sqlite_dir):
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    pod_home = tmp_path / "home"
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = pod_home / job_dir(job)
    assert (d / "db/toy/toy.sqlite").is_file() and (d / "db/toy/database_description/t.csv").is_file()
    assert (d / "run.sh").read_text() == FAKE_RUN
    assert 'db_ids = ["toy"]' in (d / "protocol.toml").read_text()
    assert f'uploaded = "{pod_home}/{job_dir(job)}/db"' in (d / "machine.toml").read_text()
    assert job.started is not None and job.stage is None
    (d / "go").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.VALIDATING)
    assert job.stage == 1
    (d / "go2").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert job.finished is not None and job.finished >= job.started
    assert len(rec.calls) == 1
    called, run_dir = rec.calls[0]
    assert called.id == job.id and run_dir == tmp_path / "state" / "jobs" / job.id / "run"
    assert (d / "launches").read_text() == "x\n"
    # A finished job is left alone
    mgr.tick()
    assert mgr.get(job.id) == job and len(rec.calls) == 1


def test_second_submit_waits_queued_fifo(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    third = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    tick_until(mgr, first.id, lambda j: j.phase is Phase.GENERATING)
    for _ in range(5):
        mgr.tick()
    assert mgr.get(second.id).phase is Phase.QUEUED and mgr.get(third.id).phase is Phase.QUEUED
    assert not (tmp_path / "home" / job_dir(second)).exists()
    d = tmp_path / "home" / job_dir(first)
    (d / "go").write_text(""), (d / "go2").write_text("")
    tick_until(mgr, first.id, lambda j: j.phase is Phase.READY)
    tick_until(mgr, second.id, lambda j: j.phase is Phase.GENERATING)
    assert mgr.get(third.id).phase is Phase.QUEUED
    d2 = tmp_path / "home" / job_dir(second)
    (d2 / "go").write_text(""), (d2 / "go2").write_text("")
    tick_until(mgr, second.id, lambda j: j.phase is Phase.READY)
    assert mgr.get(third.id).phase in (Phase.QUEUED, Phase.SENDING, Phase.STARTING, Phase.GENERATING)
    d3 = tmp_path / "home" / job_dir(third)
    tick_until(mgr, third.id, lambda j: j.phase is Phase.GENERATING)
    (d3 / "go").write_text(""), (d3 / "go2").write_text("")
    tick_until(mgr, third.id, lambda j: j.phase is Phase.READY)
    # All three finished, none disappeared, in submit order
    assert [(j.id, j.phase) for j in mgr.jobs()] == [(first.id, Phase.READY), (second.id, Phase.READY),
                                                      (third.id, Phase.READY)]
    # Never two at once: each job started after the one before it finished
    a, b, c = mgr.jobs()
    assert a.finished <= b.started and b.finished <= c.started


QUICK_RUN = """#!/bin/bash
mkdir -p run/logs run/questions
echo '[]' > run/questions/questions.json
echo '{"event": "end", "outcome": "finished"}' >> run/usage.jsonl
printf '{"phase": "finished", "exit_code": 0}\\n' > status.json
"""


def test_submits_from_two_threads_at_the_same_time_both_finish(tmp_path, sqlite_dir):
    import threading
    mgr = JobManager(LocalPod(tmp_path / "home"), tmp_path / "state", Recorder(),
                     pod_home=str(tmp_path / "home"), clock=lambda: 1_790_000_000.0)
    barrier = threading.Barrier(2)
    ids: list[str] = []

    def submit():
        barrier.wait()
        ids.append(mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), QUICK_RUN).id)
    threads = [threading.Thread(target=submit) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(ids)) == 2
    assert sorted(j.id for j in mgr.jobs()) == sorted(ids)
    for job_id in [j.id for j in mgr.jobs()]:
        tick_until(mgr, job_id, lambda j: j.phase is Phase.READY)
    assert [j.phase for j in mgr.jobs()] == [Phase.READY, Phase.READY]
    assert len(json.loads((tmp_path / "state/jobs.json").read_text())["jobs"]) == 2


# --- a run that dies without its final status ---------------------------------------------

def _kill_run(tmp_path, job):
    import os
    import signal
    d = tmp_path / "home" / job_dir(job)
    pod = LocalPod(tmp_path / "home")
    os.killpg(int((d / "run/pid").read_text()), signal.SIGKILL)  # no EXIT trap runs
    end = time.time() + 5
    while pod.running(job_dir(job)) and time.time() < end:
        time.sleep(0.02)
    assert not pod.running(job_dir(job))


def test_killed_run_fails_after_two_dead_polls(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    _kill_run(tmp_path, job)
    mgr.tick()
    assert mgr.get(job.id).phase is Phase.GENERATING  # one dead poll is not enough
    mgr.tick()
    failed = mgr.get(job.id)
    assert failed.phase is Phase.FAILED and failed.finished is not None
    assert failed.message.startswith("run.sh stopped without a final status")


def test_a_failed_poll_between_dead_polls_does_not_count(tmp_path, sqlite_dir):
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    _kill_run(tmp_path, job)
    mgr.tick()                       # dead 1
    pod.failing = {"running"}
    mgr.tick()                       # unknown: the bridge failed
    assert mgr.get(job.id).phase is Phase.GENERATING and not mgr.get(job.id).connection_ok
    pod.failing = set()
    mgr.tick()                       # dead 1 again
    assert mgr.get(job.id).phase is Phase.GENERATING
    mgr.tick()                       # dead 2
    assert mgr.get(job.id).phase is Phase.FAILED


def test_script_that_never_writes_status_fails_with_runner_output(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), "echo edited script forgot the status\n")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == "run.sh stopped without a final status: edited script forgot the status"


class NoProcessPod(FlakyPod):
    """start_detached creates runner.out but its Popen fails: no process, no pid file."""

    def __getattr__(self, name):
        if name == "start_detached":
            def start(remote_script, cwd):
                self.inner.put_text(f"{cwd}/run/logs/runner.out", "")
                raise BridgeError("Popen failed: response lost")
            return start
        return super().__getattr__(name)


def test_launch_that_left_no_process_fails(tmp_path, sqlite_dir):
    mgr = make(tmp_path, pod=NoProcessPod(LocalPod(tmp_path / "home")))
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == "run.sh stopped without a final status"


def test_unknown_status_phase_fails(tmp_path, sqlite_dir):
    script = "printf '{\"phase\": \"paused\", \"exit_code\": null}' > status.json\nsleep 30\n"
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert "unknown phase 'paused'" in job.message


class BrokenPod(FlakyPod):
    """put_file raises an error that is not a transport failure."""

    def __getattr__(self, name):
        if name == "put_file":
            def put_file(local, remote):
                raise ValueError("command exceeds the native-message limit; use upload for large files")
            return put_file
        return super().__getattr__(name)


def test_non_bridge_error_before_the_launch_fails_the_job_and_frees_the_queue(tmp_path, sqlite_dir):
    # SENDING: nothing runs on the pod yet, so a permanent error fails the job at once (I1 keeps this case)
    mgr = make(tmp_path, pod=BrokenPod(LocalPod(tmp_path / "home")))
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    mgr.tick()
    failed = mgr.get(first.id)
    assert failed.phase is Phase.FAILED and "native-message limit" in failed.message
    assert failed.finished is not None
    mgr.tick()
    assert mgr.get(second.id).phase is not Phase.QUEUED  # the queue moved on


def test_bridge_error_on_poll_keeps_phase(tmp_path, sqlite_dir):
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    pod.failing = {"read_text", "read_tail"}
    mgr.tick()
    lost = mgr.get(job.id)
    assert lost.phase is Phase.GENERATING and lost.connection_ok is False
    assert json.loads((tmp_path / "state/jobs.json").read_text())["jobs"][0]["connection_ok"] is False
    pod.failing = set()
    mgr.tick()
    assert mgr.get(job.id).connection_ok is True and mgr.get(job.id).phase is Phase.GENERATING


def test_bridge_error_while_sending_retries(tmp_path, sqlite_dir):
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    pod.failing = {"put_file"}
    mgr.tick()
    assert mgr.get(job.id).phase is Phase.SENDING and not mgr.get(job.id).connection_ok
    pod.failing = set()
    tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING and j.connection_ok)


def test_lost_start_response_does_not_launch_twice(tmp_path, sqlite_dir):
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    pod.fail_after = {"start_detached"}
    mgr.tick()
    assert mgr.get(job.id).phase is Phase.STARTING and not mgr.get(job.id).connection_ok
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text(""), (d / "go2").write_text("")
    tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert (d / "launches").read_text() == "x\n"


def test_restart_reloads_jobs_and_resumes_without_relaunch(tmp_path, sqlite_dir):
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    tick_until(mgr, first.id, lambda j: j.phase is Phase.GENERATING)
    before = mgr.jobs()

    again = make(tmp_path, on_finished=rec)
    assert again.jobs() == before
    assert [j.phase for j in again.jobs()] == [Phase.GENERATING, Phase.QUEUED]
    d = tmp_path / "home" / job_dir(first)
    (d / "go").write_text(""), (d / "go2").write_text("")
    tick_until(again, first.id, lambda j: j.phase is Phase.READY)
    assert (d / "launches").read_text() == "x\n"
    assert again.get(second.id).phase in (Phase.QUEUED, Phase.SENDING, Phase.STARTING, Phase.GENERATING)


def test_restart_during_import_imports_again(tmp_path, sqlite_dir):
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    rec = Recorder()
    mgr = make(tmp_path, pod=pod, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text(""), (d / "go2").write_text("")
    pod.failing = {"get_dir"}
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.IMPORTING)
    mgr.tick()
    assert mgr.get(job.id).phase is Phase.IMPORTING and not mgr.get(job.id).connection_ok
    pod.failing = set()
    again = make(tmp_path, pod=pod, on_finished=rec)
    tick_until(again, job.id, lambda j: j.phase is Phase.READY)
    assert len(rec.calls) == 1


def test_failed_run_reports_the_last_log_line(tmp_path, sqlite_dir):
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAILING_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert "ValueError: boom in stage 2" in job.message
    assert job.finished is not None and rec.calls == []


def test_on_finished_error_fails_the_job(tmp_path, sqlite_dir):
    def broken(job, run_dir):
        raise RuntimeError("import:run exited with 1")
    mgr = make(tmp_path, on_finished=broken)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text(""), (d / "go2").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert "import:run exited with 1" in job.message


def test_cancel_queued_and_running(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    third = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    assert mgr.cancel(second.id).phase is Phase.CANCELLED
    tick_until(mgr, first.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(first)
    cancelled = mgr.cancel(first.id)
    assert cancelled.phase is Phase.CANCELLED and cancelled.finished is not None
    # The killed run.sh never gets past its "go" gates
    (d / "go").write_text(""), (d / "go2").write_text("")
    time.sleep(0.3)
    assert json.loads((d / "status.json").read_text())["phase"] == "started"
    tick_until(mgr, third.id, lambda j: j.phase is Phase.GENERATING)
    assert mgr.get(first.id).phase is Phase.CANCELLED  # a failed status.json does not revive it
    assert mgr.get(second.id).phase is Phase.CANCELLED
    assert not (tmp_path / "home" / job_dir(second)).exists()
    assert mgr.cancel(second.id).phase is Phase.CANCELLED  # idempotent
    with pytest.raises(KeyError):
        mgr.get("nope")


def test_cancel_finished_job_is_refused(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAILING_RUN)
    tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    with pytest.raises(ValueError):
        mgr.cancel(job.id)


# --- The real run.sh of jobs.run_script, with a stub env.sh and a fake python -----------------

FAKE_PYTHON = f"""#!/bin/bash
# Plays the venv python running do_question_generation.py
[ "$1" = do_question_generation.py ] || {{ echo "unexpected script $1"; exit 9; }}
out=""; config=""; dbs=""
while [ $# -gt 0 ]; do
    case "$1" in
        --output_path) out="$2"; shift ;;
        --config) config="$2"; shift ;;
        --db_ids) dbs="$2"; shift ;;
    esac
    shift
done
[ -f "$config" ] || {{ echo "no config $config"; exit 9; }}
[ "$dbs" = toy ] || {{ echo "db_ids $dbs"; exit 9; }}
[ -n "$ABISS_USAGE_LOG" ] && [ "$STUB_ENV" = loaded ] || {{ echo "env missing"; exit 9; }}
echo "{T} - validators.information_sufficiency - INFO - [information_sufficiency] answerable: 2 checked, 2 reached, 0 removed"
echo '[]' > "$out"
echo '{{"event": "end", "outcome": "finished", "error_type": null}}' >> "$ABISS_USAGE_LOG"
"""


def install_pod_env(home: Path, env_sh: str) -> None:
    root = home / "abiss-live"
    (root / "ABISS-dev").mkdir(parents=True)
    (root / ".venv/bin").mkdir(parents=True)
    (root / "env.sh").write_text(env_sh)
    py = root / ".venv/bin/python"
    py.write_text(FAKE_PYTHON)
    py.chmod(0o755)


def test_real_run_script_reaches_ready(tmp_path, sqlite_dir):
    install_pod_env(tmp_path / "home", "export STUB_ENV=loaded\nexport VLLM_USE_DEEP_GEMM=0\n")
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run())
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    status = json.loads((tmp_path / "home" / job_dir(job) / "status.json").read_text())
    assert status == {"phase": "finished", "exit_code": 0}
    run_dir = rec.calls[0][1]
    assert "information_sufficiency" in (run_dir / "logs/generation.log").read_text()
    assert (run_dir / "questions/questions.json").read_text() == "[]\n"


def test_real_run_script_fails_on_unset_variable_in_env_sh(tmp_path, sqlite_dir):
    # run.sh sources env.sh under set -u: an env.sh that reads an unset variable stops the job
    install_pod_env(tmp_path / "home",
                    'export STUB_ENV=loaded\nexport LD_LIBRARY_PATH="/opt/cuda/lib:$LD_LIBRARY_PATH_UNSET"\n')
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run())
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.FAILED
    assert "unbound variable" in job.message


def test_progress_never_goes_back_when_the_signals_move_on(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text("")
    tick_until(mgr, job.id, lambda j: j.phase is Phase.VALIDATING and j.stage == 1)
    usage = d / "run/usage.jsonl"
    checkpoints = d / "run/intermediate/toy"
    # The tail no longer holds a stage event (e.g. a burst of other events), the listing fails
    usage.write_text('{"event": "sampling_defaults"}\n')
    for f in checkpoints.iterdir():
        f.unlink()
    mgr.tick()
    assert (mgr.get(job.id).phase, mgr.get(job.id).stage) == (Phase.VALIDATING, 1)
    usage.write_text('{"event": "load", "stage": "information_sufficiency"}\n')
    mgr.tick()
    assert mgr.get(job.id).stage == 6 and mgr.get(job.id).message == "Validation stage 6/10"
    usage.write_text('{"event": "generate", "stage": "gt_satisfaction"}\n')
    mgr.tick()
    assert mgr.get(job.id).stage == 6
    (d / "go2").write_text("")
    tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)


# --- forget (Task 7 fix round 1: retry and delete drop finished jobs) ------------------------

def test_forget_drops_finished_jobs_and_saves(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    a = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    b = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    mgr._update(a.id, phase=Phase.FAILED)
    mgr.forget(a.id)
    assert [j.id for j in mgr.jobs()] == [b.id]
    assert [j.id for j in make(tmp_path).jobs()] == [b.id]  # saved


def test_forget_refuses_a_job_that_is_not_finished(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    a = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    with pytest.raises(ValueError):
        mgr.forget(a.id)
    with pytest.raises(KeyError):
        mgr.forget("nope")
    assert [j.id for j in mgr.jobs()] == [a.id]


def test_forget_with_files_removes_the_staged_copy(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    a = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    mgr._update(a.id, phase=Phase.CANCELLED)
    mgr.forget(a.id, remove_files=True)
    assert not (tmp_path / "state" / "jobs" / a.id).exists()


# --- Task 10b: a killed run, a run that ends without its end event, verified download ----------

@pytest.mark.parametrize("child", ["sleep 30", "sleep 30 & wait",
                                   "trap 'exit 0' TERM; sleep 30 & wait $!"])  # a child that exits 0 on TERM
def test_a_stopped_run_script_does_not_report_success(tmp_path, sqlite_dir, child):
    """bash's $? in the EXIT trap after SIGTERM is that of the last command that succeeded: the
    real run.sh wrote finished/0 for a killed run."""
    install_pod_env(tmp_path / "home", "export STUB_ENV=loaded\n")
    py = tmp_path / "home/abiss-live/.venv/bin/python"
    py.write_text(f"#!/bin/bash\necho child up >> \"$ABISS_USAGE_LOG\"\n{child}\n")
    pod = LocalPod(tmp_path / "home", stop_grace=5)
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run())
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    end = time.time() + 10
    while not (d / "run/usage.jsonl").is_file() and time.time() < end:
        time.sleep(0.02)
    pod.stop(job_dir(job))
    status = json.loads((d / "status.json").read_text())
    assert status == {"phase": "failed", "exit_code": 143}


FINISHED_WITHOUT_END = """#!/bin/bash
mkdir -p run/logs run/questions
echo '{"event": "end", "outcome": "stopped", "error_type": "Exception", "error": "x"}' >> run/usage.jsonl
printf '{"phase": "finished", "exit_code": 0}\\n' > status.json
"""


def test_finished_status_without_the_end_event_of_a_finished_generation_fails(tmp_path, sqlite_dir):
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FINISHED_WITHOUT_END)
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.FAILED
    assert job.message == "The run ended without finishing the generation"
    assert rec.calls == []


FAILING_WITH_NOISE = r"""#!/bin/bash
mkdir -p run/logs
printf '{"phase": "started", "exit_code": null}\n' > status.json
cat >> run/logs/generation.log <<'LOG'
Traceback (most recent call last):
  File "/home/someone/abiss-live/ABISS-dev/do_question_generation.py", line 412, in <module>
Exception: Call to wake_up method failed: CUDA Error: out of memory at /workspace/csrc/cumem_allocator.cpp:163
CUDA Error: invalid argument at /workspace/csrc/cumem_allocator.cpp:249
  warnings.warn('resource_tracker: There appear to be %d '
LOG
printf '{"phase": "failed", "exit_code": 1}\n' > status.json
exit 1
"""


def test_a_failed_run_shows_the_error_of_its_traceback_without_server_paths(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAILING_WITH_NOISE)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == "Exception: Call to wake_up method failed: CUDA Error: out of memory at cumem_allocator.cpp:163"


class MismatchPod(FlakyPod):
    def get_dir(self, remote_dir, local):
        from abiss_gateway.pod import DownloadMismatch
        raise DownloadMismatch("The run folder downloaded from the pod differs from the pod's copy twice: usage.jsonl")


def test_a_download_that_stays_different_fails_the_import(tmp_path, sqlite_dir):
    rec = Recorder()
    mgr = make(tmp_path, pod=MismatchPod(LocalPod(tmp_path / "home")), on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text("")
    (d / "go2").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.FAILED
    assert job.message == "Import failed: The run folder downloaded from the pod differs from the pod's copy twice: usage.jsonl"
    assert rec.calls == []


# --- Task 10b fix round 1: wait for the group, caps, end event on the fixture ---------------------

LATE_WRITER_RUN = """#!/bin/bash
mkdir -p run/logs run/questions
echo '[]' > run/questions/questions.json
echo 'done' > run/logs/generation.log
( sleep 1.5; echo '[shutdown] force killing remaining processes' >> run/logs/generation.log ) &
echo '{"event": "end", "outcome": "finished"}' >> run/usage.jsonl
printf '{"phase": "finished", "exit_code": 0}\\n' > status.json
"""


def test_a_finished_run_whose_group_is_still_alive_is_not_imported_yet(tmp_path, sqlite_dir):
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), LATE_WRITER_RUN)
    d = tmp_path / "home" / job_dir(job)
    tick_until(mgr, job.id, lambda j: j.started is not None)
    end = time.time() + 10
    while not (d / "status.json").is_file() or "finished" not in (d / "status.json").read_text():
        assert time.time() < end
        time.sleep(0.02)
    mgr.tick()
    assert mgr.pod.running(job_dir(job))  # the late writer is still in the group
    assert mgr.get(job.id).phase not in (Phase.IMPORTING, Phase.READY, Phase.FAILED)
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    assert "[shutdown]" in (rec.calls[0][1] / "logs/generation.log").read_text()


class AlwaysRunningPod(FlakyPod):
    def running(self, cwd):
        return True


def test_the_wait_for_the_group_is_bounded(tmp_path, sqlite_dir):
    now = [1_000_000.0]
    pod = AlwaysRunningPod(LocalPod(tmp_path / "home"))
    rec = Recorder()
    mgr = JobManager(pod, tmp_path / "state", rec, pod_home=str(tmp_path / "home"), clock=lambda: now[0])
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), QUICK_RUN)
    d = tmp_path / "home" / job_dir(job)
    tick_until(mgr, job.id, lambda j: j.started is not None)
    end = time.time() + 10
    while not (d / "status.json").is_file():
        assert time.time() < end
        time.sleep(0.02)
    time.sleep(0.2)
    for _ in range(3):
        mgr.tick()
        now[0] += 30
    assert mgr.get(job.id).phase not in (Phase.IMPORTING, Phase.READY)
    now[0] += 60  # past 2 minutes since finished/0 was first seen
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY


LONG_ERROR_RUN = """#!/bin/bash
mkdir -p run/logs
printf '{"phase": "started", "exit_code": null}\\n' > status.json
printf 'Traceback (most recent call last):\\n  File "x.py"\\nValueError: %s\\n' "$(printf 'e%.0s' $(seq 1 1000))" >> run/logs/generation.log
printf '{"phase": "failed", "exit_code": 1}\\n' > status.json
exit 1
"""


def test_the_message_of_a_failed_run_is_capped(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), LONG_ERROR_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message.startswith("ValueError: eee") and len(job.message) <= 300


NO_STATUS_WITH_PATH = """#!/bin/bash
echo "boom in /home/someone/abiss-live/ABISS-dev/secret_module.py"
"""


def test_run_sh_without_status_shows_its_last_line_without_server_paths(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), NO_STATUS_WITH_PATH)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == "run.sh stopped without a final status: boom in secret_module.py"


FIXTURE_USAGE = (Path(__file__).parent / "fixtures/run_bikeshare/usage.jsonl").read_text(encoding="utf-8")


def test_generation_finished_on_the_fixture_usage_log():
    from abiss_gateway.manager import _generation_finished
    assert _generation_finished(FIXTURE_USAGE)
    tail = FIXTURE_USAGE[len(FIXTURE_USAGE) // 2:]
    assert not tail.startswith("{")  # a tail that starts inside a line
    assert _generation_finished(tail)
    assert not _generation_finished(None) and not _generation_finished("")
    before_end = FIXTURE_USAGE[:FIXTURE_USAGE.rindex('{"time"')]
    assert not _generation_finished(before_end)
    stopped = FIXTURE_USAGE.replace('"outcome": "finished"', '"outcome": "stopped"')
    assert not _generation_finished(stopped)


# --- I1: a launched job is never failed while its run may live; I2: a job that ends stops its group ----------

class PollErrorPod(FlakyPod):
    """read_text raises an error that is not a BridgeError while `broken` is set."""

    def __init__(self, inner):
        super().__init__(inner)
        self.broken = False

    def __getattr__(self, name):
        if name == "read_text" and self.broken:
            def read_text(remote):
                raise ValueError(f"{remote} is larger than 262144 bytes")
            return read_text
        return super().__getattr__(name)


def test_an_unknown_error_of_a_launched_job_keeps_its_phase_then_stops_the_run_before_failing(tmp_path, sqlite_dir):
    from abiss_gateway import manager as manager_module
    pod = PollErrorPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    first = tick_until(mgr, first.id, lambda j: j.phase is Phase.GENERATING)
    pod.broken = True
    for _ in range(manager_module.MAX_POLL_ERRORS - 1):
        mgr.tick()
        job = mgr.get(first.id)
        assert job.phase is Phase.GENERATING and job.connection_ok is False
        assert pod.running(job_dir(job))  # its run lives: the queue waits
        assert mgr.get(second.id).phase is Phase.QUEUED
    mgr.tick()
    job = mgr.get(first.id)
    assert job.phase is Phase.FAILED and "larger than" in job.message
    assert not pod.running(job_dir(job))  # stopped before it was failed
    pod.broken = False
    tick_until(mgr, second.id, lambda j: j.phase is not Phase.QUEUED)


def test_a_good_poll_resets_the_count_of_unknown_errors(tmp_path, sqlite_dir):
    from abiss_gateway import manager as manager_module
    pod = PollErrorPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    for _ in range(3):
        pod.broken = True
        for _ in range(manager_module.MAX_POLL_ERRORS - 1):
            mgr.tick()
        pod.broken = False
        mgr.tick()
        assert mgr.get(job.id).phase is Phase.GENERATING


def test_a_failed_run_whose_group_lives_on_is_stopped(tmp_path, sqlite_dir):
    # run.sh writes "failed" and exits, but a child (a vLLM worker) stays in its group
    script = """#!/bin/bash
mkdir -p run/logs
( sleep 30 ) &
printf '{"phase": "failed", "exit_code": 1}\\n' > status.json
echo "RuntimeError: boom" >> run/logs/generation.log
exit 1
"""
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert not mgr.pod.running(job_dir(job))


def test_a_finished_run_whose_group_outlives_the_wait_is_stopped_before_the_download(tmp_path, sqlite_dir):
    now = [1_000_000.0]
    rec = Recorder()
    mgr = JobManager(LocalPod(tmp_path / "home"), tmp_path / "state", rec, pod_home=str(tmp_path / "home"),
                     clock=lambda: now[0])
    script = """#!/bin/bash
mkdir -p run/logs run/questions run/intermediate/toy
( sleep 60 ) &
echo '[]' > run/questions/questions.json
echo '{"event": "end", "outcome": "finished", "error_type": null}' >> run/usage.jsonl
printf '{"phase": "finished", "exit_code": 0}\\n' > status.json
"""
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script)
    tick_until(mgr, job.id, lambda j: j.started is not None)
    d = tmp_path / "home" / job_dir(job)
    end = time.time() + 10
    while not (d / "status.json").is_file():
        assert time.time() < end
        time.sleep(0.02)
    mgr.tick()
    assert mgr.pod.running(job_dir(job))
    now[0] += 200  # past the wait for the group
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    assert not mgr.pod.running(job_dir(job))


class StopFailsPod(FlakyPod):
    """stop raises BridgeError while `stop_fails` is set (the group lives on)."""

    def __init__(self, inner):
        super().__init__(inner)
        self.stop_fails = False

    def __getattr__(self, name):
        if name == "stop" and self.stop_fails:
            def stop(cwd):
                raise BridgeError("stop: tab closed")
            return stop
        return super().__getattr__(name)


def test_the_next_job_waits_while_the_group_of_the_previous_one_is_alive(tmp_path, sqlite_dir):
    script = """#!/bin/bash
mkdir -p run/logs
( sleep 30 ) &
printf '{"phase": "failed", "exit_code": 1}\\n' > status.json
exit 1
"""
    pod = StopFailsPod(LocalPod(tmp_path / "home"))
    pod.stop_fails = True
    mgr = make(tmp_path, pod=pod)
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    first = tick_until(mgr, first.id, lambda j: j.phase is Phase.FAILED)
    assert pod.running(job_dir(first))
    for _ in range(3):
        mgr.tick()
        assert mgr.get(second.id).phase is Phase.QUEUED
    pod.stop_fails = False  # the pod answers again: the leftover group is stopped, then the queue moves on
    tick_until(mgr, second.id, lambda j: j.phase is not Phase.QUEUED)
    assert not pod.running(job_dir(first))


SLOW_PYTHON = """#!/bin/bash
# Plays an ABISS call that never ends
sleep 30
"""


def test_the_time_limit_stops_the_abiss_call_and_fails_the_job_with_one_line(tmp_path, sqlite_dir):
    install_pod_env(tmp_path / "home", "export STUB_ENV=loaded\nexport ABISS_JOB_TIMEOUT_S=1\n")
    py = tmp_path / "home" / "abiss-live/.venv/bin/python"
    py.write_text(SLOW_PYTHON)
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run())
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED), timeout=20)
    assert job.phase is Phase.FAILED and job.message == "The run took longer than its time limit and was stopped"
    assert not mgr.pod.running(job_dir(job))


def test_the_run_records_the_abiss_commit(tmp_path, sqlite_dir):
    import subprocess
    install_pod_env(tmp_path / "home", "export STUB_ENV=loaded\n")
    repo = tmp_path / "home" / "abiss-live/ABISS-dev"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run())
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    assert (rec.calls[0][1] / "abiss_commit.txt").read_text().strip() == head


# --- I3: a retry of a job that failed at the import imports again, on the same job -------------------------

def test_a_job_that_failed_at_the_import_is_imported_again_without_a_new_run(tmp_path, sqlite_dir):
    calls = []

    def flaky_import(job, run_dir):
        calls.append(job.id)
        if len(calls) == 1:
            raise RuntimeError("the importer refused the run")
    mgr = make(tmp_path, on_finished=flaky_import)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text(""), (d / "go2").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message.startswith("Import failed") and job.generation_done
    assert mgr.can_retry_import(job)
    again = mgr.retry_import(job.id)
    assert again.id == job.id and again.phase is Phase.IMPORTING and again.finished is None
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY and calls == [job.id, job.id]
    assert (d / "launches").read_text() == "x\n"  # run.sh ran once


def test_a_failed_generation_cannot_be_imported_again(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAILING_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert not job.generation_done and not mgr.can_retry_import(job)
    with pytest.raises(ValueError):
        mgr.retry_import(job.id)


def test_the_wait_for_a_leftover_group_does_not_block_the_job_list(tmp_path, sqlite_dir):
    """The queue's check of an ended job's group talks to the pod: never while holding the lock of the job list."""
    import threading

    class SlowStopPod(FlakyPod):
        def __getattr__(self, name):
            if name == "stop":
                def stop(cwd):
                    time.sleep(1.0)
                    raise BridgeError("stop: slow, then lost")
                return stop
            return super().__getattr__(name)
    mgr = make(tmp_path, pod=SlowStopPod(LocalPod(tmp_path / "home")))
    mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    mgr._lingering["an-old-job"] = mgr.clock()
    t = threading.Thread(target=mgr.tick)
    t.start()
    time.sleep(0.2)
    t0 = time.time()
    assert len(mgr.jobs()) == 1
    assert time.time() - t0 < 0.5
    t.join()


def test_a_group_that_survives_its_stop_still_holds_the_queue(tmp_path, sqlite_dir):
    """_stop_group returns quietly when a group outlives SIGKILL (a process in D state): the sweep probes the group
    after the stop, and the queue waits for it."""
    class StopDoesNothingPod(FlakyPod):
        def __getattr__(self, name):
            if name == "stop":
                return lambda cwd: None
            return super().__getattr__(name)
    script = """#!/bin/bash
mkdir -p run/logs
( sleep 30 ) &
printf '{"phase": "failed", "exit_code": 1}\\n' > status.json
exit 1
"""
    pod = StopDoesNothingPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    first = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), script)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    first = tick_until(mgr, first.id, lambda j: j.phase is Phase.FAILED)
    assert pod.running(job_dir(first))
    mgr.tick()
    assert mgr.get(second.id).phase is Phase.QUEUED
    pod.inner.stop(job_dir(first))  # the group goes at last
    tick_until(mgr, second.id, lambda j: j.phase is not Phase.QUEUED)


def test_after_a_restart_only_a_recent_ended_job_is_checked(tmp_path, sqlite_dir):
    from abiss_gateway import manager as manager_module
    now = [1_000_000.0]
    mgr = JobManager(LocalPod(tmp_path / "home"), tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"),
                     clock=lambda: now[0])
    old = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    mgr._update(old.id, phase=Phase.FAILED, started=now[0] - 9000, finished=now[0] - 2 * manager_module.LINGER_MAX_S)
    again = JobManager(LocalPod(tmp_path / "home"), tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"),
                       clock=lambda: now[0])
    assert again._lingering == {}  # days-old pid files are never signalled (a reused pgid on the pod)
    mgr._update(old.id, finished=now[0] - 10)
    again = JobManager(LocalPod(tmp_path / "home"), tmp_path / "state", Recorder(), pod_home=str(tmp_path / "home"),
                       clock=lambda: now[0])
    assert list(again._lingering) == [old.id]


# --- fix wave 2, item 7: an import whose run folder is gone from the pod ends, and an import can be cancelled -------

def test_an_import_whose_run_folder_is_gone_from_the_pod_fails_and_a_retry_runs_again(tmp_path, sqlite_dir):
    import shutil
    calls = []

    def failing_import(job, run_dir):
        calls.append(job.id)
        raise RuntimeError("the importer refused the run")
    mgr = make(tmp_path, on_finished=failing_import)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    (d / "go").write_text(""), (d / "go2").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    shutil.rmtree(d / "run")  # the run's files left the pod (a cleanup, a pod reset)
    mgr.retry_import(job.id)
    job = tick_until(mgr, job.id, lambda j: j.phase is not Phase.IMPORTING)
    assert job.phase is Phase.FAILED and job.message == "The run's files are no longer on the pod"
    assert not job.generation_done and not mgr.can_retry_import(job)  # a retry is a new run, not the same import
    tick_until(mgr, second.id, lambda j: j.phase is not Phase.QUEUED)  # the queue goes on


def test_an_importing_job_can_be_cancelled(tmp_path, sqlite_dir):
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    mgr = make(tmp_path, pod=pod)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    second = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    pod.failing.add("get_dir")  # the download never gets through
    (d / "go").write_text(""), (d / "go2").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.IMPORTING)
    mgr.tick()
    assert mgr.get(job.id).phase is Phase.IMPORTING
    assert mgr.cancel(job.id).phase is Phase.CANCELLED
    pod.failing.discard("get_dir")
    tick_until(mgr, second.id, lambda j: j.phase is not Phase.QUEUED)


def test_an_import_cancelled_by_a_misclick_is_imported_again_without_a_new_run(tmp_path, sqlite_dir):
    """Fix wave 2 follow-up: a Cancel while IMPORTING keeps generation_done; a retry imports the same run again."""
    pod = FlakyPod(LocalPod(tmp_path / "home"))
    rec = Recorder()
    mgr = make(tmp_path, pod=pod, on_finished=rec)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    pod.failing.add("get_dir")
    (d / "go").write_text(""), (d / "go2").write_text("")
    tick_until(mgr, job.id, lambda j: j.phase is Phase.IMPORTING)
    job = mgr.cancel(job.id)
    assert job.phase is Phase.CANCELLED and job.generation_done and mgr.can_retry_import(job)
    pod.failing.discard("get_dir")
    again = mgr.retry_import(job.id)
    assert again.id == job.id and again.phase is Phase.IMPORTING
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    assert (d / "launches").read_text() == "x\n"  # run.sh ran once


def test_a_job_cancelled_before_its_generation_finished_is_not_imported_again(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    job = mgr.cancel(job.id)
    assert not job.generation_done and not mgr.can_retry_import(job)


# --- a collection: one job for every database of the upload, one ABISS call ------------------------------------------

FAKE_RUN_FLAT = FAKE_RUN.replace("run/intermediate/toy", "run/intermediate")


@pytest.fixture
def collection_dir(tmp_path):
    root = tmp_path / "upload" / "databases"
    for db in ("a1", "b2"):
        (root / db).mkdir(parents=True)
        con = sqlite3.connect(root / db / f"{db}.sqlite")
        con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        con.commit()
        con.close()
    (root / "b2" / "database_description").mkdir()
    (root / "b2" / "database_description" / "t.csv").write_text("original_column_name,column_description\nid,x\n")
    return root


def test_a_collection_is_one_job_with_every_database_staged_sent_and_named_in_the_protocol(tmp_path, collection_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toys", collection_dir, RunSettings.mini_run(), FAKE_RUN_FLAT, databases=["a1", "b2"])
    assert job.db_id == "toys" and job.databases == ["a1", "b2"] and job.id.endswith("-toys")
    staged = tmp_path / "state" / "jobs" / job.id / "db"
    assert sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()) == \
        ["a1/a1.sqlite", "b2/b2.sqlite", "b2/database_description/t.csv"]
    saved = json.loads((tmp_path / "state" / "jobs.json").read_text())["jobs"][0]
    assert saved["databases"] == ["a1", "b2"]
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.GENERATING)
    d = tmp_path / "home" / job_dir(job)
    assert (d / "db/a1/a1.sqlite").is_file() and (d / "db/b2/database_description/t.csv").is_file()
    assert 'db_ids = ["a1", "b2"]' in (d / "protocol.toml").read_text()
    # the checkpoints of the call are in run/intermediate/, both databases mixed: progress reads that folder
    (d / "go").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.VALIDATING)
    assert job.stage == 1
    (d / "go2").write_text("")
    assert tick_until(mgr, job.id, lambda j: j.phase is Phase.READY).databases == ["a1", "b2"]


def test_a_collection_job_without_a_script_runs_the_collection_run_sh(tmp_path, collection_dir):
    from abiss_gateway.jobs import run_script
    mgr = make(tmp_path)
    job = mgr.submit("toys", collection_dir, RunSettings.mini_run(), databases=["a1", "b2"])
    assert job.script == run_script(job.id, ["a1", "b2"]) and job.edited is False
    assert mgr.generated_script("job", "toys", RunSettings.mini_run(), ["a1", "b2"]) == run_script("job", ["a1", "b2"])
    assert mgr.is_edited(job) is False


def test_a_collection_job_refuses_a_missing_database_or_an_unsafe_name(tmp_path, collection_dir):
    mgr = make(tmp_path)
    with pytest.raises(ValueError, match="c3.sqlite"):
        mgr.submit("toys", collection_dir, RunSettings.mini_run(), databases=["a1", "c3"])
    with pytest.raises(SettingsError):
        mgr.submit("toys", collection_dir, RunSettings.mini_run(), databases=["a1", "x; rm -rf ~"])
    assert mgr.jobs() == []


def test_a_job_of_a_jobs_json_before_the_collections_has_no_databases(tmp_path, sqlite_dir):
    mgr = make(tmp_path)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), FAKE_RUN)
    data = json.loads((tmp_path / "state" / "jobs.json").read_text())
    del data["jobs"][0]["databases"]
    (tmp_path / "state" / "jobs.json").write_text(json.dumps(data))
    assert make(tmp_path).get(job.id).databases is None


MULTI_PYTHON = FAKE_PYTHON.replace('--db_ids) dbs="$2"; shift ;;', '--db_ids) shift; dbs="$1"; while [ "${2:-}" ] && [ "${2#--}" = "$2" ]; do shift; dbs="$dbs $1"; done ;;') \
    .replace('[ "$dbs" = toy ]', '[ "$dbs" = "a1 b2" ]')


def test_the_real_run_sh_of_a_collection_passes_every_database_to_one_abiss_call(tmp_path, collection_dir):
    install_pod_env(tmp_path / "home", "export STUB_ENV=loaded\n")
    (tmp_path / "home" / "abiss-live/.venv/bin/python").write_text(MULTI_PYTHON)
    rec = Recorder()
    mgr = make(tmp_path, on_finished=rec)
    job = mgr.submit("toys", collection_dir, RunSettings.mini_run(), databases=["a1", "b2"])
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    assert (rec.calls[0][1] / "intermediate").is_dir()
