"""serve.sh, the resident council server of the live mode, on a LocalPod home with a fake `vllm` (a stdlib HTTP server
that answers /v1/models under its served names), and the jobs of both modes through the JobManager.

Every test uses its own free port and stops what it started (serve.sh stop, then the groups of its pid files)."""
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

from abiss_gateway.council_server import SERVER_DIR, serve_script
from abiss_gateway.jobs import BACKEND_IN_PROCESS, BACKEND_SERVER, RunSettings
from abiss_gateway.manager import JobManager, Phase
from abiss_gateway.pod import LocalPod

FAKE_VLLM = r'''#!/usr/bin/env python3
# Plays `vllm serve <model dir> --host H --port P --served-model-name A B ... `: answers GET /v1/models
import http.server, json, os, sys, time
args = sys.argv[1:]
assert args[0] == "serve", args
with open(os.path.join(os.environ["HOME"], "vllm_calls.jsonl"), "a") as f:
    f.write(json.dumps(args) + "\n")
if os.environ.get("FAKE_VLLM_FAIL"):
    print("RuntimeError: CUDA out of memory (fake)", file=sys.stderr)
    sys.exit(1)
host, port = args[args.index("--host") + 1], int(args[args.index("--port") + 1])
i = args.index("--served-model-name") + 1
names = []
while i < len(args) and not args[i].startswith("--"):
    names.append(args[i]); i += 1
time.sleep(float(os.environ.get("FAKE_VLLM_LOAD_S", "0")))
if os.environ.get("FAKE_VLLM_NEVER_READY"):
    time.sleep(3600)

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": n} for n in names]}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass

http.server.HTTPServer((host, port), H).serve_forever()
'''

# Plays the venv python running do_question_generation.py against the server: it asks /v1/models at --api_base_url
FAKE_PYTHON = r'''#!/bin/bash
[ "$1" = do_question_generation.py ] || { echo "unexpected script $1"; exit 9; }
out=""; backend="in_process"; base=""
while [ $# -gt 0 ]; do
    case "$1" in
        --output_path) out="$2"; shift ;;
        --council_backend) backend="$2"; shift ;;
        --api_base_url) base="$2"; shift ;;
    esac
    shift
done
echo "$backend $base" >> "$HOME/abiss_calls.txt"
sleep "${FAKE_ABISS_S:-0}"
if [ "$backend" = openai_compatible ]; then
    curl -sf "$base/models" > /dev/null || { echo "RuntimeError: no server at $base"; exit 7; }
    echo '{"event": "connect", "backend": "openai_compatible", "stage": "question_generation"}' >> "$ABISS_USAGE_LOG"
fi
echo '[]' > "$out"
echo '{"event": "end", "outcome": "finished", "error_type": null}' >> "$ABISS_USAGE_LOG"
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kill_pid_file(f: Path) -> None:
    try:
        os.killpg(int(f.read_text().strip()), signal.SIGKILL)
    except (OSError, ValueError):
        pass


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A pod home with serve.sh, a fake vllm on the PATH of env.sh and of the tests, and a fake ABISS python."""
    h = tmp_path / "home"
    root = h / "abiss-live"
    (root / "server").mkdir(parents=True)
    (root / "ABISS-dev").mkdir()
    (root / ".venv/bin").mkdir(parents=True)
    (h / "bin").mkdir()
    for path, text in ((h / "bin" / "vllm", FAKE_VLLM), (root / ".venv/bin/python", FAKE_PYTHON)):
        path.write_text(text)
        path.chmod(0o755)
    (root / "server" / "serve.sh").write_text(serve_script())
    (root / "env.sh").write_text('export PATH="$HOME/bin:$PATH"\n')
    monkeypatch.setenv("PATH", f"{h / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("ABISS_SERVER_PORT", str(free_port()))
    monkeypatch.setenv("ABISS_SERVER_POLL_S", "0.3")
    monkeypatch.setenv("ABISS_SERVER_STOP_GRACE_S", "3")
    for k in ("FAKE_VLLM_FAIL", "FAKE_VLLM_LOAD_S", "FAKE_VLLM_NEVER_READY", "ABISS_SERVER_IDLE_S", "ABISS_SERVER_MAX_S",
              "FAKE_ABISS_S", "ABISS_SERVER_HEARTBEAT_S", "ABISS_SERVER_WAIT_S"):
        monkeypatch.delenv(k, raising=False)
    yield h
    serve(h, "stop", check=False)
    for f in [root / "server" / "run" / "pid", root / "server" / "watchdog.pid", *h.glob("abiss-live/jobs/*/run/pid")]:
        _kill_pid_file(f)


def serve(home: Path, *args: str, check: bool = True, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(home / SERVER_DIR / "serve.sh"), *args], capture_output=True, text=True,
                          env={**os.environ, "HOME": str(home), **(env or {})}, check=check, timeout=60)


def server_file(home: Path, name: str) -> Path:
    return home / SERVER_DIR / name


def models_answer(port: int) -> list[str] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1) as r:
            return [m["id"] for m in json.loads(r.read())["data"]]
    except OSError:
        return None


def wait_for(pred, timeout: float = 15.0, step: float = 0.1):
    end = time.time() + timeout
    while time.time() < end:
        value = pred()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("timed out")


def group_alive(pid_file: Path) -> bool:
    try:
        os.killpg(int(pid_file.read_text().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


PORT = lambda: int(os.environ["ABISS_SERVER_PORT"])  # noqa: E731


# --- the script ------------------------------------------------------------------------------------------------


def test_serve_sh_is_valid_bash_and_shellcheck_clean():
    subprocess.run(["bash", "-n"], input=serve_script(), text=True, check=True)
    if shutil.which("shellcheck"):
        subprocess.run(["shellcheck", "-s", "bash", "-"], input=serve_script(), text=True, check=True)


def test_serve_sh_binds_to_loopback_only_with_the_measured_recipe(home):
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    args = json.loads((home / "vllm_calls.jsonl").read_text().splitlines()[-1])
    assert args[args.index("--host") + 1] == "127.0.0.1"
    model_dir = str(home / "abiss-live/models/gpt-oss-120b")
    assert args[1] == model_dir
    i = args.index("--served-model-name")
    assert args[i + 1:i + 3] == [model_dir, "gpt-oss-120b"]
    for flag in ("--tensor-parallel-size", "--gpu-memory-utilization", "--enable-expert-parallel", "--max-model-len",
                 "--max-num-batched-tokens", "--max-num-seqs", "--enable-prefix-caching"):
        assert flag in args
    assert sorted(models_answer(PORT())) == sorted([model_dir, "gpt-oss-120b"])
    assert server_file(home, "model").read_text().strip() == "gpt-oss-120b"
    assert server_file(home, "port").read_text().strip() == str(PORT())


def test_serve_sh_refuses_an_unknown_model(home):
    r = serve(home, "start", "nope", check=False)
    assert r.returncode == 2 and "unknown model" in r.stderr
    assert not (home / "vllm_calls.jsonl").exists()


def test_start_is_idempotent_for_the_same_model_and_restarts_for_another(home):
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    pid = server_file(home, "run/pid").read_text()
    serve(home, "start", "gpt-oss-120b")
    assert server_file(home, "run/pid").read_text() == pid
    assert len((home / "vllm_calls.jsonl").read_text().splitlines()) == 1
    assert serve(home, "running", "gpt-oss-120b", check=False).returncode == 0

    serve(home, "start", "Qwen3.5-122B-A10B-FP8")
    assert server_file(home, "run/pid").read_text() != pid
    with pytest.raises(OSError):
        os.killpg(int(pid), 0)  # the first server's group is gone
    wait_for(lambda: "Qwen3.5-122B-A10B-FP8" in (models_answer(PORT()) or []))
    assert serve(home, "running", "gpt-oss-120b", check=False).returncode == 1
    assert serve(home, "status").stdout.startswith("running Qwen3.5-122B-A10B-FP8")


def test_stop_ends_the_server_and_its_watchdog(home):
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    pid_file, watch_file = server_file(home, "run/pid"), server_file(home, "watchdog.pid")
    pids = (pid_file.read_text(), watch_file.read_text())
    assert group_alive(pid_file) and group_alive(watch_file)
    serve(home, "stop")
    for pid in pids:
        with pytest.raises(OSError):
            os.killpg(int(pid), 0)
    assert not pid_file.exists() and not watch_file.exists() and not server_file(home, "model").exists()
    assert models_answer(PORT()) is None
    assert serve(home, "status").stdout.strip() == "stopped"
    serve(home, "stop")  # stopping a stopped server is fine


# --- the watchdog ------------------------------------------------------------------------------------------------


def test_the_watchdog_stops_an_idle_server(home):
    serve(home, "start", "gpt-oss-120b", env={"ABISS_SERVER_IDLE_S": "2"})
    wait_for(lambda: models_answer(PORT()))
    pids = (server_file(home, "run/pid").read_text(), server_file(home, "watchdog.pid").read_text())
    wait_for(lambda: not server_file(home, "watchdog.pid").exists(), timeout=15)
    for pid in pids:
        wait_for(lambda: _gone(pid), timeout=5)
    assert models_answer(PORT()) is None
    assert not server_file(home, "run/pid").exists()
    assert "idle limit 2 s" in server_file(home, "logs/watchdog.log").read_text()


def test_the_watchdog_keeps_a_server_in_use_and_stops_it_at_its_maximum_age(home):
    # the hard cap (timeout around vllm, ABISS_SERVER_HARD_S, by default the maximum age) would race with the watchdog's
    # poll at 5 s (a flake of before the final fixes, 1 run in 6): this test is about the watchdog
    serve(home, "start", "gpt-oss-120b", env={"ABISS_SERVER_IDLE_S": "2", "ABISS_SERVER_MAX_S": "5",
                                              "ABISS_SERVER_HARD_S": "60"})
    wait_for(lambda: models_answer(PORT()))
    started = time.time()
    while server_file(home, "watchdog.pid").exists() and time.time() - started < 15:
        server_file(home, "last_used").write_text(f"{int(time.time())}\n")  # a job is running
        time.sleep(0.2)
    elapsed = time.time() - started
    assert 3 <= elapsed < 15, elapsed  # not the idle limit: the maximum age
    wait_for(lambda: models_answer(PORT()) is None, timeout=5)
    assert "maximum 5 s" in server_file(home, "logs/watchdog.log").read_text()


def test_the_watchdog_ends_when_the_server_is_gone(home):
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    watch = server_file(home, "watchdog.pid").read_text()
    LocalPod(home, stop_grace=3).stop(SERVER_DIR)  # the gateway's stop: the server's group only
    wait_for(lambda: _gone(watch), timeout=10)
    assert not server_file(home, "model").exists()


def _gone(pid: str) -> bool:
    try:
        os.killpg(int(pid), 0)
        return False
    except OSError:
        return True


# --- jobs of both modes on a LocalPod ------------------------------------------------------------------------------


@pytest.fixture
def sqlite_dir(tmp_path):
    import sqlite3
    d = tmp_path / "upload" / "toy"
    d.mkdir(parents=True)
    con = sqlite3.connect(d / "toy.sqlite")
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    con.commit()
    con.close()
    return d


def manager(tmp_path, home: Path, *, council_server: bool) -> JobManager:
    return JobManager(LocalPod(home, stop_grace=3), tmp_path / "state", lambda job, run: None, pod_home=str(home),
                      council_server=council_server)


def run_job(mgr: JobManager, sqlite_dir: Path, settings: RunSettings, timeout: float = 30):
    job = mgr.submit("toy", sqlite_dir, settings)
    end = time.time() + timeout
    seen = []
    while time.time() < end:
        mgr.tick()
        j = mgr.get(job.id)
        seen.append((j.phase, j.message))
        if j.phase in (Phase.READY, Phase.FAILED):
            return j, seen
        time.sleep(0.05)
    raise AssertionError(f"timed out: {mgr.get(job.id)}")


def test_a_live_mode_job_starts_the_server_and_runs_abiss_against_it(tmp_path, home, sqlite_dir, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_LOAD_S", "1.5")
    (home / SERVER_DIR / "serve.sh").unlink()  # the manager uploads it with the job
    mgr = manager(tmp_path, home, council_server=True)
    job, seen = run_job(mgr, sqlite_dir, RunSettings.mini_run(single_model=True))
    assert job.phase is Phase.READY, job.message
    assert job.backend == BACKEND_SERVER
    assert (Phase.STARTING, "Starting the council server") in [(p, m.split(" (")[0]) for p, m in seen]
    assert (home / SERVER_DIR / "serve.sh").read_text() == serve_script()
    assert (home / "abiss_calls.txt").read_text() == f"openai_compatible http://127.0.0.1:{PORT()}/v1\n"
    assert serve(home, "running", "gpt-oss-120b", check=False).returncode == 0  # it stays up for the next job
    assert int(server_file(home, "last_used").read_text()) >= int(job.started)

    pid = server_file(home, "run/pid").read_text()
    job2, _ = run_job(mgr, sqlite_dir, RunSettings.mini_run(single_model=True))
    assert job2.phase is Phase.READY, job2.message
    assert server_file(home, "run/pid").read_text() == pid  # reused, not loaded again
    assert len((home / "vllm_calls.jsonl").read_text().splitlines()) == 1


def test_a_job_longer_than_the_idle_limit_keeps_the_server(tmp_path, home, sqlite_dir, monkeypatch):
    """run.sh touches last_used every ABISS_SERVER_HEARTBEAT_S while it runs, not only at its start and end."""
    for k, v in (("ABISS_SERVER_IDLE_S", "2"), ("ABISS_SERVER_HEARTBEAT_S", "0.5"), ("FAKE_ABISS_S", "4")):
        monkeypatch.setenv(k, v)
    mgr = manager(tmp_path, home, council_server=True)
    job, _ = run_job(mgr, sqlite_dir, RunSettings.mini_run(single_model=True))
    assert job.phase is Phase.READY, job.message
    assert serve(home, "running", "gpt-oss-120b", check=False).returncode == 0
    assert "idle limit" not in (server_file(home, "logs/watchdog.log").read_text())
    # and once no job touches it, the watchdog stops it
    wait_for(lambda: serve(home, "running", check=False).returncode == 1, timeout=10)


def test_an_in_process_job_stops_the_server_first(tmp_path, home, sqlite_dir):
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    pid = server_file(home, "run/pid").read_text()
    mgr = manager(tmp_path, home, council_server=False)
    job, _ = run_job(mgr, sqlite_dir, RunSettings.mini_run())
    assert job.phase is Phase.READY, job.message
    assert job.backend == BACKEND_IN_PROCESS
    assert _gone(pid) and models_answer(PORT()) is None
    out = (home / "abiss-live/jobs" / job.id / "run/logs/runner.out").read_text()
    assert "Stopping the resident council server" in out
    assert (home / "abiss_calls.txt").read_text() == "in_process \n"


def test_a_server_that_dies_while_loading_fails_the_job_cleanly(tmp_path, home, sqlite_dir, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_FAIL", "1")
    mgr = manager(tmp_path, home, council_server=True)
    job, _ = run_job(mgr, sqlite_dir, RunSettings.mini_run(single_model=True))
    assert job.phase is Phase.FAILED
    assert job.message.startswith("The council server stopped while it loaded gpt-oss-120b"), job.message
    assert not (home / "abiss_calls.txt").exists()


def test_a_server_that_never_answers_is_stopped_and_fails_the_job(tmp_path, home, sqlite_dir, monkeypatch):
    monkeypatch.setenv("FAKE_VLLM_NEVER_READY", "1")
    monkeypatch.setenv("ABISS_SERVER_WAIT_S", "3")
    mgr = manager(tmp_path, home, council_server=True)
    job, _ = run_job(mgr, sqlite_dir, RunSettings.mini_run(single_model=True))
    assert job.phase is Phase.FAILED
    assert job.message.startswith("The council server did not answer within 3 s"), job.message
    assert serve(home, "running", check=False).returncode == 1
    assert not server_file(home, "run/pid").exists()


def test_the_live_mode_manager_refuses_three_models(tmp_path, home, sqlite_dir):
    from abiss_gateway.jobs import SettingsError
    mgr = manager(tmp_path, home, council_server=True)
    with pytest.raises(SettingsError, match="exactly one model"):
        mgr.submit("toy", sqlite_dir, RunSettings.mini_run())


def test_stop_council_server_of_the_manager(tmp_path, home, sqlite_dir):
    mgr = manager(tmp_path, home, council_server=True)
    assert mgr.stop_council_server() is False  # nothing to stop
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    assert mgr.stop_council_server() is True
    assert models_answer(PORT()) is None


def test_server_ctl_status_and_stop_through_a_local_pod(home, capsys):
    from abiss_gateway import server_ctl
    server_ctl.main(["status", "--pod", f"local:{home}"])
    assert capsys.readouterr().out.strip() == "stopped"
    serve(home, "start", "gpt-oss-120b")
    wait_for(lambda: models_answer(PORT()))
    server_ctl.main(["status", "--pod", f"local:{home}"])
    out = capsys.readouterr().out
    assert out.startswith(f"running gpt-oss-120b on 127.0.0.1:{PORT()}, last used ") and out.rstrip().endswith("s ago")
    server_ctl.main(["stop", "--pod", f"local:{home}"])
    assert capsys.readouterr().out.strip() == "council server stopped"
    assert models_answer(PORT()) is None


def test_the_gateway_has_the_council_server_option(monkeypatch, tmp_path):
    from abiss_gateway import __main__ as gw
    seen = {}
    monkeypatch.setattr(gw, "create_app", lambda **kw: seen.update(kw) or object())
    monkeypatch.setattr(gw.uvicorn, "run", lambda *a, **kw: None)
    gw.main(["--pod", f"local:{tmp_path}", "--state-dir", str(tmp_path / "s"), "--council-server"])
    assert seen["council_server"] is True
    gw.main(["--pod", f"local:{tmp_path}", "--state-dir", str(tmp_path / "s")])
    assert seen["council_server"] is False


@pytest.mark.parametrize("state,pgrp_matches,alive", [("S", True, True), ("R", True, True), ("Z", True, False),
                                                      ("S", False, False)])
def test_the_proc_scan_of_the_pod_skips_zombies_and_other_groups(home, tmp_path, state, pgrp_matches, alive):
    """The pod's branch of group_alive (Linux /proc), on a fake /proc: a real group (kill -0 answers), and stat lines
    whose comm holds spaces and parentheses, as the kernel writes them."""
    leader = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        proc = tmp_path / "proc"
        (proc / "self").mkdir(parents=True)
        (proc / "4242").mkdir()
        pgrp = leader.pid if pgrp_matches else leader.pid + 100000
        (proc / "4242" / "stat").write_text(f"4242 (vllm (serve) x) {state} 1 {pgrp} {pgrp} 0 -1 4194560 0 0\n")
        (home / SERVER_DIR / "run").mkdir(parents=True, exist_ok=True)
        server_file(home, "run/pid").write_text(f"{leader.pid}\n")
        r = serve(home, "running", check=False, env={"ABISS_SERVER_PROC": str(proc)})
        assert (r.returncode == 0) is alive
    finally:
        leader.kill()
        leader.wait()
        server_file(home, "run/pid").unlink(missing_ok=True)


# --- fix round 1: handles on the GPUs ----------------------------------------------------------------------------


def test_a_scan_that_finds_nothing_while_kill_0_answers_keeps_the_handles(home, tmp_path):
    """A /proc scan that is wrong on this kernel (here a fake /proc with no entry of the group) must not drop run/pid
    while kill -0 still reaches the group; the idle limit still stops the server."""
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    env = {"ABISS_SERVER_PROC": str(proc), "ABISS_SERVER_IDLE_S": "4"}
    serve(home, "start", "gpt-oss-120b", env=env)
    wait_for(lambda: models_answer(PORT()))
    pgid = server_file(home, "run/pid").read_text().strip()
    time.sleep(1.5)  # several polls of the watchdog
    assert server_file(home, "run/pid").read_text().strip() == pgid
    assert not _gone(server_file(home, "watchdog.pid").read_text())
    assert "run/pid is kept" in server_file(home, "logs/watchdog.log").read_text()
    log = server_file(home, "logs/pgids.log").read_text()
    assert f"server gpt-oss-120b pgid {pgid}" in log and "watchdog pgid" in log
    wait_for(lambda: models_answer(PORT()) is None, timeout=15)  # the idle stop still works
    wait_for(lambda: _gone(pgid), timeout=10)


def test_the_hard_cap_stops_the_server_without_the_watchdog(home):
    serve(home, "start", "gpt-oss-120b", env={"ABISS_SERVER_HARD_S": "3"})
    wait_for(lambda: models_answer(PORT()))
    pgid = server_file(home, "run/pid").read_text().strip()
    os.killpg(int(server_file(home, "watchdog.pid").read_text()), signal.SIGKILL)
    wait_for(lambda: _gone(pgid), timeout=15)
    assert models_answer(PORT()) is None


def test_an_empty_last_used_read_takes_the_last_good_value(home):
    """A reader that catches a writer halfway (an empty file) keeps the last value it read (M1): a job that writes
    last_used keeps the server, also through empty reads."""
    serve(home, "start", "gpt-oss-120b", env={"ABISS_SERVER_IDLE_S": "2"})
    wait_for(lambda: models_answer(PORT()))
    end = time.time() + 4
    while time.time() < end:
        server_file(home, "last_used").write_text(f"{int(time.time())}\n")
        time.sleep(0.25)  # about one poll of the watchdog
        server_file(home, "last_used").write_text("")
        time.sleep(0.1)
    assert serve(home, "running", check=False).returncode == 0
    assert "idle limit" not in server_file(home, "logs/watchdog.log").read_text()


def test_a_last_used_that_stays_missing_is_not_now_forever(home):
    """M1: a missing last_used falls back to the last good value, so an idle server is still stopped."""
    serve(home, "start", "gpt-oss-120b", env={"ABISS_SERVER_IDLE_S": "2"})
    wait_for(lambda: models_answer(PORT()))
    end = time.time() + 15
    while server_file(home, "watchdog.pid").exists() and time.time() < end:
        server_file(home, "last_used").unlink(missing_ok=True)
        time.sleep(0.1)
    assert not server_file(home, "watchdog.pid").exists()
    assert "idle limit 2 s" in server_file(home, "logs/watchdog.log").read_text()


@pytest.mark.parametrize("model", ["gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"])
def test_each_of_the_three_measured_models_starts_without_the_override(home, model):
    """I6: every model has a `vllm serve` recipe measured on the pod (notes/runs/exp-resident-0550, -qwen35,
    -nemotron), so serve.sh needs no ABISS_SERVER_UNMEASURED_MODELS for any of them."""
    r = serve(home, "start", model, check=False)
    assert r.returncode == 0 and "not measured" not in r.stderr, r.stderr
    wait_for(lambda: model in (models_answer(PORT()) or []))


def test_a_start_while_kill_0_still_reaches_the_old_group_stops_it_first(home, tmp_path):
    """M2: the else-branch of cmd_start (no live member by the scan) must not drop run/pid of a group that kill -0
    still reaches: it stops that group, then starts a new server with its own handles."""
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)  # a scan that finds nothing
    env = {"ABISS_SERVER_PROC": str(proc)}
    serve(home, "start", "gpt-oss-120b", env=env)
    wait_for(lambda: models_answer(PORT()))
    old = server_file(home, "run/pid").read_text().strip()
    r = serve(home, "start", "gpt-oss-120b", env=env, check=False)
    assert r.returncode == 0, r.stderr
    wait_for(lambda: _gone(old), timeout=10)
    new = server_file(home, "run/pid").read_text().strip()
    # macOS has no setsid(1): the new leader's group exists once its python helper ran os.setsid (a few ms)
    wait_for(lambda: models_answer(PORT()))
    assert new != old and not _gone(new)
