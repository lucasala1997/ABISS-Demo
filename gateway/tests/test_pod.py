import tempfile
import time
from pathlib import Path

from abiss_gateway.pod import BridgeError, LocalPod


def test_put_text_and_read_text(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("abiss-live/jobs/j1/a.txt", "hello")
    assert pod.read_text("abiss-live/jobs/j1/a.txt") == "hello"


def test_read_text_missing_is_none(tmp_path):
    assert LocalPod(tmp_path / "home").read_text("nope/x.txt") is None


def test_put_file(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"\x00\x01abc")
    pod = LocalPod(tmp_path / "home")
    pod.put_file(src, "d/e/src.bin")
    assert (tmp_path / "home/d/e/src.bin").read_bytes() == b"\x00\x01abc"
    assert pod.alive()


def test_get_dir_round_trip(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("jobs/j1/out/r.json", "{}")
    pod.put_text("jobs/j1/out/sub/s.txt", "s")
    dest = tmp_path / "local"
    pod.get_dir("jobs/j1", dest)
    assert (dest / "out/r.json").read_text() == "{}"
    assert (dest / "out/sub/s.txt").read_text() == "s"


def test_start_detached_runs_script(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("jobs/j1/run.sh", "echo done > marker.txt\n")
    pod.start_detached("run.sh", "jobs/j1")
    for _ in range(100):
        if pod.read_text("jobs/j1/marker.txt") is not None:
            break
        time.sleep(0.05)
    assert pod.read_text("jobs/j1/marker.txt") == "done\n"


def test_bridge_error_is_runtime_error():
    assert issubclass(BridgeError, RuntimeError)


# --- LocalPod: HOME, pid file, stop, read_tail -------------------------------------------

import contextlib
import json
import io
import os
import signal

import pytest

from abiss_gateway import pod as pod_module
from abiss_gateway.pod import BridgePod


def _wait_for(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); ps tells it apart
    import subprocess
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return bool(state.strip()) and not state.strip().startswith("Z")


def test_local_start_detached_runs_with_pod_home_as_home(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("jobs/j1/run.sh", 'printf %s "$HOME" > home.txt\n')
    pod.start_detached("run.sh", "jobs/j1")
    assert _wait_for(lambda: pod.read_text("jobs/j1/home.txt") is not None)
    assert pod.read_text("jobs/j1/home.txt") == str(tmp_path / "home")


def test_local_start_detached_writes_pid_and_stop_kills_the_group(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("jobs/j1/run.sh", "sleep 30 &\necho $! > child.pid\nwait\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert _wait_for(lambda: pod.read_text("jobs/j1/child.pid") is not None)
    pid = int(pod.read_text("jobs/j1/run/pid"))
    child = int(pod.read_text("jobs/j1/child.pid"))
    assert _alive(pid) and _alive(child)
    pod.stop("jobs/j1")
    assert _wait_for(lambda: not _alive(pid) and not _alive(child))


def test_local_stop_without_pid_is_a_no_op(tmp_path):
    LocalPod(tmp_path / "home").stop("jobs/none")


def test_local_read_tail(tmp_path):
    pod = LocalPod(tmp_path / "home")
    assert pod.read_tail("jobs/j1/log.txt", 10) is None
    pod.put_text("jobs/j1/log.txt", "a" * 100 + "\nlast line\n")
    assert pod.read_tail("jobs/j1/log.txt", 10) == "last line\n"
    assert pod.read_tail("jobs/j1/log.txt", 10_000) == "a" * 100 + "\nlast line\n"


def test_local_list_dir(tmp_path):
    pod = LocalPod(tmp_path / "home")
    assert pod.list_dir("jobs/j1/run/intermediate/toy") is None
    pod.put_text("jobs/j1/run/intermediate/toy/intermediate_initial.json", "{}")
    pod.put_text("jobs/j1/run/intermediate/toy/b.json", "{}")
    assert pod.list_dir("jobs/j1/run/intermediate/toy") == ["b.json", "intermediate_initial.json"]
    assert pod.list_dir("jobs/j1/run/intermediate/toy/b.json") is None  # a file is not a folder


# --- BridgePod against a fake bridge module ----------------------------------------------

class FakeBridge:
    """Plays bridge.py: 'execute' runs the code here with HOME = the fake pod home."""

    DEFAULT_CONNECTION = "default"

    def __init__(self, home: Path, monkeypatch):
        self.home = home
        self.commands: list[dict] = []
        self.uploads: list[tuple[str, bytes, bool]] = []
        self.namespaces: list[dict] = []
        self.cached: dict[str, str] = {}
        self.downloads: list[str] = []
        self.corrupt_downloads = 0  # the next n downloads change one file of the archive
        self.before_execute: list = []  # callables run with the code of each execute, before it runs
        monkeypatch.setenv("HOME", str(home))

    def checked(self, command, timeout, connection):
        self.commands.append(command)
        action = command["action"]
        if action == "execute":
            for hook in list(self.before_execute):
                hook(command["code"])
            ns: dict = {}
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(command["code"], ns)
            self.namespaces.append(ns)
            return {"outputs": [{"type": "stream", "text": buf.getvalue()}]}
        if action == "write":
            p = self.home / command["path"]
            if not p.parent.is_dir():  # as JupyterLab's PUT /api/contents: the folder must exist
                raise RuntimeError(f"No such directory: {command['path']}")
            p.write_text(command["content"], encoding="utf-8")
            return {}
        if action == "read":
            # The extension's GET /api/contents can be answered from the browser's HTTP cache
            path = command["path"]
            if path in self.cached:
                return {"content": self.cached[path]}
            return {"content": (self.home / path).read_text(encoding="utf-8")}
        raise AssertionError(f"unexpected action {action}")

    def download_file(self, remote, local, chunk_mib, fresh, connection):
        self.downloads.append(remote)
        src = self.home / remote
        if self.corrupt_downloads:
            self.corrupt_downloads -= 1
            import tarfile
            with tempfile.TemporaryDirectory() as tmp:
                with tarfile.open(src) as t:
                    t.extractall(tmp, filter="data")
                first = sorted(p for p in Path(tmp).rglob("*") if p.is_file())[0]
                first.write_bytes(first.read_bytes() + b"stale")
                with tarfile.open(local, "w:gz") as t:
                    t.add(tmp, arcname=".")
            return {}
        Path(local).write_bytes(src.read_bytes())
        return {}

    def upload_file(self, local, remote, chunk_mib, fresh, connection):
        data = Path(local).read_bytes()  # the temp file must still exist during the call
        self.uploads.append((remote, data, fresh))
        p = self.home / remote
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return {}


@pytest.fixture
def bridge_pod(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    fake = FakeBridge(home, monkeypatch)
    pod = BridgePod(bridge_dir=str(tmp_path / "no-bridge"))
    pod._bridge = fake
    return pod, fake, home


def test_bridge_start_detached_closes_the_log_handle(bridge_pod):
    pod, fake, home = bridge_pod
    (home / "jobs/j1").mkdir(parents=True)
    (home / "jobs/j1/run.sh").write_text("echo hi\n")
    pod.start_detached("run.sh", "jobs/j1")
    ns = fake.namespaces[-1]
    handles = [v for v in ns.values() if isinstance(v, io.IOBase)]
    assert handles, "the remote code keeps no file object to check"
    assert all(h.closed for h in handles)
    assert _wait_for(lambda: (home / "jobs/j1/run/logs/runner.out").read_text() == "hi\n")
    assert (home / "jobs/j1/run/pid").read_text().strip().isdigit()


def test_bridge_put_text_small_uses_the_write_command(bridge_pod):
    pod, fake, home = bridge_pod
    pod.put_text("jobs/j1/run.sh", "echo small\n")
    # no folder yet: the write is refused, the kernel makes the folder, the write again (never an upload)
    assert [c["action"] for c in fake.commands if c["action"] != "execute"] == ["write", "write"]
    assert fake.uploads == []
    assert (home / "jobs/j1/run.sh").read_text() == "echo small\n"


def test_bridge_put_text_large_goes_through_upload_file(bridge_pod):
    pod, fake, home = bridge_pod
    text = "è" * (pod_module.PUT_TEXT_MAX_BYTES // 2 + 1)  # few characters, more bytes than the limit
    assert len(text) < pod_module.PUT_TEXT_MAX_BYTES < len(text.encode("utf-8"))
    pod.put_text("jobs/j1/big.txt", text)
    assert [c["action"] for c in fake.commands if c["action"] != "execute"] == []
    assert len(fake.uploads) == 1
    remote, data, fresh = fake.uploads[0]
    assert remote == "jobs/j1/big.txt" and data == text.encode("utf-8") and fresh is True
    assert (home / "jobs/j1/big.txt").read_text(encoding="utf-8") == text


def test_bridge_read_tail_and_stop(bridge_pod):
    pod, fake, home = bridge_pod
    assert pod.read_tail("jobs/j1/log.txt", 10) is None
    (home / "jobs/j1").mkdir(parents=True)
    (home / "jobs/j1/log.txt").write_text("x" * 50 + "\nlast è\n", encoding="utf-8")
    assert pod.read_tail("jobs/j1/log.txt", 9) == "\nlast è\n"
    (home / "jobs/j1/run.sh").write_text("sleep 30\n")
    pod.start_detached("run.sh", "jobs/j1")
    pid = int((home / "jobs/j1/run/pid").read_text())
    assert _alive(pid)
    pod.stop("jobs/j1")
    assert _wait_for(lambda: not _alive(pid))
    pod.stop("jobs/none")  # no pid file: no-op


def test_local_stop_after_the_script_ended_is_a_no_op(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("jobs/j1/run.sh", "echo done > marker.txt\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert _wait_for(lambda: pod.read_text("jobs/j1/marker.txt") is not None)
    time.sleep(0.1)
    pod.stop("jobs/j1")


# --- running(cwd) and permanent errors ----------------------------------------------------

def test_local_running_follows_the_process_group(tmp_path):
    pod = LocalPod(tmp_path / "home")
    assert pod.running("jobs/none") is False
    pod.put_text("jobs/j1/run.sh", "sleep 30 &\nwait\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert pod.running("jobs/j1") is True
    os.killpg(int(pod.read_text("jobs/j1/run/pid")), signal.SIGKILL)
    assert _wait_for(lambda: pod.running("jobs/j1") is False)


def test_local_running_is_false_after_the_script_ended(tmp_path):
    pod = LocalPod(tmp_path / "home")
    pod.put_text("jobs/j1/run.sh", "echo done > marker.txt\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert _wait_for(lambda: pod.read_text("jobs/j1/marker.txt") is not None)
    assert _wait_for(lambda: pod.running("jobs/j1") is False)  # a zombie counts as dead


def _stat(proc: Path, pid: int, name: str, state: str, pgrp: int) -> None:
    (proc / str(pid)).mkdir(parents=True)
    (proc / str(pid) / "stat").write_text(f"{pid} ({name}) {state} 1 {pgrp} {pgrp} 0 -1 4194560\n")


def test_group_alive_reads_proc_on_linux(tmp_path):
    proc = tmp_path / "proc"
    _stat(proc, 100, "bash", "Z", 100)
    _stat(proc, 101, "python (vllm) worker", "S", 100)
    _stat(proc, 200, "other", "R", 200)
    (proc / "self").mkdir()
    assert pod_module._group_alive(100, proc=str(proc)) is True
    assert pod_module._group_alive(300, proc=str(proc)) is False
    (proc / "101" / "stat").write_text("101 (python (vllm) worker) Z 100 100 100 0 -1 0\n")
    assert pod_module._group_alive(100, proc=str(proc)) is False


def test_bridge_running(bridge_pod):
    pod, fake, home = bridge_pod
    assert pod.running("jobs/j1") is False
    (home / "jobs/j1").mkdir(parents=True)
    (home / "jobs/j1/run.sh").write_text("sleep 30\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert pod.running("jobs/j1") is True
    pod.stop("jobs/j1")
    assert _wait_for(lambda: pod.running("jobs/j1") is False)


def test_bridge_local_file_errors_and_oversized_commands_are_not_bridge_errors(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    with pytest.raises(FileNotFoundError):
        pod.put_file(tmp_path / "missing.sqlite", "jobs/j1/db.sqlite")

    def too_big(command, timeout, connection):
        raise ValueError("command exceeds the native-message limit; use upload for large files")
    fake.checked = too_big
    with pytest.raises(ValueError) as info:
        pod.read_text("jobs/j1/x")
    assert not isinstance(info.value, BridgeError)


def test_bridge_transport_failures_stay_bridge_errors(bridge_pod):
    pod, fake, home = bridge_pod
    for exc in (RuntimeError("Remote bridge operation failed"), SystemExit("host unavailable"),
                TimeoutError("timed out"), json.JSONDecodeError("bad", "x", 0)):
        def fail(command, timeout, connection, exc=exc):
            raise exc
        fake.checked = fail
        with pytest.raises(BridgeError):
            pod.read_text("jobs/j1/x")


def test_bridge_list_dir(bridge_pod):
    pod, fake, home = bridge_pod
    assert pod.list_dir("jobs/j1/run/intermediate/toy") is None
    d = home / "jobs/j1/run/intermediate/toy"
    d.mkdir(parents=True)
    (d / "intermediate_after_placeholder_check.json").write_text("{}")
    (d / "intermediate_initial.json").write_text("{}")
    assert pod.list_dir("jobs/j1/run/intermediate/toy") == [
        "intermediate_after_placeholder_check.json", "intermediate_initial.json"]
    assert [c["action"] for c in fake.commands] == ["execute", "execute"]  # one call per listing


# --- Task 10b: fresh reads, verified downloads, stop escalation ------------------------------

def test_bridge_read_text_is_never_served_from_the_browser_cache(bridge_pod):
    """On the pod, GET /api/contents kept answering 'started' for minutes after run.sh had
    written 'failed' (heuristic HTTP caching of an old file): reads go through the kernel."""
    pod, fake, home = bridge_pod
    assert pod.read_text("jobs/j1/status.json") is None
    (home / "jobs/j1").mkdir(parents=True)
    (home / "jobs/j1/status.json").write_text('{"phase": "failed"}\n')
    fake.cached["jobs/j1/status.json"] = '{"phase": "started"}\n'
    assert pod.read_text("jobs/j1/status.json") == '{"phase": "failed"}\n'
    (home / "jobs/j1/u.txt").write_bytes("è ok".encode("utf-8"))
    assert pod.read_text("jobs/j1/u.txt") == "è ok"
    assert all(c["action"] == "execute" for c in fake.commands)


def test_bridge_read_text_refuses_a_big_file(bridge_pod):
    pod, fake, home = bridge_pod
    (home / "jobs/j1").mkdir(parents=True)
    (home / "jobs/j1/big.txt").write_bytes(b"x" * (pod_module.READ_TEXT_MAX_BYTES + 1))
    with pytest.raises(ValueError):
        pod.read_text("jobs/j1/big.txt")


def _remote_run(home):
    run = home / "jobs/j1/run"
    (run / "questions").mkdir(parents=True)
    (run / "questions/questions.json").write_text("[1, 2]")
    (run / "usage.jsonl").write_text('{"event": "end", "outcome": "finished"}\n')
    (run / "empty.txt").write_text("")
    return run


def test_bridge_get_dir_checks_every_file_against_the_pod(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    _remote_run(home)
    pod.get_dir("jobs/j1/run", tmp_path / "local")
    assert (tmp_path / "local/questions/questions.json").read_text() == "[1, 2]"
    assert (tmp_path / "local/empty.txt").read_text() == ""
    assert len(fake.downloads) == 1


def test_bridge_get_dir_downloads_again_once_when_a_file_differs(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    _remote_run(home)
    fake.corrupt_downloads = 1
    pod.get_dir("jobs/j1/run", tmp_path / "local")
    assert len(fake.downloads) == 2
    assert (tmp_path / "local/questions/questions.json").read_text() == "[1, 2]"
    assert (tmp_path / "local/usage.jsonl").read_text() == '{"event": "end", "outcome": "finished"}\n'


def test_bridge_get_dir_fails_when_the_second_download_differs_too(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    _remote_run(home)
    fake.corrupt_downloads = 2
    with pytest.raises(pod_module.DownloadMismatch) as info:
        pod.get_dir("jobs/j1/run", tmp_path / "local")
    assert not isinstance(info.value, BridgeError)  # a retry of the tick would not help
    assert "empty.txt" in str(info.value)


def test_local_stop_kills_a_group_that_ignores_sigterm(tmp_path):
    pod = LocalPod(tmp_path / "home", stop_grace=1.0)
    pod.put_text("jobs/j1/run.sh", "trap '' TERM\necho up > up.txt\nwhile true; do sleep 0.1; done\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert _wait_for(lambda: pod.read_text("jobs/j1/up.txt") is not None)
    t = time.time()
    pod.stop("jobs/j1")
    assert not pod.running("jobs/j1")
    assert 0.9 <= time.time() - t < 10


def test_bridge_stop_escalates_to_sigkill(bridge_pod, monkeypatch):
    pod, fake, home = bridge_pod
    monkeypatch.setattr(pod_module, "STOP_GRACE_S", 1.0)
    (home / "jobs/j1").mkdir(parents=True)
    (home / "jobs/j1/run.sh").write_text("trap '' TERM\necho up > up.txt\nwhile true; do sleep 0.1; done\n")
    pod.start_detached("run.sh", "jobs/j1")
    assert _wait_for(lambda: (home / "jobs/j1/up.txt").is_file())
    pod.stop("jobs/j1")
    assert pod.running("jobs/j1") is False


# --- Task 10b fix round 1: the listing is that of the archive -------------------------------

def _late_writer(fake, home, path="jobs/j1/run/logs/generation.log"):
    """Appends one shutdown line to a file of the run just before the first archive is built: what
    vLLM's workers do while run.sh exits (the line lands between any earlier listing and the tar)."""
    done = []

    def hook(code):
        if "tarfile" in code and not done:
            done.append(True)
            f = home / path
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a") as out:
                out.write("[shutdown] force killing remaining processes\n")
    fake.before_execute.append(hook)


def test_bridge_get_dir_a_file_written_while_the_run_exits_is_not_a_mismatch(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    _remote_run(home)
    (home / "jobs/j1/run/logs").mkdir(parents=True)
    (home / "jobs/j1/run/logs/generation.log").write_text("done\n")
    _late_writer(fake, home)
    pod.get_dir("jobs/j1/run", tmp_path / "local")
    assert len(fake.downloads) == 1
    assert (tmp_path / "local/logs/generation.log").read_text() == "done\n[shutdown] force killing remaining processes\n"


def test_bridge_get_dir_checks_a_fresh_listing_on_the_second_attempt(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    _remote_run(home)
    fake.corrupt_downloads = 1
    calls = []
    fake.before_execute.append(lambda code: calls.append(code) if "tarfile" in code else None)
    pod.get_dir("jobs/j1/run", tmp_path / "local")
    assert len(calls) == 2 and len(fake.downloads) == 2


def test_a_job_over_the_bridge_ends_ready_although_its_log_grows_while_it_exits(bridge_pod, tmp_path):
    from abiss_gateway.jobs import RunSettings
    from abiss_gateway.manager import JobManager, Phase
    pod, fake, home = bridge_pod
    db = tmp_path / "upload" / "toy"
    db.mkdir(parents=True)
    (db / "toy.sqlite").write_bytes(b"SQLite format 3\x00")
    script = ("#!/bin/bash\nmkdir -p run/logs run/questions\necho '[]' > run/questions/questions.json\n"
              "echo 'done' > run/logs/generation.log\n"
              "echo '{\"event\": \"end\", \"outcome\": \"finished\"}' >> run/usage.jsonl\n"
              "printf '{\"phase\": \"finished\", \"exit_code\": 0}\\n' > status.json\n")
    seen = []
    mgr = JobManager(pod, tmp_path / "state", lambda job, run: seen.append((run / "logs/generation.log").read_text()),
                     pod_home=str(home))
    job = mgr.submit("toy", db, RunSettings.mini_run(), script)
    _late_writer(fake, home, f"abiss-live/jobs/{job.id}/run/logs/generation.log")
    end = time.time() + 20
    while mgr.get(job.id).phase not in (Phase.READY, Phase.FAILED) and time.time() < end:
        mgr.tick()
        time.sleep(0.05)
    assert mgr.get(job.id).phase is Phase.READY, mgr.get(job.id).message
    assert seen == ["done\n[shutdown] force killing remaining processes\n"]


# --- I1: an answer that is not the expected marker is a transport failure, never "dead" or "missing" ---------

@pytest.mark.parametrize("answer", ["", "garbage", "10", " 2"])
def test_bridge_running_raises_unless_the_answer_is_exactly_0_or_1(bridge_pod, answer):
    pod, fake, home = bridge_pod
    fake.checked = lambda command, timeout, connection: {"outputs": [{"type": "stream", "text": answer}]}
    with pytest.raises(BridgeError):
        pod.running("jobs/j1")


@pytest.mark.parametrize("answer", ["", "garbage", "2"])
def test_bridge_read_tail_raises_unless_the_answer_is_a_marker(bridge_pod, answer):
    pod, fake, home = bridge_pod
    fake.checked = lambda command, timeout, connection: {"outputs": [{"type": "stream", "text": answer}]}
    with pytest.raises(BridgeError):
        pod.read_tail("jobs/j1/x", 10)
    fake.checked = lambda command, timeout, connection: {"outputs": [{"type": "stream", "text": "0"}]}
    assert pod.read_tail("jobs/j1/x", 10) is None


# --- I8: the pod copy of a job goes with its database ------------------------------------------------------------

def test_local_remove_job_dir_removes_only_a_job_folder(tmp_path):
    pod = LocalPod(tmp_path)
    (tmp_path / "abiss-live/jobs/20261121-1-toy/run").mkdir(parents=True)
    (tmp_path / "abiss-live/jobs/20261121-1-toy/run/x").write_text("x")
    pod.remove_job_dir("20261121-1-toy")
    assert not (tmp_path / "abiss-live/jobs/20261121-1-toy").exists()
    pod.remove_job_dir("20261121-1-toy")  # gone already: fine
    for bad in ("..", "../..", "a/b", "", ".hidden", "x y"):
        with pytest.raises(ValueError):
            pod.remove_job_dir(bad)
    assert tmp_path.is_dir()


def test_bridge_remove_job_dir(bridge_pod):
    pod, fake, home = bridge_pod
    (home / "abiss-live/jobs/j1/run").mkdir(parents=True)
    (home / "abiss-live/jobs/j2").mkdir(parents=True)
    pod.remove_job_dir("j1")
    assert not (home / "abiss-live/jobs/j1").exists() and (home / "abiss-live/jobs/j2").is_dir()
    with pytest.raises(ValueError):
        pod.remove_job_dir("../j2")


# --- fix wave 2, item 7: a run folder that is gone from the pod is not a transport failure ----------------------

def test_local_get_dir_of_a_missing_folder_says_so_and_is_not_a_bridge_error(tmp_path):
    pod = LocalPod(tmp_path / "home")
    with pytest.raises(pod_module.RemoteMissing) as info:
        pod.get_dir("abiss-live/jobs/gone/run", tmp_path / "local")
    assert not isinstance(info.value, BridgeError)  # a retry of the tick would not help


def test_bridge_get_dir_of_a_missing_folder_says_so_and_is_not_a_bridge_error(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    with pytest.raises(pod_module.RemoteMissing) as info:
        pod.get_dir("abiss-live/jobs/gone/run", tmp_path / "local")
    assert not isinstance(info.value, BridgeError)
    assert fake.downloads == []



def test_put_text_writes_at_once_and_makes_the_folder_only_when_missing(bridge_pod):
    pod, fake, _home = bridge_pod
    pod.put_text("jobs/j1/a.txt", "one")  # no folder yet: the write fails, the kernel makes it, the write again
    assert (fake.home / "jobs/j1/a.txt").read_text() == "one"
    executes = sum(c["action"] == "execute" for c in fake.commands)
    pod.put_text("jobs/j1/b.txt", "two")  # the folder is there: one write, no kernel call
    assert (fake.home / "jobs/j1/b.txt").read_text() == "two"
    assert sum(c["action"] == "execute" for c in fake.commands) == executes


def test_snapshot_reads_a_poll_in_one_kernel_call(bridge_pod):
    pod, fake, _home = bridge_pod
    d = fake.home / "jobs/j1"
    (d / "run" / "intermediate").mkdir(parents=True)
    (d / "status.json").write_text('{"phase": "started"}')
    (d / "run" / "usage.jsonl").write_text("x" * 100 + "the end\n")
    (d / "run" / "intermediate" / "b.json").write_text("{}")
    (d / "run" / "intermediate" / "a.json").write_text("{}")
    before = len(fake.commands)
    snap = pod.snapshot("jobs/j1", "jobs/j1/status.json", "jobs/j1/run/usage.jsonl", 8, "jobs/j1/run/intermediate")
    assert len(fake.commands) == before + 1 and fake.commands[-1]["action"] == "execute"
    assert snap == {"status": '{"phase": "started"}', "usage": "the end\n", "listing": ["a.json", "b.json"], "alive": False}
    none = pod.snapshot("jobs/j2", "jobs/j2/status.json", "jobs/j2/usage.jsonl", 8, "jobs/j2/nothing")
    assert none == {"status": None, "usage": None, "listing": None, "alive": False}
    assert pod.snapshot("jobs/j1", "jobs/j1/status.json") == {"status": '{"phase": "started"}', "usage": None,
                                                               "listing": None, "alive": False}


def test_snapshot_sees_a_live_group(bridge_pod):
    import subprocess, time
    pod, fake, _home = bridge_pod
    d = fake.home / "jobs/j1"
    (d / "run").mkdir(parents=True)
    p = subprocess.Popen(["sleep", "5"], start_new_session=True)
    try:
        (d / "run" / "pid").write_text(f"{p.pid}\n")
        assert pod.snapshot("jobs/j1", "jobs/j1/status.json")["alive"] is True
    finally:
        p.kill(); p.wait()
    time.sleep(0.1)
    assert pod.snapshot("jobs/j1", "jobs/j1/status.json")["alive"] is False


# --- the code sent to the kernel never depends on pod.py as it is on disk now --------------------------------------

def test_the_group_functions_are_shipped_as_they_were_imported(bridge_pod, monkeypatch):
    """inspect.getsource reads the file on disk at the line numbers of the loaded code: an edit of pod.py under a running
    gateway once shipped other lines to the pod (NameError). The sources are read once, at import."""
    import inspect
    import subprocess
    pod, fake, home = bridge_pod

    def edited(obj):
        raise AssertionError("pod.py read again from disk")
    monkeypatch.setattr(inspect, "getsource", edited)
    (home / "jobs/j1/run").mkdir(parents=True)
    p = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (home / "jobs/j1/run/pid").write_text(f"{p.pid}\n")
        assert pod.running("jobs/j1") is True
        assert pod.snapshot("jobs/j1", "jobs/j1/status.json")["alive"] is True
        pod.stop("jobs/j1")
        p.wait(timeout=10)
        assert pod.running("jobs/j1") is False
    finally:
        p.kill()
        p.wait()
    # each call's code runs alone: a fresh namespace with no name of pod.py
    for c in fake.commands:
        if c["action"] == "execute":
            exec(compile(c["code"], "<remote>", "exec"), {})


# --- deliver: a job's files and the start of its script in one kernel call ----------------------------------------------

def test_deliver_sends_the_files_and_starts_the_script_in_one_kernel_call(bridge_pod, tmp_path):
    pod, fake, home = bridge_pod
    db = tmp_path / "toy.sqlite"
    db.write_bytes(b"SQLite\x00" * 100)
    (home / "abiss-live/worker").mkdir(parents=True)
    (home / "abiss-live/worker/worker.sh").write_text("same\n")
    same_inode = (home / "abiss-live/worker/worker.sh").stat().st_ino
    files = [("abiss-live/jobs/j1/db/toy/toy.sqlite", db),
             ("abiss-live/jobs/j1/run.sh", "echo started > \"$PWD/out.txt\"\n"),
             ("abiss-live/worker/worker.sh", "same\n"), ("abiss-live/worker/worker.py", "new\n")]
    guards = ["abiss-live/jobs/j1/status.json", "abiss-live/jobs/j1/run/logs/runner.out"]
    before = len(fake.commands)
    assert pod.deliver(files, "abiss-live/jobs/j1", "run.sh", guards) is True
    assert [c["action"] for c in fake.commands[before:]] == ["execute"] and not fake.uploads
    j = home / "abiss-live/jobs/j1"
    assert (j / "db/toy/toy.sqlite").read_bytes() == db.read_bytes()
    assert (home / "abiss-live/worker/worker.py").read_text() == "new\n"
    assert (home / "abiss-live/worker/worker.sh").stat().st_ino == same_inode  # the same text: never rewritten
    assert int((j / "run/pid").read_text()) > 0 and (j / "run/logs/runner.out").exists()
    end = time.time() + 10
    while not (j / "out.txt").exists() and time.time() < end:
        time.sleep(0.05)
    assert (j / "out.txt").read_text() == "started\n"
    # started before (runner.out is there): nothing written, nothing started
    (j / "run.sh").write_text("kept\n")
    assert pod.deliver(files, "abiss-live/jobs/j1", "run.sh", guards) is False
    assert (j / "run.sh").read_text() == "kept\n"


def test_deliver_uploads_a_big_archive_first(bridge_pod, tmp_path, monkeypatch):
    import abiss_gateway.pod as podmod
    pod, fake, home = bridge_pod
    monkeypatch.setattr(podmod, "DELIVER_INLINE_MAX", 10)
    (home / "abiss-live/jobs/j1").mkdir(parents=True)
    assert pod.deliver([("abiss-live/jobs/j1/run.sh", "true\n")], "abiss-live/jobs/j1", "run.sh", []) is True
    assert len(fake.uploads) == 1 and fake.uploads[0][0].startswith("abiss-live/.transfer/")
    assert (home / "abiss-live/jobs/j1/run.sh").read_text() == "true\n"
    assert not list((home / "abiss-live/.transfer").iterdir())  # the archive is removed on the pod


def test_deliver_writes_nothing_outside_abiss_live(bridge_pod):
    pod, fake, home = bridge_pod
    with pytest.raises(BridgeError):
        pod.deliver([("abiss-live/jobs/j1/run.sh", "true\n"), ("abiss-live/../evil.txt", "x")], "abiss-live/jobs/j1",
                    "run.sh", [])
    assert not (home / "evil.txt").exists() and not (home / "abiss-live/jobs/j1/run/pid").exists()


# --- snapshot(archive=...): the folder of a run that ended comes back with the poll ---------------------------------------

def test_snapshot_packs_the_folder_once_the_run_ended(bridge_pod, tmp_path, monkeypatch):
    import abiss_gateway.pod as podmod
    from abiss_gateway.pod import unpack_archive
    pod, fake, home = bridge_pod
    b = home / "jobs/j1/bench1"
    (b / "results").mkdir(parents=True)
    (b / "results/m.json").write_text('{"x": 1}')
    (b / "logs").mkdir()
    (b / "logs/benchmark.log").write_text("log\n")
    (b / "status.json").write_text('{"phase": "started", "exit_code": null}\n')
    args = ("jobs/j1", "jobs/j1/bench1/status.json", None, 0, "jobs/j1/bench1/results", "jobs/j1/bench1")
    assert pod.snapshot(*args)["archive"] is None  # still at work
    (b / "status.json").write_text('{"phase": "finished", "exit_code": 0}\n')
    snap = pod.snapshot(*args)
    assert snap["listing"] == ["m.json"] and snap["archive"] is not None
    local = tmp_path / "local"
    assert unpack_archive(snap["archive"], local)
    assert (local / "results/m.json").read_text() == '{"x": 1}' and (local / "logs/benchmark.log").read_text() == "log\n"
    (b / "status.json").write_text('{"phase": "failed", "exit_code": 1}\n')
    assert pod.snapshot(*args)["archive"] is None
    (b / "status.json").write_text('{"phase": "finished", "exit_code": 0}\n')
    monkeypatch.setattr(podmod, "ARCHIVE_INLINE_MAX", 10)  # too big for the call: get_dir downloads it
    assert pod.snapshot(*args)["archive"] is None
    assert "archive" not in pod.snapshot("jobs/j1", "jobs/j1/bench1/status.json")  # asked for no archive
