"""Transport to the GPU pod: the Jupyter bridge in production, a local folder in tests."""
from __future__ import annotations

import base64
import inspect
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path
from typing import Protocol

DEFAULT_BRIDGE_DIR = str(Path.home() / "jupyter-bridge")  # or ABISS_BRIDGE_DIR
TRANSFER_DIR = "abiss-live/.transfer"
# Text above this size goes through upload_file: a write command must fit the bridge's
# 1 MiB native-message limit (bridge.send_command), with room for JSON escaping
PUT_TEXT_MAX_BYTES = 256 * 1024
# start_detached records the started process (a session and process group leader) here,
# relative to cwd, so that stop can end the whole group
PID_FILE = "run/pid"
# read_text is for small files (status.json): its content comes back in one kernel message
READ_TEXT_MAX_BYTES = 256 * 1024
# stop: seconds between SIGTERM and SIGKILL of the job's process group
STOP_GRACE_S = 20.0
# BridgePod.deliver: an archive up to this size travels inside its kernel call (base64 in the code, under the bridge's
# 1 MiB message limit, as an upload_chunk of the bridge carries 512 KiB); a bigger one is uploaded first
DELIVER_INLINE_MAX = 512 * 1024
# BridgePod.snapshot(archive=...): a folder whose run ended comes back in the same call when its tar.gz is at most this
# size (as the bridge's download_chunk returns 1 MiB per kernel call) and its files at most ARCHIVE_RAW_MAX; else None
ARCHIVE_INLINE_MAX = 1024 * 1024
ARCHIVE_RAW_MAX = 64 * 1024 * 1024


class BridgeError(RuntimeError):
    """Transport failure (tab closed, VPN down, timeout): callers retry later."""


class DownloadMismatch(RuntimeError):
    """A downloaded folder still differs from the pod's copy after a second download: a retry of
    the poll would not help (not a BridgeError)."""


class RemoteMissing(RuntimeError):
    """The folder to download is not on the pod (removed, or a pod reset): a retry of the poll would not help (not a
    BridgeError)."""


JOBS_DIR = "abiss-live/jobs"


def _job_dir_of(job_id: str) -> str:
    """abiss-live/jobs/<job_id>, for a job id of the gateway only: a removal on the shared pod never leaves that folder."""
    from .jobs import _SAFE_ID
    if not isinstance(job_id, str) or not _SAFE_ID.fullmatch(job_id) or job_id in (".", "..") or job_id.startswith("."):
        raise ValueError(f"not a job id: {job_id!r}")
    return f"{JOBS_DIR}/{job_id}"


class Pod(Protocol):
    def remove_job_dir(self, job_id: str) -> None: ...
    def put_file(self, local: Path, remote: str) -> None: ...
    def put_text(self, remote: str, text: str) -> None: ...
    def read_text(self, remote: str) -> str | None: ...
    def read_tail(self, remote: str, max_bytes: int) -> str | None: ...
    def list_dir(self, remote: str) -> list[str] | None: ...
    def start_detached(self, remote_script: str, cwd: str) -> None: ...
    def stop(self, cwd: str) -> None: ...
    def running(self, cwd: str) -> bool: ...
    def get_dir(self, remote_dir: str, local: Path, only: list[str] | None = None) -> None: ...
    def alive(self) -> bool: ...
    def snapshot(self, cwd: str, status: str, usage: str | None = None, usage_bytes: int = 0,
                 listing: str | None = None) -> dict: ...


def _snapshot_of(pod, cwd: str, status: str, usage: str | None = None, usage_bytes: int = 0,
                 listing: str | None = None, archive: str | None = None) -> dict:
    """What a poll of a job reads, one call after the other: status (a file's text or None), usage (the tail of a file
    or None), listing (a folder's names or None) and alive (whether the group of <cwd>/run/pid lives). BridgePod.snapshot
    reads them in one call to the pod. archive: a folder that only BridgePod.snapshot packs (here always None: the
    caller downloads it with get_dir)."""
    snap = {"status": pod.read_text(status), "usage": pod.read_tail(usage, usage_bytes) if usage else None,
            "listing": pod.list_dir(listing) if listing else None, "alive": pod.running(cwd)}
    if archive:
        snap["archive"] = None
    return snap


def _deliver_of(pod, files: list[tuple[str, "Path | str"]], cwd: str, script: str, guards: list[str]) -> bool:
    """BridgePod.deliver one call after the other (the tests' pods inject their failures into the single calls): False
    when a guard file exists (started before: nothing is written), else the files are written and script started."""
    for g in guards:
        if pod.read_tail(g, 1) is not None:
            return False
    for remote, content in files:
        if isinstance(content, Path):
            pod.put_file(content, remote)
        else:
            pod.put_text(remote, content)
    pod.start_detached(script, cwd)
    return True


def unpack_archive(archive: dict, local: Path) -> bool:
    """Extract a folder packed by BridgePod.snapshot ({"data": tar.gz bytes, "listing": {path: [size, sha256]}}) into
    local; whether every file of its listing came out as listed (else the caller downloads it with get_dir)."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "dir.tgz"
        p.write_bytes(archive["data"])
        _extract(p, Path(local))
    return not _mismatches(archive["listing"], Path(local))


def _group_alive(pgid: int, proc: str = "/proc") -> bool:
    """Whether the process group pgid has a member that is not a zombie.

    Reads /proc where it exists (Linux, the pod), else asks ps (macOS, the tests). The pod
    sends this function's source to its kernel, so it imports what it uses."""
    import os
    import subprocess
    if os.path.isdir(proc):
        for entry in os.listdir(proc):
            if not entry.isdigit():
                continue
            try:
                with open(os.path.join(proc, entry, "stat")) as f:
                    stat = f.read()
            except OSError:
                continue
            # pid (comm) state ppid pgrp ...; comm may hold spaces and parentheses
            fields = stat[stat.rindex(")") + 2:].split()
            if len(fields) > 2 and fields[0] != "Z" and int(fields[2]) == pgid:
                return True
        return False
    out = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(pgid) and not parts[1].startswith("Z"):
            return True
    return False


def _stop_group(pid_file: str, grace: float) -> None:
    """SIGTERM the process group whose leader's pid is in pid_file, wait up to grace seconds for it
    to end, then SIGKILL it. The pod sends this function's source to its kernel, with
    _group_alive's, so it imports what it uses."""
    import os
    import signal
    import time
    try:
        with open(pid_file) as f:
            pgid = int(f.read().strip())
    except (OSError, ValueError):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    end = time.time() + grace
    while _group_alive(pgid):
        if time.time() >= end:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                return
            kill_end = time.time() + 5
            while _group_alive(pgid) and time.time() < kill_end:
                time.sleep(0.05)
            return
        time.sleep(0.1)



# The source of the two functions that BridgePod sends to the pod's kernel, read once at import: inspect.getsource reads
# the file on disk by the line numbers of the loaded code, so a gateway that read it at each call shipped whatever an
# edit of pod.py had put at those lines since it started (a NameError on the pod)
_GROUP_ALIVE_SRC = inspect.getsource(_group_alive)
_STOP_GROUP_SRC = inspect.getsource(_stop_group)


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _mismatches(listing: dict[str, list], local: Path) -> list[str]:
    """The files of the pod's listing ({path: [size, sha256]}) that the local folder lacks or holds otherwise."""
    bad = []
    for rel, (size, digest) in sorted(listing.items()):
        p = local / rel
        if not p.is_file() or p.stat().st_size != size or _sha256(p) != digest:
            bad.append(rel)
    return bad


# Errors that a retry cannot fix: a local file that is missing or unreadable, and the bridge's
# ValueError for a command above its message limit. They are raised as they are, not as BridgeError.
_PERMANENT_ERRORS = (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError, ValueError)


def _extract(archive: Path, local: Path) -> None:
    local.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(local, filter="data")
        except TypeError:  # Python without extraction filters
            tar.extractall(local)


class LocalPod:
    """A local folder plays the pod home."""

    def __init__(self, home: Path, stop_grace: float | None = None):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.stop_grace = stop_grace

    def _p(self, remote: str) -> Path:
        return self.home / remote

    def put_file(self, local: Path, remote: str) -> None:
        dst = self._p(remote)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dst)

    def put_text(self, remote: str, text: str) -> None:
        dst = self._p(remote)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")

    def read_text(self, remote: str) -> str | None:
        p = self._p(remote)
        return p.read_text(encoding="utf-8") if p.is_file() else None

    def read_tail(self, remote: str, max_bytes: int) -> str | None:
        p = self._p(remote)
        if not p.is_file():
            return None
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - max_bytes))
            return f.read().decode("utf-8", errors="replace")

    def list_dir(self, remote: str) -> list[str] | None:
        """The sorted names in a folder, None if there is no such folder."""
        p = self._p(remote)
        return sorted(e.name for e in p.iterdir()) if p.is_dir() else None

    def start_detached(self, remote_script: str, cwd: str) -> None:
        workdir = self._p(cwd)
        logs = workdir / "run" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        # The folder plays the pod home, so the script's $HOME is the folder too
        env = {**os.environ, "HOME": str(self.home)}
        with open(logs / "runner.out", "ab") as out:
            p = subprocess.Popen(["bash", remote_script], cwd=workdir, start_new_session=True, env=env,
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        (workdir / PID_FILE).write_text(f"{p.pid}\n")

    def stop(self, cwd: str) -> None:
        grace = STOP_GRACE_S if self.stop_grace is None else self.stop_grace
        _stop_group(str(self._p(cwd) / PID_FILE), grace)

    def running(self, cwd: str) -> bool:
        pid_file = self._p(cwd) / PID_FILE
        try:
            pgid = int(pid_file.read_text().strip())
        except (OSError, ValueError):
            return False
        return _group_alive(pgid)

    def get_dir(self, remote_dir: str, local: Path, only: list[str] | None = None) -> None:
        """only: the names of the folder's files to copy (those that exist), else the whole folder."""
        src = self._p(remote_dir)
        if not src.is_dir():
            raise RemoteMissing(f"remote directory missing: {remote_dir}")
        if only is None:
            shutil.copytree(src, local, dirs_exist_ok=True)
            return
        Path(local).mkdir(parents=True, exist_ok=True)
        for name in only:
            if (src / name).is_file():
                shutil.copyfile(src / name, Path(local) / name)

    def alive(self) -> bool:
        return self.home.is_dir()

    def snapshot(self, cwd: str, status: str, usage: str | None = None, usage_bytes: int = 0,
                 listing: str | None = None, archive: str | None = None) -> dict:
        return _snapshot_of(self, cwd, status, usage, usage_bytes, listing, archive)

    def remove_job_dir(self, job_id: str) -> None:
        """Remove abiss-live/jobs/<job_id> (ValueError for anything that is not a job id); gone already is fine."""
        shutil.rmtree(self._p(_job_dir_of(job_id)), ignore_errors=True)


class BridgePod:
    """Reaches the pod through bridge.py (Chrome extension + open JupyterLab tab).

    Remote paths are relative to the pod home."""

    def __init__(self, connection: str | None = None, bridge_dir: str | None = None,
                 timeout: float = 120):
        self._dir = bridge_dir or os.environ.get("ABISS_BRIDGE_DIR", DEFAULT_BRIDGE_DIR)
        self._connection = connection
        self._timeout = timeout
        self._bridge = None

    @property
    def bridge(self):
        if self._bridge is None:
            if self._dir not in sys.path:
                sys.path.insert(0, self._dir)
            try:
                import bridge  # type: ignore
            except Exception as exc:
                raise BridgeError(f"cannot import bridge.py from {self._dir}: {exc}") from exc
            self._bridge = bridge
        return self._bridge

    def _conn(self) -> str:
        return self._connection or self.bridge.DEFAULT_CONNECTION

    def _call(self, fn, what: str):
        try:
            return fn()
        except BridgeError:
            raise
        except json.JSONDecodeError as exc:  # a garbled message: the transport, retry
            raise BridgeError(f"bridge {what} failed: {exc}") from exc
        except _PERMANENT_ERRORS:
            raise
        except (Exception, SystemExit) as exc:
            raise BridgeError(f"bridge {what} failed: {exc}") from exc

    def _checked(self, command: dict, timeout: float, what: str) -> dict:
        return self._call(lambda: self.bridge.checked(command, timeout, self._conn()), what)

    def _execute(self, code: str, what: str, timeout: float | None = None) -> str:
        t = timeout or self._timeout
        res = self._checked({"action": "execute", "code": code, "kernel": "python3", "timeout": t},
                            t + 40, what)
        text = []
        for o in res.get("outputs", []):
            kind = o.get("type")
            if kind == "stream":
                text.append(o.get("text", ""))
            elif kind == "error":
                raise BridgeError(f"bridge {what}: remote {o.get('ename')}: {o.get('evalue')}")
        return "".join(text)

    def _mkparent(self, remote: str) -> None:
        code = ("import os\nos.makedirs(os.path.dirname(os.path.join(os.path.expanduser('~'), "
                f"{remote!r})), exist_ok=True)\n")
        self._execute(code, "mkdir", 60)

    def put_file(self, local: Path, remote: str) -> None:
        if not Path(local).is_file():
            raise FileNotFoundError(f"no local file {local}")
        self._mkparent(remote)
        self._call(lambda: self.bridge.upload_file(Path(local), remote, 1, False, self._conn()),
                   f"upload {remote}")

    def put_text(self, remote: str, text: str) -> None:
        data = text.encode("utf-8")
        if len(data) > PUT_TEXT_MAX_BYTES:
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / "text"
                local.write_bytes(data)
                self._mkparent(remote)
                # fresh: a whole new file, never the resume of an older partial upload
                self._call(lambda: self.bridge.upload_file(local, remote, 1, True, self._conn()),
                           f"upload {remote}")
            return
        # the extension's "write" (PUT /api/contents) takes about 0.1 s, a kernel call about 4 s: the parent folder is
        # made through the kernel only when the write finds it missing
        try:
            self._checked({"action": "write", "path": remote, "format": "text", "content": text},
                          300, f"write {remote}")
            return
        except BridgeError:
            pass
        self._mkparent(remote)
        self._checked({"action": "write", "path": remote, "format": "text", "content": text},
                      300, f"write {remote}")

    def read_text(self, remote: str) -> str | None:
        # Through the kernel, never the extension's "read" (GET /api/contents): the browser may answer
        # that from its HTTP cache, and on the pod it returned a status.json minutes out of date
        code = (
            "import base64, os\n"
            f"p = os.path.join(os.path.expanduser('~'), {remote!r})\n"
            "if not os.path.isfile(p):\n"
            "    print('0', end='')\n"
            f"elif os.path.getsize(p) > {READ_TEXT_MAX_BYTES}:\n"
            "    print('2', end='')\n"
            "else:\n"
            "    with open(p, 'rb') as f:\n"
            "        print('1' + base64.b64encode(f.read()).decode('ascii'), end='')\n"
        )
        out = self._execute(code, "read", 60).strip()
        if out == "0":
            return None
        if out == "2":
            raise ValueError(f"{remote} is larger than {READ_TEXT_MAX_BYTES} bytes: read_text is for small files")
        if not out.startswith("1"):
            raise BridgeError(f"bridge read {remote}: unexpected response")
        try:
            return base64.b64decode(out[1:], validate=True).decode("utf-8", errors="replace")
        except ValueError as exc:
            raise BridgeError(f"bridge read {remote}: unexpected response") from exc

    def read_tail(self, remote: str, max_bytes: int) -> str | None:
        code = (
            "import os, sys\n"
            f"p = os.path.join(os.path.expanduser('~'), {remote!r})\n"
            "if not os.path.isfile(p):\n"
            "    print('0', end='')\n"
            "else:\n"
            "    with open(p, 'rb') as f:\n"
            f"        f.seek(max(0, os.path.getsize(p) - {int(max_bytes)}))\n"
            "        print('1' + f.read().hex(), end='')\n"
        )
        out = self._execute(code, "tail", 60).strip()
        if out == "0":
            return None
        # anything but the two markers is a garbled answer, never "no such file"
        if not out.startswith("1"):
            raise BridgeError(f"bridge tail {remote}: unexpected response")
        try:
            return bytes.fromhex(out[1:]).decode("utf-8", errors="replace")
        except ValueError as exc:
            raise BridgeError(f"bridge tail {remote}: unexpected response") from exc

    def list_dir(self, remote: str) -> list[str] | None:
        code = (
            "import json, os\n"
            f"p = os.path.join(os.path.expanduser('~'), {remote!r})\n"
            "print(json.dumps(sorted(os.listdir(p)) if os.path.isdir(p) else None), end='')\n"
        )
        out = self._execute(code, "list_dir", 60).strip()
        try:
            names = json.loads(out)
        except ValueError as exc:
            raise BridgeError(f"bridge list_dir {remote}: unexpected response") from exc
        if names is not None and not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
            raise BridgeError(f"bridge list_dir {remote}: unexpected response")
        return names

    def start_detached(self, remote_script: str, cwd: str) -> None:
        code = (
            "import os, subprocess\n"
            f"cwd = os.path.join(os.path.expanduser('~'), {cwd!r})\n"
            "logs = os.path.join(cwd, 'run', 'logs')\n"
            "os.makedirs(logs, exist_ok=True)\n"
            "with open(os.path.join(logs, 'runner.out'), 'ab') as out:\n"
            f"    p = subprocess.Popen(['bash', {remote_script!r}], cwd=cwd, start_new_session=True,\n"
            "        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)\n"
            f"with open(os.path.join(cwd, {PID_FILE!r}), 'w') as f:\n"
            "    f.write(f'{p.pid}\\n')\n"
            "print(p.pid)\n"
        )
        self._execute(code, "start_detached", 60)

    def stop(self, cwd: str) -> None:
        grace = STOP_GRACE_S
        code = (
            _GROUP_ALIVE_SRC + "\n" + _STOP_GROUP_SRC + "\n"
            "import os\n"
            f"_stop_group(os.path.join(os.path.expanduser('~'), {cwd!r}, {PID_FILE!r}), {float(grace)!r})\n"
        )
        self._execute(code, "stop", grace + 30)

    def running(self, cwd: str) -> bool:
        code = (
            _GROUP_ALIVE_SRC + "\n"
            "import os\n"
            f"pid_file = os.path.join(os.path.expanduser('~'), {cwd!r}, {PID_FILE!r})\n"
            "try:\n"
            "    with open(pid_file) as f:\n"
            "        alive = _group_alive(int(f.read().strip()))\n"
            "except (OSError, ValueError):\n"
            "    alive = False\n"
            "print('1' if alive else '0', end='')\n"
        )
        out = self._execute(code, "running", 60).strip()
        # anything but the two markers is a garbled answer: the caller must not take a live run for dead
        if out not in ("0", "1"):
            raise BridgeError(f"bridge running {cwd}: unexpected response {out[:40]!r}")
        return out == "1"

    def snapshot(self, cwd: str, status: str, usage: str | None = None, usage_bytes: int = 0,
                 listing: str | None = None, archive: str | None = None) -> dict:
        """What a poll reads (_snapshot_of), in one kernel call instead of up to four (each costs about 4 s).

        archive: a folder to pack in the same call once its run ended (status phase "finished" with exit code 0, and the
        group of <cwd>/run/pid gone): the result's "archive" is then {"data": tar.gz bytes, "listing": {path: [size,
        sha256]}} as get_dir's (unpack_archive), or None (the run goes on, or the folder is above ARCHIVE_INLINE_MAX:
        get_dir downloads it). Saves get_dir's three kernel calls and its transfer at the end of a run."""
        code = (
            _GROUP_ALIVE_SRC + "\n"
            "import base64, hashlib, io, json, os, tarfile\n"
            "home = os.path.expanduser('~')\n"
            "def text(rel):\n"
            "    p = os.path.join(home, rel)\n"
            "    if not os.path.isfile(p) or os.path.getsize(p) > %d:\n"
            "        return None\n"
            "    with open(p, 'rb') as f:\n"
            "        return base64.b64encode(f.read()).decode('ascii')\n"
            "def tail(rel, n):\n"
            "    p = os.path.join(home, rel)\n"
            "    if not os.path.isfile(p):\n"
            "        return None\n"
            "    with open(p, 'rb') as f:\n"
            "        f.seek(max(0, os.path.getsize(p) - n))\n"
            "        return base64.b64encode(f.read()).decode('ascii')\n"
            "def listing(rel):\n"
            "    p = os.path.join(home, rel)\n"
            "    return sorted(os.listdir(p)) if os.path.isdir(p) else None\n"
            "def alive(rel):\n"
            "    try:\n"
            "        with open(os.path.join(home, rel, %r)) as f:\n"
            "            return _group_alive(int(f.read().strip()))\n"
            "    except (OSError, ValueError):\n"
            "        return False\n"
            "def packed(rel, status, alive):\n"
            "    try:\n"
            "        s = json.loads(base64.b64decode(status)) if status else None\n"
            "    except ValueError:\n"
            "        return None\n"
            "    src = os.path.join(home, rel)\n"
            "    if alive or not isinstance(s, dict) or s.get('phase') != 'finished' or s.get('exit_code') != 0 \\\n"
            "            or not os.path.isdir(src):\n"
            "        return None\n"
            "    buf, files, total = io.BytesIO(), {}, 0\n"
            "    with tarfile.open(fileobj=buf, mode='w:gz') as t:\n"
            "        for d, dirs, names in os.walk(src):\n"
            "            dirs.sort()\n"
            "            rel_d = os.path.relpath(d, src).replace(os.sep, '/')\n"
            "            if rel_d != '.':\n"
            "                t.add(d, arcname=rel_d, recursive=False)\n"
            "            for n in sorted(names):\n"
            "                p = os.path.join(d, n)\n"
            "                if os.path.islink(p) or not os.path.isfile(p):\n"
            "                    continue\n"
            "                with open(p, 'rb') as f:\n"
            "                    data = f.read()\n"
            "                total += len(data)\n"
            "                if total > %d:\n"
            "                    return None\n"
            "                r = os.path.relpath(p, src).replace(os.sep, '/')\n"
            "                info = t.gettarinfo(p, arcname=r)\n"
            "                info.size = len(data)\n"
            "                t.addfile(info, io.BytesIO(data))\n"
            "                files[r] = [len(data), hashlib.sha256(data).hexdigest()]\n"
            "    data = buf.getvalue()\n"
            "    if len(data) > %d:\n"
            "        return None\n"
            "    return {'data': base64.b64encode(data).decode('ascii'), 'listing': files}\n"
            "out = {'status': text(%r), 'usage': tail(%r, %d) if %r else None, "
            "'listing': listing(%r) if %r else None, 'alive': alive(%r)}\n"
            "if %r:\n"
            "    out['archive'] = packed(%r, out['status'], out['alive'])\n"
            "print(json.dumps(out), end='')\n"
        ) % (READ_TEXT_MAX_BYTES, PID_FILE, ARCHIVE_RAW_MAX, ARCHIVE_INLINE_MAX, status, usage or "", int(usage_bytes),
             bool(usage), listing or "", bool(listing), cwd, bool(archive), archive or "")
        out = self._execute(code, "snapshot", 60).strip()
        try:
            raw = json.loads(out)
            dec = lambda v: None if v is None else base64.b64decode(v).decode("utf-8", errors="replace")  # noqa: E731
            names = raw["listing"]
            if names is not None and not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
                raise ValueError("listing")
            if not isinstance(raw["alive"], bool):
                raise ValueError("alive")
            snap = {"status": dec(raw["status"]), "usage": dec(raw["usage"]), "listing": names, "alive": raw["alive"]}
            if archive:
                packed = raw["archive"]
                if packed is not None:
                    files = packed["listing"]
                    if not isinstance(files, dict):
                        raise ValueError("archive")
                    packed = {"data": base64.b64decode(packed["data"], validate=True), "listing": files}
                snap["archive"] = packed
            return snap
        except (ValueError, KeyError, TypeError) as exc:
            raise BridgeError(f"bridge snapshot {cwd}: unexpected response") from exc

    def deliver(self, files: list[tuple[str, "Path | str"]], cwd: str, script: str, guards: list[str]) -> bool:
        """Send a job's files and start its script, in one kernel call (each costs about 4 s) where the single calls take
        one or two per file and three for the start. files: (path from the pod home, a local file or a text); guards:
        files whose presence means the script was started before (a lost response, a restart): then nothing is written
        and nothing started, and the result is False. Otherwise each file that differs from the pod's copy is replaced
        (a temp file and a rename: a script that reads one sees the old or the new one), the script is started as by
        start_detached (detached, run/pid, run/logs/runner.out), and the result is True.

        The files travel as one tar.gz: in the code of the call up to DELIVER_INLINE_MAX, else uploaded first."""
        import hashlib
        import io
        import time
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for remote, content in files:
                data = Path(content).read_bytes() if isinstance(content, Path) else content.encode("utf-8")
                info = tarfile.TarInfo(remote)
                info.size, info.mtime, info.mode = len(data), int(time.time()), 0o644
                t.addfile(info, io.BytesIO(data))
        data = buf.getvalue()
        inline, remote_tar = None, None
        if len(data) <= DELIVER_INLINE_MAX:
            inline = base64.b64encode(data).decode("ascii")
        else:
            remote_tar = f"{TRANSFER_DIR}/{uuid.uuid4().hex}.tgz"
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / "deliver.tgz"
                local.write_bytes(data)
                # upload_start makes the folder; fresh: never the resume of an older partial upload
                self._call(lambda: self.bridge.upload_file(local, remote_tar, 1, True, self._conn()),
                           f"upload {remote_tar}")
        code = (
            "import base64, hashlib, io, os, subprocess, tarfile\n"
            "home = os.path.expanduser('~')\n"
            "def deliver(inline, src, digest, cwd, script, guards):\n"
            "    if src is None:\n"
            "        data = base64.b64decode(inline)\n"
            "    else:\n"
            "        p = os.path.join(home, src)\n"
            "        with open(p, 'rb') as f:\n"
            "            data = f.read()\n"
            "        os.remove(p)\n"
            "    if hashlib.sha256(data).hexdigest() != digest:\n"
            "        return 'BAD'\n"
            "    if any(os.path.exists(os.path.join(home, g)) for g in guards):\n"
            "        return 'LAUNCHED'\n"
            "    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as t:\n"
            "        for m in t.getmembers():\n"
            "            parts = m.name.split('/')\n"
            "            if not m.isfile() or m.name.startswith('/') or '..' in parts or parts[0] != 'abiss-live':\n"
            "                return 'BAD'\n"
            "            content = t.extractfile(m).read()\n"
            "            dst = os.path.join(home, m.name)\n"
            "            try:\n"
            "                with open(dst, 'rb') as f:\n"
            "                    if f.read() == content:\n"
            "                        continue\n"
            "            except OSError:\n"
            "                pass\n"
            "            os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
            "            tmp = os.path.join(os.path.dirname(dst), '.%%s.%%d.deliver' %% (os.path.basename(dst), os.getpid()))\n"
            "            with open(tmp, 'wb') as f:\n"
            "                f.write(content)\n"
            "            os.replace(tmp, dst)\n"
            "    wd = os.path.join(home, cwd)\n"
            "    logs = os.path.join(wd, 'run', 'logs')\n"
            "    os.makedirs(logs, exist_ok=True)\n"
            "    with open(os.path.join(logs, 'runner.out'), 'ab') as out:\n"
            "        p = subprocess.Popen(['bash', script], cwd=wd, start_new_session=True,\n"
            "            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)\n"
            "    with open(os.path.join(wd, %r), 'w') as f:\n"
            "        f.write('%%d\\n' %% p.pid)\n"
            "    return 'STARTED'\n"
            "print(deliver(%r, %r, %r, %r, %r, %r), end='')\n"
        ) % (PID_FILE, inline, remote_tar, hashlib.sha256(data).hexdigest(), cwd, script, list(guards))
        out = self._execute(code, "deliver", 120).strip()
        if out == "STARTED":
            return True
        if out == "LAUNCHED":
            return False
        raise BridgeError(f"bridge deliver {cwd}: unexpected response {out[:40]!r}")

    def get_dir(self, remote_dir: str, local: Path, only: list[str] | None = None) -> None:
        """only: the names of the folder's files to download (those that exist), else the whole folder.

        Download a folder, then check each file's size and sha256 against the listing of the
        archive itself, computed on the pod from the very bytes it put in the archive (a file that a
        late writer still appends to cannot differ from its listing). On a difference, build a new
        archive with a new listing and download once more, then give up (DownloadMismatch). RemoteMissing when
        there is no such folder on the pod."""
        bad: list[str] = []
        for _attempt in range(2):
            listing = self._download_dir(remote_dir, Path(local), only)
            bad = _mismatches(listing, Path(local))
            if not bad:
                return
        shown = ", ".join(bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
        raise DownloadMismatch(f"The run folder downloaded from the pod differs from the pod's copy twice: {shown}")

    def _download_dir(self, remote_dir: str, local: Path, only: list[str] | None = None) -> dict[str, list]:
        """Archive remote_dir on the pod, download and extract it; return the archive's listing
        {relative path: [size, sha256]} of its regular files (symbolic links are left out)."""
        remote_tar = f"{TRANSFER_DIR}/{uuid.uuid4().hex}.tgz"
        code = (
            "import hashlib, io, json, os, tarfile\n"
            "home = os.path.expanduser('~')\n"
            f"src = os.path.join(home, {remote_dir!r})\n"
            f"dst = os.path.join(home, {remote_tar!r})\n"
            "os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
            "listing = {}\n"
            f"only = {sorted(only) if only is not None else None!r}\n"
            "with tarfile.open(dst, 'w:gz') as t:\n"
            "    for d, dirs, files in os.walk(src):\n"
            "        if only is not None:\n"
            "            dirs[:] = []\n"
            "            files = [n for n in files if n in only]\n"
            "        dirs.sort()\n"
            "        rel_d = os.path.relpath(d, src).replace(os.sep, '/')\n"
            "        if rel_d != '.':\n"
            "            t.add(d, arcname=rel_d, recursive=False)\n"
            "        for n in sorted(files):\n"
            "            p = os.path.join(d, n)\n"
            "            if os.path.islink(p) or not os.path.isfile(p):\n"
            "                continue\n"
            "            with open(p, 'rb') as f:\n"
            "                data = f.read()\n"
            "            rel = os.path.relpath(p, src).replace(os.sep, '/')\n"
            "            info = t.gettarinfo(p, arcname=rel)\n"
            "            info.size = len(data)\n"
            "            t.addfile(info, io.BytesIO(data))\n"
            "            listing[rel] = [len(data), hashlib.sha256(data).hexdigest()]\n"
            "print('MISSING' if not os.path.isdir(src) else json.dumps(listing), end='')\n"
        )
        try:
            out = self._execute(code, "tar", 300).strip()
            if out == "MISSING":
                raise RemoteMissing(f"remote directory missing: {remote_dir}")
            try:
                listing = json.loads(out)
            except ValueError:
                listing = None
            if not isinstance(listing, dict):
                raise BridgeError(f"bridge tar {remote_dir}: unexpected response")
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "dir.tgz"
                self._call(lambda: self.bridge.download_file(remote_tar, archive, 1, True, self._conn()),
                           f"download {remote_dir}")
                _extract(archive, Path(local))
        finally:
            try:
                self._execute(f"import os\nos.remove(os.path.join(os.path.expanduser('~'), {remote_tar!r}))\n",
                              "cleanup", 60)
            except BridgeError:
                pass
        return listing

    def alive(self) -> bool:
        try:
            self._checked({"action": "ping"}, 30, "ping")
            return True
        except BridgeError:
            return False

    def remove_job_dir(self, job_id: str) -> None:
        """Remove abiss-live/jobs/<job_id> on the pod (ValueError for anything that is not a job id)."""
        rel = _job_dir_of(job_id)
        code = (
            "import os, shutil\n"
            f"jobs = os.path.realpath(os.path.join(os.path.expanduser('~'), {JOBS_DIR!r}))\n"
            f"p = os.path.realpath(os.path.join(os.path.expanduser('~'), {rel!r}))\n"
            "if os.path.dirname(p) == jobs and os.path.isdir(p):\n"
            "    shutil.rmtree(p)\n"
            "print('ok', end='')\n"
        )
        self._execute(code, "remove_job_dir", 120)
