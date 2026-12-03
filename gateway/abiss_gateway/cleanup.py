"""python -m abiss_gateway.cleanup --end-of-day [--keep <db> ...] [--pod bridge|local:<dir>] [--port 8765]
[--state-dir ...] [--data-dir ...]

Operator command for the end of the booth day ("uploads are removed at the end of the day"): every uploaded database
goes, except those named with --keep (default: none; keep the plan-B database with --keep healthtech_toy; a collection,
an upload of several databases, is kept or removed whole by its name). For each: its
jobs (jobs.json and state/jobs/<id>/), its entry and questions in the demo data, its upload folder and download, and the
jobs' folders on the pod (abiss-live/jobs/<id>/). Then the resident council server and the resident ABISS worker are
stopped on the pod.

The gateway must be stopped: it holds jobs.json and the demo data, and would write them back. The command refuses when
http://127.0.0.1:<port>/api/health answers. A pod that cannot be reached leaves its copies (the command says so); run it
again when the bridge is back.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from .__main__ import make_pod
from .council_server import SERVER_DIR
from .jobs import WORKER_DIR
from .manager import JobManager
from .pod import JOBS_DIR, LocalPod  # noqa: F401  (tests patch LocalPod.stop)
from .reimport import gateway_answers
from .server import export_names, remove_from_data

ROOT = Path.home() / "abiss-live"
# The ids that JobManager.submit gives: <YYYYmmdd>-<HHMMSS>-<db>[-n]
JOB_ID_RE = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9_][A-Za-z0-9_.-]*")


def _uploads(state_dir: Path) -> list[dict]:
    out = []
    for f in sorted((state_dir / "uploads").glob("*/meta.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def end_of_day(*, pod, state_dir: Path, data_dir: Path, keep: set[str]) -> list[str]:
    """Remove every uploaded database not in keep (on the laptop and the pod), stop the council server; the names."""
    state_dir, data_dir = Path(state_dir), Path(data_dir)
    manager = JobManager(pod, state_dir, lambda job, run: None)
    uploads = _uploads(state_dir)
    # the databases of the uploads, and of jobs whose upload is already gone
    names = sorted(({m["db_id"] for m in uploads} | {j.db_id for j in manager.jobs()}) - keep)
    pod_jobs: list[str] = []
    for db_id in names:
        for job in manager.jobs():
            if job.db_id != db_id:
                continue
            if job.started is not None and job.phase.value not in ("ready", "failed", "cancelled"):
                try:  # a run left behind by a gateway that stopped mid-job
                    pod.stop(f"abiss-live/jobs/{job.id}")
                    alive = pod.running(f"abiss-live/jobs/{job.id}")
                except Exception as exc:
                    print(f"the run of job {job.id} could not be stopped: {exc}")
                    alive = True
                if alive:  # the next gateway's queue waits for it (jobs.json), its pod folder is kept below
                    manager._linger(job.id)
            with manager._lock:  # the gateway is stopped: no tick runs; drop the job whatever its phase
                manager._jobs = [j for j in manager._jobs if j.id != job.id]
                manager._save()
            shutil.rmtree(state_dir / "jobs" / job.id, ignore_errors=True)
            pod_jobs.append(job.id)
        remove_from_data(data_dir, db_id)
        downloads = {db_id}
        for meta in uploads:
            if meta["db_id"] == db_id:
                shutil.rmtree(state_dir / "uploads" / meta["upload_id"], ignore_errors=True)
                downloads |= set(export_names(meta))  # a collection: one download per database too
        for name in downloads:
            (state_dir / "exports" / f"{name}.zip").unlink(missing_ok=True)
    # orphans: job folders that no job of jobs.json names any more (a retry of before the final fixes dropped its job
    # but not its files). On the pod only names of the gateway's job ids (<date>-<time>-<db>), never other folders
    kept = {j.id for j in manager.jobs()}
    for d in sorted((state_dir / "jobs").glob("*")):
        if d.is_dir() and d.name not in kept:
            shutil.rmtree(d, ignore_errors=True)
    try:
        on_pod = pod.list_dir(JOBS_DIR) or []
    except Exception as exc:
        print(f"the job folders on the pod could not be listed: {exc}")
        on_pod = []
    pod_jobs += [n for n in on_pod if JOB_ID_RE.fullmatch(n) and n not in kept and n not in pod_jobs]
    for job_id in manager.remove_pod_copies(pod_jobs):
        print(f"the pod folder of job {job_id} is kept: its process group may still be alive (check nvidia-smi on the "
              "pod) or the pod could not be reached; run the cleanup again later")
    try:
        pod.stop(SERVER_DIR)
        print("council server stopped (if it was running)")
    except Exception as exc:
        print(f"the council server could not be stopped: {exc}")
    try:
        pod.stop(WORKER_DIR)
        print("resident worker stopped (if it was running): GPUs and pinned host memory free")
    except Exception as exc:
        print(f"the resident worker could not be stopped: {exc}")
    return names


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="abiss_gateway.cleanup", description=__doc__.split("\n\n")[0])
    ap.add_argument("--end-of-day", action="store_true", required=True,
                    help="remove every uploaded database (laptop and pod) except --keep, and stop the council server")
    ap.add_argument("--keep", action="append", default=[], help="an uploaded database or collection to keep, by its name in any case (repeatable)")
    ap.add_argument("--pod", default="bridge", help="bridge | local:<dir>")
    ap.add_argument("--port", type=int, default=8765, help="the gateway's port, to check that it is stopped")
    ap.add_argument("--state-dir", type=Path, default=ROOT / "gateway" / "state")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "demo-gui-v3" / "data")
    args = ap.parse_args(argv)
    if gateway_answers(args.port):
        raise SystemExit(f"a gateway answers on port {args.port}: stop it first (it would write jobs.json and the demo "
                         "data back)")
    gone = end_of_day(pod=make_pod(args.pod), state_dir=args.state_dir, data_dir=args.data_dir, keep={k.lower() for k in args.keep})
    print(f"removed: {', '.join(gone) if gone else 'nothing'}; kept: {', '.join(sorted(args.keep)) or 'nothing'}")


if __name__ == "__main__":
    main()
