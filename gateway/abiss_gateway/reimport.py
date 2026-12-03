"""python -m abiss_gateway.reimport <job_id> [--port 8765] [--state-dir ...] [--data-dir ...] [--gui-dir ...]

Operator command: run on_finished (import into the demo data, then the build of the download) on the run
folder that a job already downloaded, and on success mark the job READY in jobs.json. For a job that
failed to import (a fixed importer, say) so that the pod run need not be repeated.

The gateway must be stopped: it holds jobs.json and the demo data in memory and on disk, and a second
writer would race with it. The command refuses when http://127.0.0.1:<port>/api/health answers.
"""
from __future__ import annotations

import argparse
import logging
import urllib.error
import urllib.request
from pathlib import Path

from .importer import make_on_finished
from .manager import MESSAGES, JobManager, Phase

ROOT = Path.home() / "abiss-live"


def gateway_answers(port: int, host: str = "127.0.0.1") -> bool:
    """Whether a gateway (or anything else) answers the health URL: any HTTP response counts."""
    try:
        urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=2).close()
        return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError):
        return False


def reimport(job_id: str, *, state_dir: Path, data_dir: Path, gui_dir: Path) -> None:
    """Import the downloaded run of the job and mark it READY (jobs.json written atomically by the manager's own save)."""
    state_dir = Path(state_dir)
    manager = JobManager(None, state_dir, lambda job, run: None)  # no pod: nothing here talks to it
    try:
        job = manager._find(job_id)
    except KeyError:
        raise SystemExit(f"no job {job_id!r} in {state_dir / 'jobs.json'}") from None
    run = manager._local_run(job)
    if not (run / "questions").is_dir():
        raise SystemExit(f"the run of {job_id} was not downloaded: {run / 'questions'} is missing")
    if job.phase not in (Phase.FAILED, Phase.READY):
        raise SystemExit(f"job {job_id} is {job.phase.value}: only a failed or ready job can be imported again")
    on_finished = make_on_finished(data_dir=data_dir, gui_dir=gui_dir, state_dir=state_dir)
    on_finished(job, run)  # the database it reads is the job's own db/: the file that was sent to the pod
    manager._update(job.id, phase=Phase.READY, message=MESSAGES[Phase.READY], finished=manager.clock())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="abiss_gateway.reimport", description=__doc__.split("\n\n")[0])
    ap.add_argument("job_id")
    ap.add_argument("--port", type=int, default=8765, help="the gateway's port, to check that it is stopped")
    ap.add_argument("--state-dir", type=Path, default=ROOT / "gateway" / "state")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "demo-gui-v3" / "data")
    ap.add_argument("--gui-dir", type=Path, default=ROOT / "demo-gui-v3")
    args = ap.parse_args(argv)
    if gateway_answers(args.port):
        raise SystemExit(f"a gateway answers on port {args.port}: stop it first (it would overwrite jobs.json and the demo data)")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        reimport(args.job_id, state_dir=args.state_dir, data_dir=args.data_dir, gui_dir=args.gui_dir)
    except Exception as exc:  # ImportFailed and the like: one line, exit code 1
        raise SystemExit(f"re-import of {args.job_id} failed: {exc}") from None
    print(f"{args.job_id}: imported, marked READY")


if __name__ == "__main__":
    main()
