"""python -m abiss_gateway.worker_ctl start|stop|status [--pod bridge|local:<dir>]

Operator command for the resident ABISS worker (gateway --resident; abiss-live/worker on the pod, worker.py), through the
Pod as the gateway reaches it.

start: sends the worker's files and starts it; it loads the three models once (about 17 min), then waits for jobs. Run
it before the doors open, so that the first visitor's job finds the models loaded. status: stopped, or the worker's
state (warming / ready / busy <job>) with the seconds its warm-up took and its engines. stop: SIGTERM to the worker's
group, SIGKILL after 20 s: the GPUs and the ~440 GiB of pinned host memory are free again (a job that is using it fails).
"""
from __future__ import annotations

import argparse
import json
import time

from .jobs import POD_HOME, WORKER_DIR, worker_machine_toml
from .pod import BridgeError

CTL_DIR = f"{WORKER_DIR}/ctl"
START_SH = 'exec bash "$HOME/abiss-live/worker/worker.sh" start\n'


def send(pod, pod_home: str = POD_HOME) -> None:
    from .manager import worker_file
    for name, text in (("worker.py", worker_file("worker.py")), ("worker.sh", worker_file("worker.sh")),
                       ("machine.toml", worker_machine_toml(pod_home))):
        if pod.read_text(f"{WORKER_DIR}/{name}") != text:
            pod.put_text(f"{WORKER_DIR}/{name}", text)


def start(pod, pod_home: str = POD_HOME) -> None:
    """Send the files and run worker.sh start (it returns at once; the worker detaches in its own session)."""
    send(pod, pod_home)
    pod.put_text(f"{CTL_DIR}/start.sh", START_SH)
    pod.start_detached("start.sh", cwd=CTL_DIR)


def status_line(pod) -> str:
    if not pod.running(WORKER_DIR):
        return "stopped"
    raw = pod.read_text(f"{WORKER_DIR}/state.json")
    try:
        state = json.loads(raw) if raw else {}
    except ValueError:
        state = {}
    s = state.get("state", "starting")
    since = state.get("since")
    ago = f" for {int(time.time() - since)} s" if isinstance(since, (int, float)) else ""
    job = f" {state['job']}" if state.get("job") else ""
    warm = f"; warm-up took {state['warm_s']} s" if state.get("warm_s") is not None else ""
    return f"running: {s}{job}{ago}{warm}; {state.get('engines', '?')} engines"


def main(argv: list[str] | None = None) -> None:
    from .__main__ import make_pod
    ap = argparse.ArgumentParser(prog="abiss_gateway.worker_ctl", description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["start", "stop", "status"])
    ap.add_argument("--pod", default="bridge", help="bridge | local:<dir>")
    args = ap.parse_args(argv)
    pod = make_pod(args.pod)
    try:
        if args.command == "status":
            print(status_line(pod))
        elif args.command == "start":
            start(pod, getattr(pod, "home", None) and str(pod.home) or POD_HOME)
            print("worker started: it loads the three models (about 17 min); `status` says when it is ready")
        else:
            was = pod.running(WORKER_DIR)
            pod.stop(WORKER_DIR)
            print("worker stopped" if was else "worker was not running")
    except BridgeError as exc:
        raise SystemExit(f"the pod could not be reached: {exc}") from None


if __name__ == "__main__":
    main()
