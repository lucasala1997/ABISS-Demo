"""python -m abiss_gateway.worker_ctl start|stop|status [--pod bridge|local:<dir>] [--two-awake] [--council paper|light]
[--tensor-parallel 2|4]

Operator command for the resident ABISS worker (gateway --resident; abiss-live/worker on the pod, worker.py), through the
Pod as the gateway reaches it.

start: sends the worker's files and starts it; it loads the three models once (about 17 min), then waits for jobs. Run
it before the doors open, so that the first visitor's job finds the models loaded. status: stopped, or the worker's
state (warming / ready / busy <job>) with the seconds its warm-up took and its engines. stop: SIGTERM to the worker's
group, SIGKILL after 20 s: the GPUs and the ~440 GiB of pinned host memory are free again (a job that is using it fails).

--two-awake, --council and --tensor-parallel must be those of the gateway (python -m abiss_gateway): the worker warms the
models and the engine settings that they give, and the gateway's jobs look up the same engines. A running worker warmed
with other ones is started again by the next start (worker.sh compares the files of its warm-up).
"""
from __future__ import annotations

import argparse
import json
import time

from .jobs import COUNCILS, PAPER, POD_HOME, TENSOR_PARALLEL_SIZES, WORKER_DIR, Council, council, worker_settings
from .pod import BridgeError

CTL_DIR = f"{WORKER_DIR}/ctl"
START_SH = 'exec bash "$HOME/abiss-live/worker/worker.sh" start\n'


def send(pod, pod_home: str = POD_HOME, two_awake: bool = False, council: Council = PAPER) -> None:
    """The worker's files, as the gateway's JobManager.send_worker sends them for the same options."""
    from .manager import worker_file
    for name, text in (("worker.py", worker_file("worker.py")), ("worker.sh", worker_file("worker.sh")),
                       *worker_settings(pod_home, council.keeps_awake(two_awake), council)):
        if pod.read_text(f"{WORKER_DIR}/{name}") != text:
            pod.put_text(f"{WORKER_DIR}/{name}", text)


def start(pod, pod_home: str = POD_HOME, two_awake: bool = False, council: Council = PAPER) -> None:
    """Send the files and run worker.sh start (it returns at once; the worker detaches in its own session)."""
    send(pod, pod_home, two_awake, council)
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
    ap.add_argument("--two-awake", action="store_true",
                    help="GPT-OSS stays awake, the two others take turns (as the gateway's --two-awake)")
    ap.add_argument("--council", choices=list(COUNCILS), default=PAPER.name,
                    help="the council profile whose models the worker warms (as the gateway's --council; default paper)")
    ap.add_argument("--tensor-parallel", type=int, choices=TENSOR_PARALLEL_SIZES, default=None,
                    help="the tensor parallel size of the engines in place of the profile's (as the gateway's)")
    args = ap.parse_args(argv)
    pod = make_pod(args.pod)
    try:
        if args.command == "status":
            print(status_line(pod))
        elif args.command == "start":
            c = council(args.council, args.tensor_parallel)
            start(pod, getattr(pod, "home", None) and str(pod.home) or POD_HOME, args.two_awake, c)
            what = "the three models (about 17 min)" if c.name == PAPER.name else f"the three models of the {c.name} council"
            print(f"worker started: it loads {what}; `status` says when it is ready")
        else:
            was = pod.running(WORKER_DIR)
            pod.stop(WORKER_DIR)
            print("worker stopped" if was else "worker was not running")
    except BridgeError as exc:
        raise SystemExit(f"the pod could not be reached: {exc}") from None


if __name__ == "__main__":
    main()
