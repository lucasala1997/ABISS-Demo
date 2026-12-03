"""python -m abiss_gateway.server_ctl stop|status [--pod bridge|local:<dir>]

Operator command for the resident council server of the live mode (abiss-live/server on the pod), through the Pod as
the gateway reaches it. stop: SIGTERM to the server's process group, SIGKILL after 20 s (its watchdog ends with it);
a job that is using it then fails. status: whether it runs, with its model, port and the seconds since a job used it.
While the gateway runs, prefer POST /api/council-server/stop (the same stop, refused while a job is active): this
command is a second client of the bridge, which has not been tried next to a running gateway.
"""
from __future__ import annotations

import argparse
import time

from .__main__ import make_pod
from .council_server import SERVER_DIR
from .pod import BridgeError


def status_line(pod) -> str:
    if not pod.running(SERVER_DIR):
        return "stopped"
    model = (pod.read_text(f"{SERVER_DIR}/model") or "?").strip()
    port = (pod.read_text(f"{SERVER_DIR}/port") or "?").strip()
    last = (pod.read_text(f"{SERVER_DIR}/last_used") or "").strip()
    idle = f", last used {int(time.time()) - int(last)} s ago" if last.isdigit() else ""
    return f"running {model} on 127.0.0.1:{port}{idle}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="abiss_gateway.server_ctl", description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["stop", "status"])
    ap.add_argument("--pod", default="bridge", help="bridge | local:<dir>")
    args = ap.parse_args(argv)
    pod = make_pod(args.pod)
    try:
        if args.command == "status":
            print(status_line(pod))
            return
        was_running = pod.running(SERVER_DIR)
        pod.stop(SERVER_DIR)
        print("council server stopped" if was_running else "council server was not running")
    except BridgeError as exc:
        raise SystemExit(f"the pod could not be reached: {exc}") from None


if __name__ == "__main__":
    main()
