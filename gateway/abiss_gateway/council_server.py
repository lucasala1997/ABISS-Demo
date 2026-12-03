"""The resident council server of the live mode (gateway --council-server): serve.sh and what the gateway reads of it.

serve.sh (beside this file) is uploaded to abiss-live/server/serve.sh with every job of the live mode; it starts one
`vllm serve` on the pod, bound to 127.0.0.1, and a watchdog that stops it when no job used it for 15 min. The server's
group leader is in abiss-live/server/run/pid, where Pod.stop and Pod.running look for <cwd>/run/pid: the gateway stops
and probes it with the Pod's own calls.
"""
from __future__ import annotations

import json
from pathlib import Path

from .jobs import BACKEND_IN_PROCESS, BACKEND_SERVER

SERVER_DIR = "abiss-live/server"
SERVE_SH = f"{SERVER_DIR}/serve.sh"
MESSAGE_STARTING = "Starting the council server (about 6 min when it is not up yet, longer the first time)"
# ABISS docs/guides/API_BACKENDS.md: how an API council departs from the paper's protocol
DIFFERENCES_DOC = "docs/guides/API_BACKENDS.md#what-differs-from-the-papers-systems"


def serve_script() -> str:
    return (Path(__file__).with_name("serve.sh")).read_text(encoding="utf-8")


def backend_of_run(run_dir: Path | None) -> str | None:
    """The council backend that a run used, from its usage log: BACKEND_SERVER when its stages connected to an
    openai_compatible server, BACKEND_IN_PROCESS when its models were loaded, None without a usage log."""
    usage = Path(run_dir) / "usage.jsonl" if run_dir else None
    if usage is None or not usage.is_file():
        return None
    loaded = False
    for line in usage.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("event") == "connect" and event.get("backend") == "openai_compatible":
            return BACKEND_SERVER
        loaded = loaded or event.get("event") == "load"
    return BACKEND_IN_PROCESS if loaded else None
