"""python -m abiss_gateway --port 8765 [--operator] [--council-server] [--pod bridge|local:<dir>] [--gui-dir <dir>]
[--db-root <dir> ...] [--allowed-host <name> ...] [--max-upload-databases N] [--max-upload-mb N]
[--resident [--two-awake]] [--extra-system] [--council paper|light] [--tensor-parallel 2|4]

With --operator the gateway prints a random operator token once at start: the GUI opened with ?operator=1 asks for it."""
from __future__ import annotations

import argparse
import logging
import secrets
from pathlib import Path

import uvicorn

from .importer import make_on_benchmark, make_on_finished, make_on_partial
from .jobs import COUNCILS, PAPER, TENSOR_PARALLEL_SIZES
from .pod import BridgePod, LocalPod
from .server import MAX_UPLOAD_DATABASES, create_app

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
ROOT = Path.home() / "abiss-live"


def at_least_one(text: str) -> int:
    """An argparse type: an integer of at least 1."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n} is less than 1")
    return n


def make_pod(spec: str):
    if spec == "bridge":
        return BridgePod()
    if spec.startswith("local:") and len(spec) > 6:
        return LocalPod(Path(spec[6:]).expanduser())
    raise SystemExit(f"--pod must be 'bridge' or 'local:<dir>', not {spec!r}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="abiss_gateway")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--operator", action="store_true", help="allow editing run.sh (with ?operator=1 in the GUI); only with a loopback --host")
    ap.add_argument("--council-server", action="store_true",
                    help="live mode: each job has exactly one model, which writes and judges, behind a resident vLLM "
                         "server on the pod (abiss-live/server/serve.sh; stopped by its watchdog after 15 min without "
                         "a job); without it, the paper's three-model council runs in process")
    ap.add_argument("--allowed-host", action="append", default=[], dest="allowed_hosts",
                    help="another Host name the gateway answers (repeatable); 127.0.0.1, localhost and --host always")
    ap.add_argument("--pod", default="bridge", help="bridge | local:<dir>")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "demo-gui-v3" / "data")
    ap.add_argument("--gui-dist", type=Path, default=ROOT / "demo-gui-v3" / "dist")
    ap.add_argument("--state-dir", type=Path, default=ROOT / "gateway" / "state")
    ap.add_argument("--gui-dir", type=Path, default=ROOT / "demo-gui-v3",
                    help="the GUI v3 project: its importer (npm run import:run) imports each finished job")
    ap.add_argument("--db-root", type=Path, action="append", default=[], dest="db_roots",
                    help="a folder holding <db>/<db>.sqlite of demo databases, for their downloads (repeatable; "
                         "the first folder that has a database is used)")
    ap.add_argument("--max-upload-databases", type=at_least_one, default=MAX_UPLOAD_DATABASES,
                    help=f"the databases a visitor's .zip may hold (at least 1, default {MAX_UPLOAD_DATABASES}). The "
                         "operator (--operator, the GUI with ?operator=1) has no limit")
    ap.add_argument("--max-upload-mb", type=at_least_one, default=None,
                    help="the size of an upload in MB (default 200), which also raises the unpacked size of an archive, "
                         "the bytes and the time of its conversion: for a local run of big datasets, e.g. 2000")
    ap.add_argument("--no-benchmark", action="store_true",
                    help="end each job at the import of its generation, as the gateway v3 did; by default a job of the "
                         "three-model council then benchmarks the three systems on its accepted questions (Benchmarking "
                         "and Four Modes)")
    ap.add_argument("--poll-interval", type=float, default=3.0,
                    help="seconds between two polls of the running job (default 3; a poll is one call to the pod, "
                         "about 4 s through the bridge)")
    ap.add_argument("--no-partial", action="store_true",
                    help="show an upload's candidates only when its validation ends (by default they show as soon as "
                         "each writer finishes, and each validation stage fills in as the run ends it)")
    ap.add_argument("--two-awake", action="store_true",
                    help="with --resident: GPT-OSS stays awake while the two other models take turns (fewer wake-ups); "
                         "start the worker with `worker_ctl start --two-awake`")
    ap.add_argument("--extra-system", action="store_true",
                    help="offer the visitor a smaller system under test (Qwen2.5-7B-Instruct) besides the three models in "
                         "the benchmark of an upload; the council stays the three models")
    ap.add_argument("--resident", action="store_true",
                    help="run the jobs' ABISS calls in the resident worker of the pod (abiss-live/worker), which keeps the "
                         "three models asleep between jobs: no job loads a model. Start it before the first visitor "
                         "with `python -m abiss_gateway.worker_ctl start` (about 17 min); a job starts it otherwise")
    ap.add_argument("--council", choices=list(COUNCILS), default=PAPER.name,
                    help="the council of the uploads' jobs, the three models that write, validate, play the simulated "
                         "user and are the systems under test: paper (default, the paper's three, as the stored runs) "
                         "or light (gemma-4-26B-A4B-it, Qwen3.6-35B-A3B-FP8, Inkling-2-Mini: faster; with --resident all "
                         "three stay awake). Start the worker with the same --council")
    ap.add_argument("--tensor-parallel", type=int, choices=TENSOR_PARALLEL_SIZES, default=None,
                    help="the tensor parallel size of the jobs' engines in place of the council's (2): 4 on a server "
                         "with four GPUs. Start the worker with the same --tensor-parallel")
    args = ap.parse_args(argv)
    if args.operator and args.host not in LOOPBACK:
        raise SystemExit(f"--operator lets visitors run arbitrary scripts on the pod: it needs a loopback --host "
                         f"({', '.join(sorted(LOOPBACK))}), not {args.host!r}")
    council = COUNCILS[args.council]
    if args.council_server and not council.live_models:
        raise SystemExit(f"--council-server serves the paper's council only (serve.sh has no recipe for the models of "
                         f"--council {args.council})")
    if args.council_server and args.tensor_parallel is not None:
        raise SystemExit("--tensor-parallel sets the engines of the in-process council; the live mode's serve.sh has "
                         "its own recipes")
    if args.extra_system and not council.extra_systems:
        raise SystemExit(f"--extra-system adds a smaller system to the paper's council only, not to --council {args.council}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if not (args.gui_dir / "package.json").is_file():
        logging.getLogger("abiss_gateway").warning("%s is not the GUI v3 project (no package.json): "
                                                   "finished jobs will fail to import", args.gui_dir)
    on_finished = make_on_finished(data_dir=args.data_dir, gui_dir=args.gui_dir, state_dir=args.state_dir)
    on_benchmark = None if args.no_benchmark else make_on_benchmark(data_dir=args.data_dir, gui_dir=args.gui_dir,
                                                                    state_dir=args.state_dir)
    token = None
    if args.operator:
        # printed once, here: the GUI (?operator=1) asks for it, and every operator request carries it
        token = secrets.token_urlsafe(24)
        print(f"Operator token (the GUI with ?operator=1 asks for it): {token}", flush=True)
    hosts = sorted({"127.0.0.1", "localhost", args.host, *args.allowed_hosts})
    app = create_app(data_dir=args.data_dir, gui_dist=args.gui_dist, state_dir=args.state_dir,
                     pod=make_pod(args.pod), operator=args.operator, on_finished=on_finished,
                     on_benchmark=on_benchmark, resident=args.resident, poll_interval=args.poll_interval,
                     two_awake=args.two_awake, extra_system=args.extra_system,
                     on_partial=None if args.no_partial else make_on_partial(data_dir=args.data_dir, gui_dir=args.gui_dir,
                                                                              state_dir=args.state_dir),
                     db_roots=args.db_roots, council_server=args.council_server, operator_token=token,
                     allowed_hosts=hosts, max_upload_databases=args.max_upload_databases,
                     max_upload_mb=args.max_upload_mb, council=args.council, tensor_parallel=args.tensor_parallel)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
