"""The resident ABISS worker of the demo (gateway --resident): one Python process on the pod that keeps the three models'
vLLM engines asleep (sleep level 1) between jobs, so that a job never loads a model.

The gateway uploads this file to abiss-live/worker/worker.py; worker.sh starts it with ABISS's own Python, in a session of
its own, from the ABISS checkout. It must not import abiss_gateway: on the pod only ABISS is installed.

Why it works: ABISS keeps the engines of a sleep level in a module-level registry (models/model_vllm.py,
_SLEEPING_ENGINES), keyed by model folder, engine settings and level, and shuts them down only when the process exits. So
do_question_generation.main(argv) and do_interaction.main(argv), called one after the other in this process, wake the
engines that the previous call put to sleep. At start, the worker loads each model once with the engine settings that a
job's run computes (do_interaction.engine_kwargs on the machine file of the worker: the same tensor parallel size, GPU
share and level as the jobs' machine files), then puts it to sleep: the first job finds them warm.

Files in abiss-live/worker:
  machine.toml            the engine settings of the warm-up (the gateway writes it: the jobs' [benchmark] section)
  council.json            the models of the warm-up, the gateway's council profile (gateway --council):
                          {"council": name, "models": [...], "extra_models": [...]}; without it ABISS_WORKER_MODELS and
                          ABISS_WORKER_EXTRA_MODELS, else the paper's three and Qwen2.5-7B-Instruct
  awake.json              the models whose engines never sleep (--two-awake, or a council whose models all stay awake)
  engine_overrides.json   their GPU shares (ABISS --engine_overrides, named by machine.toml)
  requests/<name>.json    a job's request, written by its run.sh (through a temp file and mv):
                          {"kind": "generation" | "benchmark", "argv": [...], "log": <file>, "env": {name: value}}
  done/<name>.json        the outcome, written by the worker: {"exit_code": n, "error": str | null, "seconds": s}
  cancel/<name>           written by a run.sh that is stopped: the worker ends its whole process group (the engines
                          too: a call into ABISS cannot be interrupted safely), and the next job starts it again
  state.json              {"state": "warming" | "ready" | "busy", "job": <name> | null, "since": epoch, "pid": n,
                          "warm_s": s | null, "engines": n}
  heartbeat               epoch, every HEARTBEAT_S
  usage.jsonl             the usage log of the warm-up (its load events: the cold start, measured)
  logs/worker.log         what the worker and vLLM's engine processes print outside the jobs

A job's own output (ABISS's logging, print and tqdm) goes to the request's "log" file, and its usage and trace logs to
the files that its "env" names, as when run.sh ran ABISS itself. The worker ends by itself after IDLE_S without a job
(default 8 h), freeing the GPUs.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

ABISS_HOME = Path(os.environ.get("ABISS_HOME") or Path.home() / "abiss-live")
WORKER = ABISS_HOME / "worker"
ABISS_DIR = Path(os.environ.get("ABISS_WORKER_ABISS_DIR") or ABISS_HOME / "abiss")
MODELS_DIR = Path(os.environ.get("ABISS_WORKER_MODELS_DIR") or ABISS_HOME / "models")
# The models of the warm-up when the gateway wrote no council.json (warm_models): a worker started by hand
MODELS = [m for m in os.environ.get("ABISS_WORKER_MODELS", "gpt-oss-120b,Qwen3.5-122B-A10B-FP8,"
                                    "NVIDIA-Nemotron-3-Super-120B-A12B-FP8").split(",") if m]
# Smaller systems under test (gateway --extra-system): warmed too when their folder is on the pod, so that a visitor's
# choice of one loads nothing either (BF16 7B: about 15 GiB more of pinned host memory, one more sleeping engine)
EXTRA_MODELS = [m for m in os.environ.get("ABISS_WORKER_EXTRA_MODELS", "Qwen2.5-7B-Instruct").split(",") if m]
IDLE_S = float(os.environ.get("ABISS_WORKER_IDLE_S", 8 * 3600))
POLL_S = float(os.environ.get("ABISS_WORKER_POLL_S", 1.0))
HEARTBEAT_S = float(os.environ.get("ABISS_WORKER_HEARTBEAT_S", 5.0))
KINDS = {"generation": "do_question_generation", "benchmark": "do_interaction"}


def warm_models() -> tuple[list[str], list[str]]:
    """The models that the warm-up loads, and the smaller systems that it loads too when their folder is on the pod: those
    of council.json, which the gateway writes for its council profile (the light council warms no smaller system: its
    three engines stay awake, and a fourth would not fit beside them), else MODELS and EXTRA_MODELS."""
    try:
        data = json.loads((WORKER / "council.json").read_text(encoding="utf-8"))
        models = [str(m) for m in data["models"] if m]
        extras = [str(m) for m in data.get("extra_models") or [] if m]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return MODELS, EXTRA_MODELS
    return (models, extras) if models else (MODELS, EXTRA_MODELS)


def awake_models() -> set[str]:
    """The model folders whose engines never sleep (awake.json, written by the gateway for --two-awake), else none."""
    try:
        names = json.loads((WORKER / "awake.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {str(n) for n in names} if isinstance(names, list) else set()


def keep_awake(names: set[str]) -> None:
    """ABISS puts an engine to sleep when its last user closes it (ModelVLLM._do_close); these models' engines stay
    awake instead, so that their next use needs no wake-up. Everything else of ABISS is unchanged."""
    from models.model_vllm import ModelVLLM
    original = ModelVLLM._do_close

    def _do_close(self):
        engine = self._engine
        if engine is not None and engine.sleep_level is not None and Path(self.model_name).name in names:
            self._engine = None
            del self.model
            del self.tokenizer
            engine.users -= 1
            return
        return original(self)

    ModelVLLM._do_close = _do_close


def _write_json(path: Path, data: dict) -> None:
    """Through a temp file and rename: a reader never sees it half written."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class _Target(io.TextIOBase):
    """A stream that writes to the current job's log, or to the worker's own log between jobs."""

    def __init__(self, default):
        self.default = default
        self.current = None

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        out = self.current or self.default
        out.write(s)
        out.flush()
        return len(s)

    def flush(self) -> None:
        (self.current or self.default).flush()

    def isatty(self) -> bool:
        return False


class Worker:
    def __init__(self) -> None:
        for d in ("requests", "done", "cancel", "logs"):
            (WORKER / d).mkdir(parents=True, exist_ok=True)
        self.out = _Target(sys.__stdout__)
        self.job: str | None = None
        self.state = {"state": "warming", "job": None, "since": time.time(), "pid": os.getpid(), "warm_s": None,
                      "engines": 0}
        self.lock = threading.Lock()
        self.last_job_end = time.time()
        self.expected = len(MODELS)  # the engines of the warm-up: more after a job means its settings differ
        # ABISS's logging.basicConfig does nothing once the root logger has a handler: this one follows the job
        root = logging.getLogger()
        root.handlers[:] = []
        handler = logging.StreamHandler(self.out)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        self.log = logging.getLogger("abiss_worker")

    # --- state ---------------------------------------------------------------------------------------------------

    def set_state(self, **changes) -> None:
        with self.lock:
            self.state.update(changes, since=time.time())
            _write_json(WORKER / "state.json", self.state)

    def heartbeat(self) -> None:
        """Every HEARTBEAT_S: the heartbeat file, and the cancel of the running job (which ends the whole group)."""
        while True:
            tmp = WORKER / f".heartbeat.{os.getpid()}"
            tmp.write_text(f"{int(time.time())}\n")
            os.replace(tmp, WORKER / "heartbeat")
            job = self.job
            if job is not None and (WORKER / "cancel" / job).exists():
                self.log.warning("job %s cancelled: the worker ends its process group (the engines too)", job)
                _write_json(WORKER / "done" / f"{job}.json", {"exit_code": 130, "error": "cancelled", "seconds": None})
                (WORKER / "cancel" / job).unlink(missing_ok=True)
                self.end_group()
            if job is None and time.time() - self.last_job_end > IDLE_S:
                self.log.warning("no job for %d s: the worker ends and frees the GPUs", IDLE_S)
                self.end_group()
            time.sleep(HEARTBEAT_S)

    def end_group(self) -> None:
        (WORKER / "state.json").unlink(missing_ok=True)
        sys.__stdout__.flush()
        os.killpg(os.getpgid(0), signal.SIGKILL)

    # --- warm-up -------------------------------------------------------------------------------------------------

    def warm_up(self) -> None:
        """Load each model once with a job's engine settings, then put it to sleep."""
        start = time.time()
        os.environ["ABISS_USAGE_LOG"] = str(WORKER / "usage.jsonl")
        os.environ.pop("ABISS_TRACE_LOG", None)
        import do_interaction  # noqa: E402 (ABISS's own module, from its checkout)
        from models.model_vllm import ModelVLLM, _SLEEPING_ENGINES
        self.awake = awake_models()
        if self.awake:
            keep_awake(self.awake)
            self.log.info("engines that stay awake: %s", sorted(self.awake))
        from utils.model_configs import load_engine_overrides
        machine = str(WORKER / "machine.toml")
        dummy = str(WORKER / "machine.toml")  # an existing file where the parser wants one: nothing is read from it
        models, extras = warm_models()
        self.log.info("warming up: %s", models)
        if models and set(models) <= self.awake:
            # every engine of the council stays awake: the jobs ask its models at once (ABISS models.parallel)
            os.environ["ABISS_PARALLEL_MODELS"] = "1"
            self.log.info("the council's models run at once (ABISS_PARALLEL_MODELS=1)")
        paths = [str(MODELS_DIR / m) for m in models]
        paths += [str(MODELS_DIR / m) for m in extras if (MODELS_DIR / m / "config.json").is_file()]
        self.expected = len(paths)
        args, _ = do_interaction.parse_args([
            "--machine", machine, "--db_name", "warmup", "--db_root_path", str(WORKER), "--question_path", dummy,
            "--model_names", *paths, "--system_models", *paths, "--output_paths", *[dummy] * len(paths)])
        overrides = load_engine_overrides(args.engine_overrides)
        for path in paths:
            kwargs = do_interaction.engine_kwargs(path, args, overrides)
            model = ModelVLLM(model_name=path, sampling_kwargs={"max_tokens": 16, "seed": 42}, model_kwargs=kwargs,
                              sleep_level=args.council_sleep_level)
            model.init()
            model.close()
            self.log.info("warm: %s (%d engines)", path, len(_SLEEPING_ENGINES))
        os.environ.pop("ABISS_USAGE_LOG", None)
        self.set_state(state="ready", job=None, warm_s=round(time.time() - start, 1), engines=len(_SLEEPING_ENGINES))

    # --- jobs ----------------------------------------------------------------------------------------------------

    def next_request(self) -> Path | None:
        requests = sorted((p for p in (WORKER / "requests").glob("*.json")), key=lambda p: p.stat().st_mtime)
        return requests[0] if requests else None

    def run(self, request: Path) -> None:
        name = request.stem
        try:
            req = json.loads(request.read_text(encoding="utf-8"))
            module = KINDS[req["kind"]]
            argv = [str(a) for a in req["argv"]]
            log_path = Path(req["log"])
            env = {str(k): str(v) for k, v in (req.get("env") or {}).items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            _write_json(WORKER / "done" / f"{name}.json", {"exit_code": 2, "error": f"bad request: {exc}", "seconds": 0})
            request.unlink(missing_ok=True)
            return
        request.unlink(missing_ok=True)
        if (WORKER / "cancel" / name).exists():  # cancelled before it started: nothing to stop
            (WORKER / "cancel" / name).unlink(missing_ok=True)
            _write_json(WORKER / "done" / f"{name}.json", {"exit_code": 130, "error": "cancelled", "seconds": 0})
            return
        log_path.parent.mkdir(parents=True, exist_ok=True)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.job = name
        self.set_state(state="busy", job=name)
        start = time.time()
        code, error = 0, None
        with open(log_path, "a", encoding="utf-8") as log:
            self.out.current = log
            try:
                with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.out):
                    mod = __import__(module)
                    mod.main(argv)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
                error = None if code == 0 else f"SystemExit({exc.code!r})"
            except BaseException as exc:  # noqa: BLE001 (any failure of the job is the job's, not the worker's)
                traceback.print_exc(file=log)
                code, error = 1, f"{type(exc).__name__}: {exc}"[:2000]
            finally:
                log.flush()
                self.out.current = None
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        engines = self.engines()
        awake = self.awake_engines()
        _write_json(WORKER / "done" / f"{name}.json",
                    {"exit_code": code, "error": error, "seconds": round(time.time() - start, 1), "engines": engines})
        if awake or engines > self.expected:
            # A job that failed between a model's init() and its close() leaves that engine awake and in use: the next
            # job would start a second engine beside it, which the GPUs cannot hold. An engine more than the warm-up's
            # means a job's settings differ from it. Either way the worker ends, and the next job starts a clean one.
            self.log.error("after job %s: %d engines, awake or in use: %s; the worker ends its group", name, engines,
                           awake)
            self.end_group()
        self.job = None
        self.last_job_end = time.time()
        self.set_state(state="ready", job=None, engines=engines)
        self.log.info("job %s ended with %s in %.0f s (%d engines)", name, code, time.time() - start, engines)

    def awake_engines(self) -> list[str]:
        """The engines of ABISS's registry that are not asleep or still have a user (_Engine.asleep, _Engine.users)."""
        try:
            from models.model_vllm import _SLEEPING_ENGINES
        except ImportError:
            return []
        awake = getattr(self, "awake", set())
        return [k for k, e in _SLEEPING_ENGINES.items()
                if getattr(e, "users", 0) != 0 or (not getattr(e, "asleep", True) and not any(n in k for n in awake))]

    def engines(self) -> int:
        try:
            from models.model_vllm import _SLEEPING_ENGINES
        except ImportError:
            return 0
        return len(_SLEEPING_ENGINES)

    def serve(self) -> None:
        self.set_state(state="warming", job=None)
        threading.Thread(target=self.heartbeat, daemon=True).start()
        try:
            self.warm_up()
        except BaseException:  # noqa: BLE001
            self.log.error("warm-up failed:\n%s", traceback.format_exc())
            self.end_group()
        while True:
            request = self.next_request()
            if request is None:
                time.sleep(POLL_S)
                continue
            self.run(request)


def main() -> None:
    sys.path.insert(0, str(ABISS_DIR))
    os.chdir(ABISS_DIR)
    Worker().serve()


if __name__ == "__main__":
    main()
