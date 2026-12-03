"""The queue of generation jobs on the pod: one job on the GPUs at a time, first in first out.

A job's life: QUEUED -> SENDING (database, protocol.toml, machine.toml, run.sh to
abiss-live/jobs/<id>/) -> STARTING (run.sh started) -> GENERATING -> VALIDATING (read from
status.json, the tail of run/usage.jsonl and the checkpoints in run/intermediate/<db>/) ->
IMPORTING (run folder downloaded, on_finished) -> BENCHMARKING (a job with benchmark: the questions are in the demo
while bench<n>/bench.sh runs the three systems in dialogue with the simulated user on them; its folder is downloaded and
on_benchmark imports the dialogues) -> READY;
FAILED or CANCELLED on the way. tick() is one polling step; the caller (the HTTP app of
Task 6) runs it in a loop. Every change is saved to <state_dir>/jobs.json, and a new manager
resumes each job where it was: a sending job sends again, a started job is never started a
second time, an importing job downloads and imports again (so on_finished may run twice for
one job, after a restart in IMPORTING).

Transport failures (BridgeError) leave the job in its phase with connection_ok False, and the
next tick retries. Any other error fails a job that has not been launched yet (a retry would fail the
same way); a launched job may still run on the pod, so it keeps its phase like after a BridgeError, up to
MAX_POLL_ERRORS ticks in a row, and is then stopped on the pod before it is failed.

A launched job that ends (READY, FAILED, CANCELLED) has its process group stopped on the pod (vLLM
workers may outlive run.sh); when that stop cannot reach the pod, or the group outlives it, the next queued job
waits until the group is gone (at most LINGER_MAX_S), so that two runs never share the GPUs. The pid file of the
job's pod folder is the only handle on that group: remove_pod_copies keeps the folder of such a job until its group
is gone (and removes it then), and the list of these jobs is saved in jobs.json, so that a restart, a retry or a
delete (which drop the job itself) do not forget them.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .council_server import MESSAGE_STARTING, SERVE_SH, SERVER_DIR, serve_script
from .jobs import (BACKEND_IN_PROCESS, BACKEND_SERVER, MODELS, POD_HOME, WORKER_DIR, WORKER_STEP, RunSettings,
                   bench_dir, bench_script, benchmark_toml, check_id, legacy_run_script, machine_toml, protocol_toml,
                   resident_bench_script, resident_run_script, run_script, worker_machine_toml)
from .pod import BridgeError, DownloadMismatch, Pod, RemoteMissing, _job_dir_of
from .progress import Phase, benchmark_message, model_loading, parse_progress
from .text import last_error, strip_paths

__all__ = ["Job", "JobManager", "Phase"]

# Bytes of usage.jsonl (progress) or of a log (failure message) read at each poll
TAIL_BYTES = 64 * 1024
MAX_MESSAGE = 300
# Successful polls in a row that find no run.sh process and no final status before the job fails
DEAD_POLLS = 2
# After finished/0, seconds to wait for the rest of run.sh's process group to end before the run
# folder is downloaded anyway (vLLM's workers still write shutdown lines while run.sh exits)
FINISH_WAIT_S = 120
# Unknown errors (not BridgeError) in a row on a launched job before it is stopped and failed
MAX_POLL_ERRORS = 5
# How long the queue waits for the group of an ended job that could not be stopped (the pod did not answer)
LINGER_MAX_S = 600

log = logging.getLogger("abiss_gateway.manager")

ACTIVE = (Phase.SENDING, Phase.STARTING, Phase.GENERATING, Phase.VALIDATING, Phase.IMPORTING, Phase.BENCHMARKING)
TERMINAL = (Phase.READY, Phase.FAILED, Phase.CANCELLED)

MESSAGES = {
    Phase.QUEUED: "Waiting in the queue",
    Phase.SENDING: "Sending the database to the pod",
    Phase.STARTING: "Starting the run",
    Phase.GENERATING: "Writing the candidates",
    Phase.VALIDATING: "Validating",
    Phase.IMPORTING: "Importing the run",
    Phase.BENCHMARKING: "Benchmarking the three systems",
    Phase.READY: "Ready",
    Phase.CANCELLED: "Cancelled",
}


@dataclass
class Job:
    id: str
    db_id: str
    phase: Phase
    stage: int | None
    message: str
    created: float
    started: float | None
    finished: float | None
    settings: dict
    script: str
    connection_ok: bool = True
    # jobs.BACKEND_IN_PROCESS (the paper's council, each model loaded in turn) or jobs.BACKEND_SERVER (live mode: a
    # one-model council behind the resident vLLM server); a job of an older jobs.json ran in process
    backend: str = BACKEND_IN_PROCESS
    # whether run.sh is the operator's edit, not the generated one; None for a job of an older jobs.json
    edited: bool | None = None
    # the generation finished on the pod (finished/0 and the end event): a failure after it is one of the download or
    # the import, and a retry imports again without a new run (retry_import)
    generation_done: bool = False
    # a collection (an upload of several databases): their names, db_id being the collection's; None for one database
    # (and for a job of an older jobs.json)
    databases: list[str] | None = None
    # the name as the visitor typed it, shown on screen ("DataHealth_DBs"); db_id is its lowercase. None for a job of an
    # older jobs.json: the id is shown
    label: str | None = None
    # after the import of its generation, the job benchmarks the three systems on its accepted questions (False for a
    # job of an older jobs.json, and in the live mode: do_interaction.py has no council behind a server)
    benchmark: bool = False
    # the questions of the generation are in the demo (Generate and Validate, Results): from then on the database stays
    # there whatever happens to the benchmark
    generation_imported: bool = False
    # the attempt of the benchmark (its folder bench<n>/ on the pod; a retry is a new attempt), 0 before the first
    bench_attempt: int = 0
    # when the attempt's bench.sh was started; None before
    bench_started: float | None = None
    # the attempt finished on the pod (finished/0 and its result files): a failure after it is one of the download or
    # the import of the dialogues, and a retry imports again without a new benchmark
    bench_done: bool = False
    # its ABISS calls run in the resident worker (gateway --resident), which keeps the models asleep between jobs
    resident: bool = False

    @property
    def db_ids(self) -> list[str]:
        """The databases of the job's ABISS call (--db_ids)."""
        return list(self.databases) if self.databases else [self.db_id]


def _settings_dict(s: RunSettings) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(s).items()}


def _settings_of(d: dict) -> RunSettings:
    return RunSettings(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


NOT_FINISHED = "The run ended without finishing the generation"
# The prefixes of the failures of the benchmark (the GUI shows them at the step Benchmark)
BENCH_FAILED = "Benchmark failed"
DIALOGUE_IMPORT_FAILED = "Dialogue import failed"
BENCH_NO_RESULTS = f"{BENCH_FAILED}: the benchmark ended without the result files of the three systems"
BENCH_GPUS_HELD = f"{BENCH_FAILED}: the previous run of the job still holds the GPUs"
MESSAGE_WORKER_WARMING = "Loading the three models into the resident worker (once after it starts, about 17 min)"


def worker_file(name: str) -> str:
    """worker.py or worker.sh, the files of the resident worker that the gateway uploads to abiss-live/worker."""
    return (Path(__file__).with_name(name)).read_text(encoding="utf-8")
# The run folder to import is gone from the pod: the job fails, and a retry is a new generation (the GUI matches it)
RUN_GONE = "The run's files are no longer on the pod"
# timeout(1)'s exit code: the ABISS call of run.sh outlived its time limit (jobs.IN_PROCESS_TIMEOUT_S, jobs.SERVER_TIMEOUT_S)
TIMEOUT_EXIT = 124
TIMEOUT_MESSAGE = "The run took longer than its time limit and was stopped"


def loading_message(stage: int) -> str:
    """The message of a job whose validation stage is loading its model (in process, a load takes minutes)."""
    return f"Stage {stage}: loading the model…"


def _generation_finished(usage_tail: str | None) -> bool:
    """Whether the usage log ends with ABISS's end event of a finished generation
    ({"event": "end", "outcome": "finished", ...}): status.json alone says only that run.sh exited 0."""
    for line in reversed(re.split(r"[\r\n]+", usage_tail or "")):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") == "end":
            return event.get("outcome") == "finished"
    return False


def _last_line(text: str | None) -> str:
    for line in reversed(re.split(r"[\r\n]+", text or "")):
        if line.strip():
            return line.strip()[:MAX_MESSAGE]
    return ""


class _Cancelled(Exception):
    """The job was cancelled while a tick worked on it."""


class JobManager:
    def __init__(self, pod: Pod, state_dir: Path, on_finished: Callable[[Job, Path], None], *,
                 pod_home: str = POD_HOME, clock: Callable[[], float] = time.time, council_server: bool = False,
                 on_benchmark: Callable[[Job, Path], None] | None = None, resident: bool = False):
        """council_server: the live mode, a one-model council behind the resident vLLM server (gateway
        --council-server); the jobs submitted then have exactly one model and BACKEND_SERVER.

        on_benchmark: imports the dialogues of a job's benchmark (the downloaded folder bench<n>/, its results/). With
        it, a job of the paper's three-model council (in process) benchmarks the three systems after the import of its
        generation; without it (and in the live mode) a job ends at that import, as before."""
        self.pod = pod
        self.council_server = council_server
        self.on_benchmark = on_benchmark
        # the in-process jobs run their ABISS calls in the resident worker (abiss-live/worker), not in their own process
        self.resident = resident and not council_server
        self.state_dir = Path(state_dir)
        self.on_finished = on_finished
        self.pod_home = pod_home
        self.clock = clock
        self._lock = threading.RLock()       # the job list and jobs.json
        self._step_lock = threading.Lock()   # one tick or cancel at a time: they talk to the pod
        self._jobs: list[Job] = []
        # Consecutive successful polls that found no run.sh process, per job (Review: a dead
        # run must not block the queue, and one bad poll must not fail a job)
        self._dead_polls: dict[str, int] = {}
        # When a job's finished/0 was first seen while its process group was still alive
        self._finish_seen: dict[str, float] = {}
        # Unknown errors in a row of a launched job (I1)
        self._poll_errors: dict[str, int] = {}
        # Since when a job's benchmark waits for the job's last group to be gone before it starts
        self._bench_wait: dict[str, float] = {}
        # Ended jobs whose group could not be stopped, and since when: the queue waits for them (saved in jobs.json)
        self._lingering: dict[str, float] = {}
        # Of those, the jobs dropped from the list whose pod folder goes once their group is gone (remove_pod_copies)
        self._remove_when_gone: set[str] = set()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._load()
        # After a restart: the last launched job that ended may have left its group (a stop that did not reach the pod).
        # Only a recent one: an old pid file must never be signalled (its pgid may belong to another process by now)
        ended = [j for j in self._jobs if j.phase in TERMINAL and j.started is not None
                 and j.finished is not None and self.clock() - j.finished < LINGER_MAX_S]
        if ended:
            self._lingering.setdefault(max(ended, key=lambda j: j.finished or 0).id, self.clock())

    # --- state -----------------------------------------------------------------------

    @property
    def _state_file(self) -> Path:
        return self.state_dir / "jobs.json"

    def _load(self) -> None:
        if not self._state_file.is_file():
            return
        data = json.loads(self._state_file.read_text(encoding="utf-8"))
        names = {f.name for f in dataclasses.fields(Job)}
        for d in data.get("jobs", []):
            d = {k: v for k, v in d.items() if k in names}
            d["phase"] = Phase(d["phase"])
            self._jobs.append(Job(**d))
        # the same rule as for the last ended job below: only a recent entry, an old pid file is never signalled
        for job_id, since in (data.get("lingering") or {}).items():
            if isinstance(since, (int, float)) and self.clock() - since < LINGER_MAX_S:
                self._lingering[job_id] = float(since)
        self._remove_when_gone = {i for i in data.get("remove_when_gone") or [] if i in self._lingering}

    def _save(self) -> None:
        data = {"jobs": [{**dataclasses.asdict(j), "phase": j.phase.value} for j in self._jobs],
                "lingering": dict(self._lingering), "remove_when_gone": sorted(self._remove_when_gone)}
        tmp = self._state_file.with_name(self._state_file.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, self._state_file)

    def _find(self, job_id: str) -> Job:
        for j in self._jobs:
            if j.id == job_id:
                return j
        raise KeyError(job_id)

    def _update(self, job_id: str, **changes) -> Job:
        """Apply changes to a job and save; raise _Cancelled if the job was cancelled meanwhile."""
        with self._lock:
            job = self._find(job_id)
            if job.phase is Phase.CANCELLED:
                raise _Cancelled(job_id)
            for k, v in changes.items():
                setattr(job, k, v)
            self._save()
            return dataclasses.replace(job)

    def _job_dir(self, job: Job) -> str:
        return f"abiss-live/jobs/{job.id}"

    def _staged_root(self, job: Job) -> Path:
        """The job's copy of what goes to the pod's db/: <db>/<db>.sqlite of each of its databases."""
        return self.state_dir / "jobs" / job.id / "db"

    def _staged_db(self, job: Job) -> Path:
        return self._staged_root(job) / job.db_id

    def _checkpoints(self, job: Job) -> str:
        """The checkpoint folder of the job's ABISS call on the pod: a collection's databases share one (jobs._dbs)."""
        return f"{self._job_dir(job)}/run/intermediate" + ("" if job.databases else f"/{job.db_id}")

    def _local_run(self, job: Job) -> Path:
        return self.state_dir / "jobs" / job.id / "run"

    # --- public ----------------------------------------------------------------------

    @property
    def backend(self) -> str:
        """The backend of the jobs submitted from now on."""
        return BACKEND_SERVER if self.council_server else BACKEND_IN_PROCESS

    def validate(self, settings: RunSettings) -> None:
        settings.validate(single_model=self.council_server)

    def _benchmarks(self, settings: RunSettings) -> bool:
        """Whether a job with these settings benchmarks after its generation: the in-process council of the three
        models (the simulated user of the benchmark is that council), and an importer of the dialogues."""
        return self.on_benchmark is not None and not self.council_server and tuple(settings.models) == MODELS

    def generated_script(self, job_id: str, db_id: str, settings: RunSettings, databases: list[str] | None = None) -> str:
        """The run.sh that a job with these settings runs unless the operator edits it; databases: those of a
        collection named db_id."""
        if self.resident:
            return resident_run_script(job_id, databases or db_id, self.pod_home)
        return run_script(job_id, databases or db_id, backend=self.backend,
                          model=settings.models[0] if self.council_server else None)

    def is_edited(self, job: Job) -> bool:
        """Whether the job ran the operator's run.sh. A job of an older jobs.json has no record of it: its script is
        compared with the scripts that the gateway generates for it (both backends) and with the one of before."""
        if job.edited is not None:
            return job.edited
        if job.databases:
            return job.script != run_script(job.id, job.databases, backend=job.backend,
                                            model=(job.settings.get("models") or [None])[0]
                                            if job.backend == BACKEND_SERVER else None)
        generated = {run_script(job.id, job.db_id, limits=limits) for limits in (True, False)}
        generated.add(legacy_run_script(job.id, job.db_id))
        models = job.settings.get("models") or []
        if len(models) == 1:
            with contextlib.suppress(ValueError):
                generated |= {run_script(job.id, job.db_id, backend=BACKEND_SERVER, model=models[0], limits=limits)
                              for limits in (True, False)}
        return job.script not in generated

    def stop_council_server(self) -> bool:
        """Stop the resident council server (and so its watchdog) on the pod: True when it was running.

        ValueError while a job is active (it may be using the server: cancel it first); BridgeError from the pod."""
        with self._step_lock:
            with self._lock:
                active = next((j for j in self._jobs if j.phase in ACTIVE), None)
            if active is not None:
                raise ValueError(f"Job {active.id} is {active.phase.value}: cancel it before stopping the council server")
            was_running = self.pod.running(SERVER_DIR)
            self.pod.stop(SERVER_DIR)
            return was_running

    def jobs(self) -> list[Job]:
        with self._lock:
            return [dataclasses.replace(j) for j in self._jobs]

    def get(self, job_id: str) -> Job:
        with self._lock:
            return dataclasses.replace(self._find(job_id))

    def submit(self, db_id: str, sqlite_dir: Path, settings: RunSettings, script: str | None = None,
               databases: list[str] | None = None, label: str | None = None) -> Job:
        """Queue a job. sqlite_dir holds <db_id>.sqlite and maybe database_description/; both
        are copied into the state folder, so the caller may delete sqlite_dir afterwards.

        databases: a collection named db_id, one job (one ABISS call) for all of them; sqlite_dir then holds
        <db>/<db>.sqlite (and maybe <db>/database_description/) of each."""
        check_id("db_id", db_id)
        for name in databases or []:
            check_id("db_id", name)
        self.validate(settings)
        sqlite_dir = Path(sqlite_dir)
        sources = [(sqlite_dir / name, name) for name in databases] if databases else [(sqlite_dir, db_id)]
        for folder, name in sources:
            if not (folder / f"{name}.sqlite").is_file():
                raise ValueError(f"{folder / f'{name}.sqlite'} is missing")
        with self._lock:
            now = self.clock()
            base = f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{db_id}"
            taken = {j.id for j in self._jobs}
            job_id, n = base, 1
            while job_id in taken or (self.state_dir / "jobs" / job_id).exists():
                n += 1
                job_id = f"{base}-{n}"
            check_id("job_id", job_id)
            generated = self.generated_script(job_id, db_id, settings, databases)
            job = Job(id=job_id, db_id=db_id, phase=Phase.QUEUED, stage=None, message=MESSAGES[Phase.QUEUED],
                      created=now, started=None, finished=None, settings=_settings_dict(settings),
                      script=script if script is not None else generated, backend=self.backend,
                      edited=script is not None and script != generated,
                      databases=list(databases) if databases else None, label=label,
                      benchmark=self._benchmarks(settings), resident=self.resident)
            for folder, name in sources:
                staged = self._staged_root(job) / name
                staged.mkdir(parents=True)
                shutil.copyfile(folder / f"{name}.sqlite", staged / f"{name}.sqlite")
                if (folder / "database_description").is_dir():
                    shutil.copytree(folder / "database_description", staged / "database_description")
            self._jobs.append(job)
            self._save()
            return dataclasses.replace(job)

    def forget(self, job_id: str, *, remove_files: bool = False) -> None:
        """Drop a finished job (READY, FAILED, CANCELLED) from the list and from jobs.json.

        KeyError if unknown, ValueError if the job is queued or active. With remove_files its local
        folder (staged database copy, downloaded run) goes too. Waits for a running tick, like cancel."""
        with self._step_lock:
            with self._lock:
                job = self._find(job_id)
                if job.phase not in TERMINAL:
                    raise ValueError(f"Job {job_id} is {job.phase.value}: only a finished job can be removed")
                self._jobs = [j for j in self._jobs if j.id != job_id]
                self._dead_polls.pop(job_id, None)
                self._finish_seen.pop(job_id, None)
                self._poll_errors.pop(job_id, None)
                self._save()
        if remove_files:
            shutil.rmtree(self.state_dir / "jobs" / job_id, ignore_errors=True)

    def can_retry_import(self, job: Job) -> bool:
        """Whether a failed job failed after its generation finished (download or import), or a cancelled one was
        cancelled during its import (a misclick must not cost a new generation): a retry imports again."""
        if job.phase is Phase.CANCELLED:
            return job.generation_done
        return job.phase is Phase.FAILED and job.message != RUN_GONE and \
            (job.generation_done or job.message.startswith("Import failed"))

    def retry_import(self, job_id: str) -> Job:
        """Back to IMPORTING, the same job: the run folder on the pod is downloaded and imported again (no new run).
        ValueError unless can_retry_import."""
        with self._step_lock:
            with self._lock:
                job = self._find(job_id)
                if not self.can_retry_import(job):
                    raise ValueError(f"Job {job_id} did not fail at the import: only its generation can be retried")
                job.phase, job.message, job.finished = Phase.IMPORTING, MESSAGES[Phase.IMPORTING], None
                job.connection_ok, job.generation_done = True, True
                self._save()
                return dataclasses.replace(job)

    def can_retry_benchmark(self, job: Job) -> bool:
        """Whether a failed or cancelled job has its generation in the demo and a benchmark to run: a retry runs (or, when
        it had finished on the pod, imports again) only the benchmark, the same job."""
        return job.phase in (Phase.FAILED, Phase.CANCELLED) and job.benchmark and job.generation_imported

    def retry_benchmark(self, job_id: str) -> Job:
        """Back to BENCHMARKING, the same job: an attempt that finished on the pod is downloaded and imported again,
        any other is run again in a new folder bench<n+1>/. ValueError unless can_retry_benchmark."""
        with self._step_lock:
            with self._lock:
                job = self._find(job_id)
                if not self.can_retry_benchmark(job):
                    raise ValueError(f"Job {job_id} has no benchmark to retry")
                if not job.bench_done:
                    job.bench_attempt, job.bench_started = job.bench_attempt + 1, None
                job.phase, job.message, job.finished = Phase.BENCHMARKING, MESSAGES[Phase.BENCHMARKING], None
                job.connection_ok = True
                self._save()
                return dataclasses.replace(job)

    def cancel(self, job_id: str) -> Job:
        """Cancel a queued or running job; a running run.sh is stopped on the pod first.

        A finished job cannot be cancelled (ValueError); a cancelled one is returned as it is; an importing one is
        cancelled without a stop (its group was stopped before the download). A BridgeError while stopping leaves the
        job running."""
        with self._step_lock:
            with self._lock:
                job = self._find(job_id)
                if job.phase is Phase.CANCELLED:
                    return dataclasses.replace(job)
                if job.phase in (Phase.READY, Phase.FAILED):
                    raise ValueError(f"Job {job_id} is {job.phase.value} and cannot be cancelled")
                launched = job.phase in (Phase.STARTING, Phase.GENERATING, Phase.VALIDATING) or \
                    (job.phase is Phase.BENCHMARKING and job.bench_started is not None and not job.bench_done)
            if launched:
                try:
                    self.pod.stop(self._job_dir(job))
                except BridgeError:
                    with self._lock:
                        self._find(job_id).connection_ok = False
                        self._save()
                    raise
                # stop returns quietly also when the group outlived SIGKILL: probe it, the queue waits for it
                try:
                    alive = self.pod.running(self._job_dir(job))
                except Exception as exc:
                    log.warning("job %s: its process group could not be checked after the cancel: %s", job_id, exc)
                    alive = True
                if alive:
                    self._linger(job_id)
            with self._lock:
                job = self._find(job_id)
                job.phase, job.message, job.finished = Phase.CANCELLED, MESSAGES[Phase.CANCELLED], self.clock()
                self._save()
                return dataclasses.replace(job)

    def tick(self) -> None:
        """One polling step: start the next queued job if none is running, or poll the running one."""
        with self._step_lock:
            with self._lock:
                job = next((j for j in self._jobs if j.phase in ACTIVE), None)
                starting = job is None
                if starting:
                    job = next((j for j in self._jobs if j.phase is Phase.QUEUED), None)
                if job is None:
                    return
                job = dataclasses.replace(job)
            # outside the lock of the job list: this talks to the pod (the HTTP threads read the list meanwhile)
            if starting and self._lingering and not self._lingering_gone():
                return  # an ended run still holds its group (the GPUs): the queue waits
            try:
                self._advance(job)
                self._poll_errors.pop(job.id, None)
            except BridgeError:
                # Unknown: the transport failed. Keep the phase and retry; the dead-run count
                # starts again, so that only consecutive successful polls can fail the job
                self._dead_polls.pop(job.id, None)
                try:
                    self._update(job.id, connection_ok=False)
                except _Cancelled:
                    pass
            except _Cancelled:
                pass
            except Exception as exc:
                self._dead_polls.pop(job.id, None)
                message = f"{type(exc).__name__}: {exc}"[:MAX_MESSAGE]
                try:
                    current = self.get(job.id)
                    if current.started is not None:
                        # launched: its run may live on the pod. Keep the phase as after a BridgeError, a few ticks
                        n = self._poll_errors[job.id] = self._poll_errors.get(job.id, 0) + 1
                        if n < MAX_POLL_ERRORS:
                            log.warning("job %s: %s (%d of %d before it fails)", job.id, message, n, MAX_POLL_ERRORS)
                            self._update(job.id, connection_ok=False)
                            return
                        self._poll_errors.pop(job.id, None)
                        self._end(current, phase=Phase.FAILED, message=message)
                    else:  # permanent, before the launch: a retry would fail the same way and block the queue
                        self._update(job.id, phase=Phase.FAILED, finished=self.clock(), message=message)
                except (_Cancelled, KeyError):
                    pass

    def _sweep(self, job: Job) -> None:
        """Best effort: stop what is left of a launched job's process group on the pod. When the pod cannot be
        reached, the job is remembered and the queue waits for its group (_lingering_gone)."""
        try:
            self.pod.stop(self._job_dir(job))
            # stop returns quietly also when the group outlived SIGKILL: probe it
            alive = self.pod.running(self._job_dir(job))
        except Exception as exc:
            log.warning("job %s: its process group could not be stopped: %s", job.id, exc)
            alive = True
        if alive:
            self._linger(job.id)
        else:
            self._unlinger(job.id)

    def _linger(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self._lingering:
                self._lingering[job_id] = self.clock()
                self._save()

    def _unlinger(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._lingering or job_id in self._remove_when_gone:
                self._lingering.pop(job_id, None)
                self._remove_when_gone.discard(job_id)
                self._save()

    def remove_pod_copies(self, job_ids) -> list[str]:
        """Best effort: remove the pod folders (abiss-live/jobs/<id>/) of jobs dropped from the list; the ids whose
        folder was kept. The folder of a job whose group may be alive is kept, since its pid file is the only handle
        on the group: a job of _lingering is stopped again and probed, and its folder goes now if the group is gone,
        else when the queue finds it gone (_lingering_gone). Any other folder is only probed, never signalled (its pid
        file may be old). A pod that cannot be reached keeps the folders (the end-of-day cleanup tries again)."""
        kept = []
        with self._step_lock:  # _lingering is the tick's
            for job_id in job_ids:
                try:
                    d = _job_dir_of(job_id)
                    if job_id in self._lingering:
                        self.pod.stop(d)
                    alive = self.pod.running(d)
                except Exception as exc:
                    log.warning("the pod copy of job %s could not be checked: %s", job_id, exc)
                    alive = None
                if alive is False:
                    self._unlinger(job_id)
                    try:
                        self.pod.remove_job_dir(job_id)
                        continue
                    except Exception as exc:
                        log.warning("the pod copy of job %s could not be removed: %s", job_id, exc)
                elif job_id in self._lingering:
                    log.warning("job %s: its process group is still alive on the pod; its folder is kept until it "
                                "is gone", job_id)
                    with self._lock:
                        self._remove_when_gone.add(job_id)
                        self._save()
                kept.append(job_id)
        return kept

    def _end(self, job: Job, **changes) -> Job:
        """A launched job leaves the running phases: its group is stopped first, then the change is saved."""
        self._sweep(job)
        return self._update(job.id, finished=self.clock(), connection_ok=True, **changes)

    def _lingering_gone(self) -> bool:
        """Whether no ended job's group is left: each is stopped again, and dropped once it is gone (or after
        LINGER_MAX_S, with an error in the log)."""
        for job_id, since in list(self._lingering.items()):
            d = f"abiss-live/jobs/{job_id}"
            try:
                self.pod.stop(d)
                alive = self.pod.running(d)
            except Exception as exc:
                log.warning("job %s: its leftover group could not be checked: %s", job_id, exc)
                alive = True
            if not alive:
                remove = job_id in self._remove_when_gone
                self._unlinger(job_id)
                if remove:
                    try:
                        self.pod.remove_job_dir(job_id)
                    except Exception as exc:  # the end-of-day cleanup removes it (an orphan folder)
                        log.warning("the pod copy of job %s could not be removed: %s", job_id, exc)
            elif self.clock() - since >= LINGER_MAX_S:
                log.error("job %s: its process group is still alive after %d s; the queue goes on", job_id, LINGER_MAX_S)
                self._unlinger(job_id)
        return not self._lingering

    # --- one step of a job -------------------------------------------------------------

    def _advance(self, job: Job) -> None:
        if job.phase is Phase.QUEUED:
            job = self._update(job.id, phase=Phase.SENDING, message=MESSAGES[Phase.SENDING])
        if job.phase is Phase.SENDING:
            self._send(job)
            job = self._update(job.id, phase=Phase.STARTING, message=MESSAGES[Phase.STARTING],
                               connection_ok=True)
        if job.phase is Phase.STARTING and job.started is None:
            self._launch(job)
            job = self._update(job.id, started=self.clock(), connection_ok=True)
            return
        if job.phase in (Phase.STARTING, Phase.GENERATING, Phase.VALIDATING):
            job = self._poll(job)
        if job.phase is Phase.IMPORTING:
            job = self._import(job)
        if job is not None and job.phase is Phase.BENCHMARKING:
            self._benchmark(job)

    def _send(self, job: Job) -> None:
        d = self._job_dir(job)
        staged = self._staged_root(job)
        for f in sorted(staged.rglob("*")):
            if f.is_file():
                self.pod.put_file(f, f"{d}/db/{f.relative_to(staged).as_posix()}")
        self.pod.put_text(f"{d}/protocol.toml", protocol_toml(_settings_of(job.settings), job.db_ids))
        self.pod.put_text(f"{d}/machine.toml", machine_toml(d, self.pod_home, sleep=job.backend == BACKEND_IN_PROCESS))
        self.pod.put_text(f"{d}/run.sh", job.script)
        if job.resident:
            self.send_worker()
        if job.backend == BACKEND_SERVER:
            # only when it differs: a watchdog of the server may be running it
            text = serve_script()
            if self.pod.read_text(SERVE_SH) != text:
                self.pod.put_text(SERVE_SH, text)

    def send_worker(self) -> None:
        """The resident worker's files on the pod, each only when it differs (a running worker.sh may be reading it)."""
        for name, text in (("worker.py", worker_file("worker.py")), ("worker.sh", worker_file("worker.sh")),
                           ("machine.toml", worker_machine_toml(self.pod_home))):
            if self.pod.read_text(f"{WORKER_DIR}/{name}") != text:
                self.pod.put_text(f"{WORKER_DIR}/{name}", text)

    def _launch(self, job: Job) -> None:
        d = self._job_dir(job)
        # start_detached creates runner.out before it starts run.sh: if either file is there, an
        # earlier attempt started it (its response was lost, or the gateway restarted)
        if self.pod.read_text(f"{d}/status.json") is not None or \
                self.pod.read_tail(f"{d}/run/logs/runner.out", 1) is not None:
            return
        self.pod.start_detached("run.sh", cwd=d)

    def _poll(self, job: Job) -> Job:
        d = self._job_dir(job)
        raw = self.pod.read_text(f"{d}/status.json")
        try:
            status = json.loads(raw) if raw else None
        except json.JSONDecodeError:  # caught while run.sh rewrites it
            status = None
        state, code = (status.get("phase"), status.get("exit_code")) if isinstance(status, dict) else (None, None)
        if state is None or state == "started":
            changes: dict = {}
            if state == "started" and status.get("step") == "council_server":
                # run.sh waits for the resident council server (it may be loading its model)
                changes = dict(phase=Phase.STARTING, stage=None, message=MESSAGE_STARTING)
            elif state == "started" and status.get("step") == WORKER_STEP:
                # the resident worker loads the three models (its first job after a start)
                changes = dict(phase=Phase.STARTING, stage=None, message=MESSAGE_WORKER_WARMING)
            elif state == "started":
                usage = self.pod.read_tail(f"{d}/run/usage.jsonl", TAIL_BYTES) or ""
                checkpoints = self.pod.list_dir(self._checkpoints(job)) or []
                phase, stage = parse_progress(usage, checkpoints)
                # The tail shows only the latest events: never go back
                if job.phase is Phase.VALIDATING:
                    phase = Phase.VALIDATING
                if job.stage is not None and (stage is None or stage < job.stage):
                    stage = job.stage
                message = f"Validation stage {stage}/10" if stage is not None else MESSAGES[phase]
                if stage is not None and job.backend == BACKEND_IN_PROCESS and model_loading(usage, checkpoints):
                    message = loading_message(stage)
                changes = dict(phase=phase, stage=stage, message=message)
            # Without a final status, run.sh must still be running. Its EXIT trap never runs after
            # SIGKILL (OOM) or a pod restart, and an edited script may write no status at all.
            if self.pod.running(d):
                self._dead_polls.pop(job.id, None)
            else:
                self._dead_polls[job.id] = self._dead_polls.get(job.id, 0) + 1
                if self._dead_polls[job.id] >= DEAD_POLLS:
                    self._dead_polls.pop(job.id, None)
                    line = strip_paths(_last_line(self.pod.read_tail(f"{d}/run/logs/runner.out", TAIL_BYTES)))
                    message = "run.sh stopped without a final status" + (f": {line}" if line else "")
                    return self._end(job, phase=Phase.FAILED, message=message[:MAX_MESSAGE])
            return self._update(job.id, connection_ok=True, **changes)
        self._dead_polls.pop(job.id, None)
        if state == "finished" and code == 0:
            # The download waits for the whole group: late writers still append to the run folder
            if self.pod.running(d):
                first = self._finish_seen.setdefault(job.id, self.clock())
                if self.clock() - first < FINISH_WAIT_S:
                    return self._update(job.id, connection_ok=True)
            self._finish_seen.pop(job.id, None)
            if not _generation_finished(self.pod.read_tail(f"{d}/run/usage.jsonl", TAIL_BYTES)):
                return self._end(job, phase=Phase.FAILED, message=NOT_FINISHED)
            # what is left of the group (a writer past FINISH_WAIT_S) goes before the download
            self._sweep(job)
            return self._update(job.id, phase=Phase.IMPORTING, message=MESSAGES[Phase.IMPORTING],
                                connection_ok=True, generation_done=True)
        if state in ("finished", "failed"):
            # the error of the last traceback (vLLM's shutdown noise follows it), paths stripped
            line = last_error(self.pod.read_tail(f"{d}/run/logs/generation.log", TAIL_BYTES)) or \
                last_error(self.pod.read_tail(f"{d}/run/logs/runner.out", TAIL_BYTES))
            if code == TIMEOUT_EXIT:  # the traceback of a python stopped by the limit would only mislead
                line = TIMEOUT_MESSAGE
            message = line or f"run.sh stopped with exit code {code}"
            return self._end(job, phase=Phase.FAILED, message=message[:MAX_MESSAGE])
        return self._end(job, phase=Phase.FAILED, message=f"status.json has an unknown phase {state!r}"[:MAX_MESSAGE])

    def _import(self, job: Job) -> Job | None:
        """The generation's run is downloaded and imported: then READY, or BENCHMARKING for a job with a benchmark and
        accepted questions. None when the job failed."""
        local = self._local_run(job)
        try:
            self.pod.get_dir(f"{self._job_dir(job)}/run", local)
        except DownloadMismatch as exc:  # downloaded twice, differs twice: a third tick would not help
            self._update(job.id, phase=Phase.FAILED, message=f"Import failed: {exc}"[:MAX_MESSAGE],
                         finished=self.clock(), connection_ok=True)
            return None
        except RemoteMissing:  # nothing left to import: a retry generates again (can_retry_import is False)
            self._update(job.id, phase=Phase.FAILED, message=RUN_GONE, finished=self.clock(), connection_ok=True,
                         generation_done=False)
            return None
        job = self._update(job.id, connection_ok=True)
        try:
            self.on_finished(job, local)
        except BridgeError:
            raise
        except Exception as exc:  # the import's own failure: shown to the visitor
            self._update(job.id, phase=Phase.FAILED, message=f"Import failed: {exc}"[:MAX_MESSAGE],
                         finished=self.clock())
            return None
        if job.benchmark and accepted_questions(local) > 0:
            # a new attempt: one imported again after a failed import never reuses the folder of an earlier one
            return self._update(job.id, phase=Phase.BENCHMARKING, message=MESSAGES[Phase.BENCHMARKING],
                                generation_imported=True, bench_attempt=job.bench_attempt + 1, bench_started=None,
                                bench_done=False)
        return self._update(job.id, phase=Phase.READY, message=MESSAGES[Phase.READY], finished=self.clock(),
                            generation_imported=True)

    # --- the benchmark -----------------------------------------------------------------

    def _bench_dir(self, job: Job) -> str:
        return f"{self._job_dir(job)}/{bench_dir(job.bench_attempt)}"

    def _local_bench(self, job: Job) -> Path:
        return self.state_dir / "jobs" / job.id / bench_dir(job.bench_attempt)

    def _benchmark(self, job: Job) -> None:
        """One step of a job's benchmark: send and start bench<n>/bench.sh, poll it, then download and import it."""
        b = self._bench_dir(job)
        if job.bench_started is None:
            # the marker is written before the start: after a lost response or a restart, an attempt is never started
            # a second time (one that never started is failed by the dead-run check below)
            if self.pod.read_text(f"{b}/launched") is None:
                # The job's last group (the generation's vLLM workers, a cancelled attempt) must be gone first: the start
                # overwrites run/pid, the only handle on it, and two groups would share the GPUs and the pinned memory
                d = self._job_dir(job)
                if self.pod.running(d):
                    since = self._bench_wait.setdefault(job.id, self.clock())
                    if self.clock() - since >= LINGER_MAX_S:
                        self._bench_wait.pop(job.id, None)
                        self._end(job, phase=Phase.FAILED, message=BENCH_GPUS_HELD)
                        return
                    self.pod.stop(d)
                    self._update(job.id, message="Benchmark: waiting for the previous run to free the GPUs",
                                 connection_ok=True)
                    return
                self._bench_wait.pop(job.id, None)
                self.pod.put_text(f"{b}/benchmark.toml", benchmark_toml())
                script = resident_bench_script(job.id, job.db_ids, job.bench_attempt, pod_home=self.pod_home) \
                    if job.resident else bench_script(job.id, job.db_ids, job.bench_attempt)
                if job.resident:
                    self.send_worker()
                self.pod.put_text(f"{b}/bench.sh", script)
                self.pod.put_text(f"{b}/launched", f"{self.clock()}\n")
                self.pod.start_detached(f"{bench_dir(job.bench_attempt)}/bench.sh", cwd=self._job_dir(job))
            self._update(job.id, bench_started=self.clock(), connection_ok=True)
            return
        if not job.bench_done:
            job = self._poll_bench(job)
            if job is None or not job.bench_done:
                return
        local = self._local_bench(job)
        try:
            self.pod.get_dir(b, local)
        except (DownloadMismatch, RemoteMissing) as exc:
            self._update(job.id, phase=Phase.FAILED, message=f"{DIALOGUE_IMPORT_FAILED}: {exc}"[:MAX_MESSAGE],
                         finished=self.clock(), connection_ok=True, bench_done=not isinstance(exc, RemoteMissing))
            return
        job = self._update(job.id, connection_ok=True)
        try:
            self.on_benchmark(job, local)
        except BridgeError:
            raise
        except Exception as exc:
            self._update(job.id, phase=Phase.FAILED, message=f"{DIALOGUE_IMPORT_FAILED}: {exc}"[:MAX_MESSAGE],
                         finished=self.clock())
            return
        self._update(job.id, phase=Phase.READY, message=MESSAGES[Phase.READY], finished=self.clock())

    def _poll_bench(self, job: Job) -> Job | None:
        """The benchmark's status.json, as _poll reads run.sh's: the job with bench_done once it finished with its
        result files, None when it failed."""
        d, b = self._job_dir(job), self._bench_dir(job)
        raw = self.pod.read_text(f"{b}/status.json")
        try:
            status = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            status = None
        state, code = (status.get("phase"), status.get("exit_code")) if isinstance(status, dict) else (None, None)
        if state is None or state == "started":
            changes: dict = {}
            if state == "started" and status.get("step") == WORKER_STEP:
                changes = dict(message=f"Benchmark: {MESSAGE_WORKER_WARMING[0].lower()}{MESSAGE_WORKER_WARMING[1:]}")
            elif state == "started":
                changes = dict(message=benchmark_message(self.pod.read_tail(f"{b}/usage.jsonl", TAIL_BYTES) or ""))
            if self.pod.running(d):
                self._dead_polls.pop(job.id, None)
            else:
                self._dead_polls[job.id] = self._dead_polls.get(job.id, 0) + 1
                if self._dead_polls[job.id] >= DEAD_POLLS:
                    self._dead_polls.pop(job.id, None)
                    line = strip_paths(_last_line(self.pod.read_tail(f"{d}/run/logs/runner.out", TAIL_BYTES)))
                    message = f"{BENCH_FAILED}: bench.sh stopped without a final status" + (f": {line}" if line else "")
                    self._end(job, phase=Phase.FAILED, message=message[:MAX_MESSAGE])
                    return None
            return self._update(job.id, connection_ok=True, **changes)
        self._dead_polls.pop(job.id, None)
        if state == "finished" and code == 0:
            if self.pod.running(d):
                first = self._finish_seen.setdefault(job.id, self.clock())
                if self.clock() - first < FINISH_WAIT_S:
                    return self._update(job.id, connection_ok=True)
            self._finish_seen.pop(job.id, None)
            results = self.pod.list_dir(f"{b}/results") or []
            if any(f"{m}.json" not in results or f"{m}_council_tracking.json" not in results for m in MODELS):
                self._end(job, phase=Phase.FAILED, message=BENCH_NO_RESULTS)
                return None
            self._sweep(job)
            return self._update(job.id, message="Importing the dialogues", connection_ok=True, bench_done=True)
        line = last_error(self.pod.read_tail(f"{b}/logs/benchmark.log", TAIL_BYTES)) or \
            last_error(self.pod.read_tail(f"{d}/run/logs/runner.out", TAIL_BYTES))
        if code == TIMEOUT_EXIT:
            line = TIMEOUT_MESSAGE
        message = f"{BENCH_FAILED}: " + (line or f"bench.sh stopped with exit code {code}")
        self._end(job, phase=Phase.FAILED, message=message[:MAX_MESSAGE])
        return None


def accepted_questions(run_dir: Path) -> int:
    """The accepted questions of a downloaded run (run/questions/questions.json, ABISS's own list), 0 without it."""
    try:
        data = json.loads((Path(run_dir) / "questions" / "questions.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    return len(data) if isinstance(data, list) else 0
