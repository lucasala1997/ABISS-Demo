"""Import of a finished job into the demo data of GUI v3, then the build of its download.

The import is the GUI's own TypeScript importer (demo-gui-v3, `npm run import:run`), which rebuilds
the index rows, the database entry and the detail files questions/Uploaded/<db>/*.json of the
uploaded database, recomputes every outcome from the run's votes, validates the result and writes
the demo JSON atomically. It replaces only the rows of the databases of the run, so a second
import of the same run leaves the data as it was (the manager may call on_finished twice for one
job, after a restart while IMPORTING).

The importer reads a run package laid out as questions/ plus intermediate/intermediate_initial.json;
ABISS writes the checkpoints of a run with --db_ids <db> under intermediate/<db>/, so the package is
staged in a temporary folder (the run folder stays as downloaded: it goes into the export).

DATA_LOCK serialises every read-modify-write of the demo JSON in the gateway: this import (in the
manager's poll thread) and the removal of an uploaded database (server._remove_from_data).

A collection (an upload of several databases, one ABISS call with all of them) is imported by import_collection into a
collection of its own, named by the visitor: the staged package names each database <collection>.<db>
(jobs.member_id), so that its questions never meet those of a database of the same name elsewhere (BIRD's financial,
Uploaded's bikeshare_toy). The renaming is by key (db_id, db_ids, the hashes per database), never by text: a database
name may appear in the SQL and the questions. The importer splits the run per db_id.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Callable

from .export import build_collection_export, build_export, run_date  # noqa: F401 (run_date: the import's source line)
from .jobs import member_id
from .text import strip_paths

log = logging.getLogger("abiss_gateway.importer")

DATA_LOCK = threading.Lock()
UPLOADED = "Uploaded"
IMPORT_TIMEOUT = 600  # seconds; the import of a mini run takes about 2 s
MAX_ERROR = 240


class ImportFailed(RuntimeError):
    """The importer refused the run, or could not run; the message is one line for the visitor."""


_HASHES = ("database_sha256", "column_descriptions_sha256")


def rename_databases(x, names: dict[str, str]):
    """The run's JSON with each database renamed (names: its own name -> its id in the demo), by key only: db_id,
    db_ids, and the keys of the hashes per database. Anything else (SQL, questions, the command line) is left alone."""
    if isinstance(x, list):
        return [rename_databases(v, names) for v in x]
    if not isinstance(x, dict):
        return x
    out = {}
    for k, v in x.items():
        if k == "db_id" and isinstance(v, str):
            out[k] = names.get(v, v)
        elif k == "db_ids" and isinstance(v, list):
            out[k] = [names.get(i, i) if isinstance(i, str) else i for i in v]
        elif k in _HASHES and isinstance(v, dict):
            out[k] = {names.get(db, db): h for db, h in v.items()}
        else:
            out[k] = rename_databases(v, names)
    return out


def _stage_package(run_dir: Path, dest: Path, names: dict[str, str] | None = None) -> None:
    """questions/*.json and intermediate/intermediate_initial.json of the run, as the importer reads them; names: the
    databases renamed (rename_databases)."""
    questions = sorted((run_dir / "questions").glob("*.json"))
    if not questions:
        raise ImportFailed("the run has no questions folder")
    initial = sorted(run_dir.glob("intermediate/*/intermediate_initial.json")) + \
        sorted(run_dir.glob("intermediate/intermediate_initial.json"))
    if len(initial) != 1:
        raise ImportFailed(f"the run has {len(initial)} intermediate_initial.json checkpoints, not one")
    try:
        written = json.loads(initial[0].read_text(encoding="utf-8")).get("questions")
    except (OSError, ValueError, AttributeError):
        written = None
    if written == []:  # nothing to show: the job fails visibly (a collection too, when none of its databases has one)
        raise ImportFailed("the run wrote no candidate question: there is nothing to import")
    (dest / "questions").mkdir(parents=True)
    (dest / "intermediate").mkdir()
    def put(src: Path, out: Path) -> None:
        if names:
            data = rename_databases(json.loads(src.read_text(encoding="utf-8")), names)
            out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        else:
            shutil.copyfile(src, out)
    for f in questions:
        put(f, dest / "questions" / f.name)
    put(initial[0], dest / "intermediate" / "intermediate_initial.json")


def public_line(line: str) -> str:
    """One line of the importer's error for the visitor: no "Error: " prefix, no server paths."""
    return strip_paths(re.sub(r"^\w*Error: ", "", line.strip()))[:MAX_ERROR]


def _error_line(proc: subprocess.CompletedProcess) -> str:
    lines = [l.strip() for l in (proc.stderr or "").splitlines() if l.strip()]
    line = next((l for l in lines if re.match(r"^\w*Error: ", l)), None) or (lines[0] if lines else None)
    if line is None:
        out = [l.strip() for l in (proc.stdout or "").splitlines() if l.strip()]
        line = out[-1] if out else f"the importer stopped with exit code {proc.returncode}"
    return public_line(line)


def import_run(run_dir: Path, db_root: Path, data_json: Path, gui_dir: Path, label: str | None = None) -> None:
    """Import the run folder of a finished job into the demo JSON data_json (detail files beside it).

    db_root holds <db>/<db>.sqlite: the database the run used (its tables go into the demo, and its
    hash is checked against the run's). label: the name the visitor typed, the database's name on screen (its id is the
    lowercase). Raises ImportFailed; on failure nothing is written."""
    _import(Path(run_dir), Path(db_root), Path(data_json), Path(gui_dir), UPLOADED, None,
            ["--database-name", label] if label else [])


def import_collection(run_dir: Path, db_root: Path, data_json: Path, gui_dir: Path, collection: str,
                      databases: list[str], label: str | None = None) -> None:
    """Import the run of a collection (one ABISS call on all its databases, one mixed tree) into a collection of its
    own: each database <collection>.<db> in the demo, named <db>. db_root holds <db>/<db>.sqlite of each, under its own
    name (the job's db/). label: the name the visitor typed, the collection's name on screen ("DataHealth_DBs"; collection
    is its lowercase id). Raises ImportFailed; on failure nothing is written."""
    _import(Path(run_dir), Path(db_root), Path(data_json), Path(gui_dir), collection,
            {db: member_id(collection, db) for db in databases}, ["--collection-name", label] if label else [])


def _stage_partial(run_dir: Path, dest: Path, names: dict[str, str] | None = None) -> None:
    """The checkpoints of a run at work (intermediate/*.json, as the gateway downloaded them), as the importer's --partial
    reads them; names: the databases renamed (rename_databases)."""
    files = sorted((run_dir / "intermediate").glob("*.json"))
    if not files:
        raise ImportFailed("the run has no checkpoint yet")
    (dest / "intermediate").mkdir(parents=True)
    for f in files:
        if names:
            data = rename_databases(json.loads(f.read_text(encoding="utf-8")), names)
            (dest / "intermediate" / f.name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        else:
            shutil.copyfile(f, dest / "intermediate" / f.name)


def import_partial(run_dir: Path, db_root: Path, data_json: Path, gui_dir: Path, collection: str | None = None,
                   databases: list[str] | None = None, label: str | None = None) -> None:
    """Import a run still at work (run_dir: its checkpoints in intermediate/) so that its candidates show while they
    are validated: those still in are "pending". A single database goes into Uploaded, a collection (collection,
    databases) into its own, as import_run and import_collection. Raises ImportFailed; on failure nothing is written."""
    if databases:
        _import(Path(run_dir), Path(db_root), Path(data_json), Path(gui_dir), collection,
                {db: member_id(collection, db) for db in databases},
                ["--collection-name", label] if label else [], partial=True)
    else:
        _import(Path(run_dir), Path(db_root), Path(data_json), Path(gui_dir), UPLOADED, None,
                ["--database-name", label] if label else [], partial=True)


def _import(run_dir: Path, db_root: Path, data_json: Path, gui_dir: Path, collection: str,
            names: dict[str, str] | None, extra: list[str] = (), partial: bool = False) -> None:
    npm = shutil.which("npm")
    if npm is None:
        raise ImportFailed("npm is not installed on the gateway machine")
    with tempfile.TemporaryDirectory(prefix="abiss-import-") as tmp:
        package = Path(tmp) / "run"
        (_stage_partial if partial else _stage_package)(run_dir, package, names)
        if names:  # the databases under their id in the demo, as the importer finds them: <root>/<id>/<id>.sqlite
            staged = Path(tmp) / "databases"
            for db, new in names.items():
                src = db_root / db
                if not (src / f"{db}.sqlite").is_file():
                    raise ImportFailed(f"the database {db} of the collection is missing")
                (staged / new).mkdir(parents=True)
                shutil.copyfile(src / f"{db}.sqlite", staged / new / f"{new}.sqlite")
                if (src / "database_description").is_dir():
                    shutil.copytree(src / "database_description", staged / new / "database_description")
            db_root = staged
        cmd = [npm, "run", "--silent", "import:run", "--",
               "--generation", str(package), "--databases", str(db_root),
               "--collection", collection, "--source", f"Uploaded at the booth, {run_date(run_dir)}",
               *(["--upload"] if names else []), *(["--partial"] if partial else []), *extra,
               "--data", str(data_json.resolve()), "--write"]
        try:
            proc = subprocess.run(cmd, cwd=gui_dir, capture_output=True, text=True, timeout=IMPORT_TIMEOUT,
                                  stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ImportFailed(f"the importer did not finish in {IMPORT_TIMEOUT} s") from None
    if proc.returncode != 0:
        log.error("import of %s failed (exit %s)\nstdout:\n%s\nstderr:\n%s", run_dir, proc.returncode,
                  proc.stdout, proc.stderr)
        raise ImportFailed(_error_line(proc))
    log.info("imported %s\n%s", run_dir, proc.stdout.strip())


def import_benchmark(bench_dir: Path, data_json: Path, gui_dir: Path, collection: str) -> None:
    """Import the dialogues of a job's benchmark (bench_dir: the downloaded bench<n>/, its results/ with one result file
    and one council tracking file per system) into the demo JSON, on the questions of its generation, already imported
    into collection (Uploaded for one database, the collection's id for a collection). The questions are found by their
    ids, so the databases need no renaming. Only the databases of these dialogues change (--upload). Raises
    ImportFailed; on failure nothing is written."""
    results = Path(bench_dir) / "results"
    if not results.is_dir() or not any(results.glob("*.json")):
        raise ImportFailed("the benchmark has no result files")
    npm = shutil.which("npm")
    if npm is None:
        raise ImportFailed("npm is not installed on the gateway machine")
    cmd = [npm, "run", "--silent", "import:run", "--",
           "--benchmark", str(results.resolve()), "--collection", collection,
           "--source", f"Benchmarked at the booth, {run_date(Path(bench_dir))}", "--upload",
           "--data", str(Path(data_json).resolve()), "--write"]
    try:
        proc = subprocess.run(cmd, cwd=gui_dir, capture_output=True, text=True, timeout=IMPORT_TIMEOUT,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ImportFailed(f"the importer did not finish in {IMPORT_TIMEOUT} s") from None
    if proc.returncode != 0:
        log.error("import of the benchmark %s failed (exit %s)\nstdout:\n%s\nstderr:\n%s", bench_dir, proc.returncode,
                  proc.stdout, proc.stderr)
        raise ImportFailed(_error_line(proc))
    log.info("imported the benchmark %s\n%s", bench_dir, proc.stdout.strip())


def make_on_partial(*, data_dir: Path, gui_dir: Path, state_dir: Path,
                    lock: threading.Lock = DATA_LOCK) -> Callable[[object, Path], None]:
    """The JobManager's on_partial: import the checkpoints of a job at work (its candidates show as they are validated)."""
    data_dir, gui_dir, state_dir = Path(data_dir), Path(gui_dir), Path(state_dir)

    def on_partial(job, run_dir: Path) -> None:
        db_root = state_dir / "jobs" / job.id / "db"
        databases = getattr(job, "databases", None)
        with lock:
            import_partial(run_dir, db_root, data_dir / "abiss_demo_data.json", gui_dir,
                           job.db_id if databases else None, databases, getattr(job, "label", None))

    return on_partial


def make_on_benchmark(*, data_dir: Path, gui_dir: Path, state_dir: Path,
                      lock: threading.Lock = DATA_LOCK) -> Callable[[object, Path], None]:
    """The JobManager's on_benchmark: import the dialogues of a job's benchmark, then drop the cached downloads of its
    databases (the export endpoint builds them again, now with the benchmark's results)."""
    data_dir, gui_dir, state_dir = Path(data_dir), Path(gui_dir), Path(state_dir)

    def on_benchmark(job, bench_dir: Path) -> None:
        databases = getattr(job, "databases", None)
        collection = job.db_id if databases else UPLOADED
        with lock:
            import_benchmark(bench_dir, data_dir / "abiss_demo_data.json", gui_dir, collection)
        names = [job.db_id] + [member_id(job.db_id, db) for db in databases or []]
        for name in names:
            (state_dir / "exports" / f"{name}.zip").unlink(missing_ok=True)

    return on_benchmark


def make_on_finished(*, data_dir: Path, gui_dir: Path, state_dir: Path,
                     lock: threading.Lock = DATA_LOCK) -> Callable[[object, Path], None]:
    """The JobManager's on_finished: import the run, then build the download of the database
    (<state_dir>/exports/<db>.zip, the cache the export endpoint serves). A collection's job (job.databases): one
    download per database (<collection>.<db>.zip) and one of the whole collection (<collection>.zip)."""
    data_dir, gui_dir, state_dir = Path(data_dir), Path(gui_dir), Path(state_dir)

    def cached(name: str, build: Callable[[Path], object], job) -> None:
        # The zip is a cache that the export endpoint builds again on demand: a failure here must not
        # fail a job whose questions are in the demo (a retry would cost a whole new run on the pod)
        out = state_dir / "exports" / f"{name}.zip"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{name}.{uuid.uuid4().hex[:6]}.tmp")
        try:
            build(tmp)
            os.replace(tmp, out)
        except Exception:
            log.exception("job %s is imported, but its download %s could not be built", job.id, out.name)
        finally:
            tmp.unlink(missing_ok=True)

    def on_finished(job, run_dir: Path) -> None:
        # the manager's copy of the uploaded database: the very file sent to the pod
        db_root = state_dir / "jobs" / job.id / "db"
        databases = getattr(job, "databases", None)
        label = getattr(job, "label", None)  # the name as typed; None for a job of an older jobs.json
        with lock:
            if databases:
                import_collection(run_dir, db_root, data_dir / "abiss_demo_data.json", gui_dir, job.db_id, databases,
                                  label)
                for db in databases:
                    cached(member_id(job.db_id, db), lambda tmp, db=db: build_export(
                        member_id(job.db_id, db), data_dir, db_root / db, tmp, run_dir, name=db, collection=job.db_id), job)
                cached(job.db_id, lambda tmp: build_collection_export(job.db_id, databases, data_dir, db_root, tmp,
                                                                      run_dir, label=label), job)
                return
            if label:
                import_run(run_dir, db_root, data_dir / "abiss_demo_data.json", gui_dir, label)
                cached(job.db_id, lambda tmp: build_export(job.db_id, data_dir, db_root, tmp, run_dir, label=label), job)
            else:  # a job of an older jobs.json: the calls of before
                import_run(run_dir, db_root, data_dir / "abiss_demo_data.json", gui_dir)
                cached(job.db_id, lambda tmp: build_export(job.db_id, data_dir, db_root, tmp, run_dir), job)

    return on_finished
