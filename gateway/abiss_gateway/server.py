"""HTTP API of the gateway: uploads, settings, jobs, exports, and the static GUI and data.

Every API response is JSON; errors are {"error": message} with a status code. The app owns a
JobManager; a background thread (started with the app, when poll_interval is set) calls
manager.tick() every poll_interval seconds, and at once when a job is queued (submit, retry); it
never dies of an exception.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hmac
import json
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import urlsplit

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import convert
from .convert import COLLECTION_DIR, CollectionReport, ConversionError, ConversionReport, Limits, convert_any, rekey
from .export import build_collection_export, build_export
from .importer import DATA_LOCK, UPLOADED
from .jobs import (CATEGORIES, COLLECTION_SEP, DIFFICULTIES, KINDS, N_SAMPLES_RANGE, PAPER, STYLES, Council, RunSettings,
                   SettingsError, bench_dir, candidate_count, check_id, live_model_error, member_id, question_count)
from .jobs import council as council_profile
from .manager import ACTIVE, TERMINAL, Job, JobManager, Phase
from .pod import BridgeError, Pod

log = logging.getLogger("abiss_gateway")

NAME_RE = re.compile(r"[a-z][a-z0-9_]{1,40}")
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_SCRIPT_CHARS = 200_000
# The operator's token (gateway --operator prints it at start); the GUI sends it in this header
TOKEN_HEADER = "X-Operator-Token"
TOKEN_ERROR = "The operator token is missing or wrong (the gateway printed it at start)"
# The Host names the gateway answers by default (DNS rebinding: another name that resolves to 127.0.0.1 is refused)
DEFAULT_HOSTS = ("127.0.0.1", "localhost")
# What a visitor (no operator token) may queue: a run of any size (the presenter watches the booth), one queued or running
# job per database, at most MAX_QUEUED jobs waiting. A visitor's upload that never got a job goes after UPLOAD_TTL_S
# (a reload or a closed tab leaves one behind; the GUI also removes it on pagehide), the operator's after
# OPERATOR_UPLOAD_TTL_S; swept at start and every SWEEP_EVERY_S
MAX_QUEUED = 3
UPLOAD_TTL_S = 15 * 60
OPERATOR_UPLOAD_TTL_S = 2 * 3600
SWEEP_EVERY_S = 120
# What a visitor may upload: at most MAX_PENDING_UPLOADS visitors' uploads without a job at once (converting ones
# count; the operator's do not). When they are all taken, the oldest one past EVICT_AFTER_S makes room (removed). Those
# uploads and the conversions in progress take at most MAX_UPLOAD_STORAGE bytes. Any upload is refused while the disk
# has less than MIN_FREE_DISK free.
MAX_PENDING_UPLOADS = 3
EVICT_AFTER_S = 10 * 60
MAX_UPLOAD_STORAGE = 2**30
MIN_FREE_DISK = 2 * 2**30
# A visitor's .zip holds at most this many databases (gateway --max-upload-databases, at least 1; the operator has no
# limit); the candidate cap counts the run of every database of the collection
MAX_UPLOAD_DATABASES = 5
# Names an upload may never take, in any case: the importer treats Uploaded as the collection of the single uploads
# (apply.ts isUpload, case-insensitive), and the datasets of the paper results as collections of their own
RESERVED_NAMES = {"uploaded"}


def upload_limits(max_upload_mb: int | None) -> Limits:
    """The limits of the conversion for --max-upload-mb N (None: the defaults of convert): the archive unpacks to at
    most N MiB, its databases take at most max(512 MiB, 3 N MiB) together and convert within max(30 s, 30 s x N/200)."""
    if max_upload_mb is None:
        return Limits()
    return Limits(unpacked_bytes=max_upload_mb * 2**20, db_bytes=max(convert.MAX_DB_BYTES, 3 * max_upload_mb * 2**20),
                  deadline_s=max(convert.SQL_DEADLINE_S, convert.SQL_DEADLINE_S * max_upload_mb / 200))
# In an upload folder: the upload is the operator's (written at the reservation, kept in meta.json as "operator")
OPERATOR_MARK = ".operator"


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def log_finished(job: Job, run_dir: Path) -> None:
    log.info("job %s finished, run folder %s (no importer is plugged in)", job.id, run_dir)


def clean_label(raw: str) -> str:
    """The name as the visitor typed it, shown on screen: accents dropped, spaces to '_', its case kept ("DataHealth DBs"
    -> "DataHealth_DBs"); raise ValueError with a message for the visitor. Its lowercase is the id (clean_name)."""
    # Drop only combining marks (accents); any other non-ASCII character makes the name invalid
    text = "".join(c for c in unicodedata.normalize("NFKD", raw or "") if not unicodedata.combining(c))
    label = re.sub(r"\s+", "_", text.strip())
    if not re.fullmatch(r"[A-Za-z0-9_]*", label) or not NAME_RE.fullmatch(label.lower()):
        raise ValueError(
            "Invalid database name: use 2 to 41 characters, start with a letter, and keep to letters, "
            "digits, spaces and underscores (accents are dropped, other characters are not allowed)")
    return label


def clean_name(raw: str) -> str:
    """The id of an upload: its label lowercased. Paths, job folders, the keys of the data, the names of the downloads,
    and every check of a name taken use it (the laptop's disk does not tell DataHealth_DBs from datahealth_dbs)."""
    return clean_label(raw).lower()


def job_json(job: Job, *, script: bool = True) -> dict:
    """script False: run.sh left out (an empty string, so that the GUI's schema still reads the job)."""
    d = {**dataclasses.asdict(job), "phase": job.phase.value}
    if not script:
        d["script"] = ""
    return d


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _same_origin(origin: str, scheme: str, host: str) -> bool:
    """Whether the Origin is the scheme, host and port that the request came to (its Host header): a page served on
    another port of the same host is another site. A default port may be written or left out."""
    try:
        o, h = urlsplit(origin), urlsplit(f"//{host}")
        o_port, h_port = o.port, h.port
    except ValueError:  # a port that is not a number
        return False
    if o.scheme not in _DEFAULT_PORTS or scheme not in _DEFAULT_PORTS or not o.hostname:
        return False
    return (o.scheme == scheme and o.hostname == h.hostname
            and (o_port or _DEFAULT_PORTS[o.scheme]) == (h_port or _DEFAULT_PORTS[scheme]))


class OriginCheck:
    """An unsafe request (POST, DELETE, ...) that names an Origin must come from a page of the gateway itself: an
    allowed host, and the scheme, host and port that the request came to, so that a page of another site in the same
    browser, also one on another port of localhost, cannot drive the gateway (CSRF). The Host header is the browser's
    (a page cannot set it); behind the GUI's dev server (vite proxies /api and keeps its own Host) the page and the
    request agree too. A request without Origin (curl) passes."""

    def __init__(self, app, allowed_hosts: Sequence[str]):
        self.app = app
        self.allowed = set(allowed_hosts)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            headers = {k: v.decode("latin-1") for k, v in scope["headers"] if k in (b"origin", b"host")}
            origin = headers.get(b"origin")
            if origin is not None:
                server = scope.get("server") or ("", None)
                host = headers.get(b"host") or (f"{server[0]}:{server[1]}" if server[1] else str(server[0]))
                if (urlsplit(origin).hostname or "") not in self.allowed or \
                        not _same_origin(origin, scope.get("scheme", "http"), host):
                    await _error("Requests from another site are refused", 403)(scope, receive, send)
                    return
        await self.app(scope, receive, send)


def _settings_from(raw: object, single_model: bool = False, council: Council = PAPER) -> RunSettings:
    """The settings of a request over the mini run; single_model: the live mode (its mini run has one model); council:
    the gateway's council profile (its models)."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise SettingsError("settings must be an object")
    fields = {f.name for f in dataclasses.fields(RunSettings)}
    unknown = set(raw) - fields
    if unknown:
        raise SettingsError(f"Unknown settings: {', '.join(sorted(unknown))}")
    d = dataclasses.asdict(RunSettings.mini_run(single_model, council))
    for k, v in raw.items():
        if k in ("n_samples", "seed"):
            if not isinstance(v, int) or isinstance(v, bool):
                raise SettingsError(f"{k} must be an integer")
            d[k] = v
        else:
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise SettingsError(f"{k} must be a list of strings")
            d[k] = tuple(v)
    s = RunSettings(**d)
    s.validate(single_model=single_model, council=council)
    return s


def _tables_summary(db: Path, report_keys: set[tuple]) -> list[dict]:
    """Tables of the converted SQLite: columns, row counts, keys (declared; inferred flag from the report)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        q = lambda n: '"' + n.replace('"', '""') + '"'
        out = []
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        for t in names:
            info = con.execute(f"PRAGMA table_info({q(t)})").fetchall()
            keys = []
            for _cid, col, _type, _nn, _dflt, pk in info:
                if pk:
                    keys.append({"column": col, "kind": "primary", "references": None,
                                 "inferred": (t, col, "primary", None) in report_keys})
            for fk in con.execute(f"PRAGMA foreign_key_list({q(t)})").fetchall():
                col, rt, rc = fk[3], fk[2], fk[4]
                keys.append({"column": col, "kind": "foreign", "references": {"table": rt, "column": rc},
                             "inferred": (t, col, "foreign", (rt, rc)) in report_keys})
            out.append({"name": t,
                        "columns": [{"name": c[1], "type": c[2]} for c in info],
                        "rows": con.execute(f"SELECT COUNT(*) FROM {q(t)}").fetchone()[0],
                        "keys": keys})
        return out
    finally:
        con.close()


def is_collection(demo: dict, name: str) -> bool:
    """An uploaded collection of the demo data (a .zip of several databases), not Uploaded nor a replayed run."""
    return name != UPLOADED and any(c.get("id") == name and c.get("status") == "upload" for c in demo.get("collections", []))


def remove_from_data(data_dir: Path, db_id: str) -> None:
    """Take an uploaded database out of the demo data: its detail files, its database entry and index rows, the count of
    the Uploaded collection. An uploaded collection (db_id its name) goes whole: its databases, rows, detail files and
    entry. A database that was never imported leaves the file as it is. Under DATA_LOCK (the importer rewrites the same
    files)."""
    with DATA_LOCK:
        shutil.rmtree(data_dir / "questions" / UPLOADED / db_id, ignore_errors=True)
        data_file = data_dir / "abiss_demo_data.json"
        if not data_file.is_file():
            return
        demo = json.loads(data_file.read_text(encoding="utf-8"))
        if is_collection(demo, db_id):
            shutil.rmtree(data_dir / "questions" / db_id, ignore_errors=True)
            demo["databases"] = [d for d in demo.get("databases", []) if d.get("dataset") != db_id]
            demo["question_index"] = [q for q in demo.get("question_index", []) if q.get("collection") != db_id]
            demo["collections"] = [c for c in demo.get("collections", []) if c.get("id") != db_id]
            tmp = data_file.with_name(data_file.name + ".tmp")
            tmp.write_text(json.dumps(demo, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, data_file)
            return
        if not any(d.get("id") == db_id for d in demo.get("databases", [])) and \
                not any(q.get("db_id") == db_id for q in demo.get("question_index", [])):
            return  # never imported (an upload the dialog did not start): the file is not rewritten
        demo["databases"] = [d for d in demo.get("databases", []) if d.get("id") != db_id]
        demo["question_index"] = [q for q in demo.get("question_index", []) if q.get("db_id") != db_id]
        for c in demo.get("collections", []):
            if c.get("id") == UPLOADED:
                c["n_databases"] = sum(1 for d in demo["databases"] if d.get("dataset") == UPLOADED)
        tmp = data_file.with_name(data_file.name + ".tmp")
        tmp.write_text(json.dumps(demo, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, data_file)


def _report_keys(report: ConversionReport) -> set[tuple]:
    return {(k.table, k.column, k.kind, tuple(k.references) if k.references else None) for k in report.inferred_keys}


FORM_OVERHEAD = 1024 * 1024


class _TooBig(Exception):
    pass


class Uploads:
    """state/uploads/<upload_id>/: source file, <db>/<db>.sqlite and meta.json."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)
        for f in root.glob("*/.reserved"):  # a conversion that a restart interrupted
            shutil.rmtree(f.parent, ignore_errors=True)

    def metas(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()):
            f = d / "meta.json"
            if f.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    out.append(json.loads(f.read_text(encoding="utf-8")))
        return out

    def by_db(self, db_id: str) -> dict | None:
        return next((m for m in self.metas() if m["db_id"] == db_id), None)

    def reserved(self, db_id: str) -> bool:
        """A name taken by an upload that is still converting (its .reserved file holds the name)."""
        return any(f.read_text() == db_id for f in self.root.glob("*/.reserved"))

    def by_id(self, upload_id: str) -> dict | None:
        if not re.fullmatch(r"[0-9a-f]{12}", upload_id or ""):
            return None
        f = self.root / upload_id / "meta.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None

    def sqlite_dir(self, meta: dict) -> Path:
        """<db>.sqlite of the upload; for a collection, the folder of its <db>/<db>.sqlite."""
        if meta.get("collection"):
            return self.root / meta["upload_id"] / COLLECTION_DIR
        return self.root / meta["upload_id"] / meta["db_id"]


def databases_of(meta: dict) -> list[str] | None:
    """The names of the databases of a collection upload; None for an upload of one database."""
    return [d["db_id"] for d in meta["databases"]] if meta.get("collection") else None


def export_names(meta: dict) -> list[str]:
    """The cached downloads of an upload (<name>.zip): its own, and one per database of a collection."""
    return [meta["db_id"], *(member_id(meta["db_id"], db) for db in databases_of(meta) or [])]


def create_app(*, data_dir: Path, gui_dist: Path, state_dir: Path, pod: Pod, operator: bool = False,
               on_finished: Callable[[Job, Path], None] | None = None,
               on_benchmark: Callable[[Job, Path], None] | None = None, resident: bool = False,
               on_partial: Callable[[Job, Path], None] | None = None, two_awake: bool = False,
               extra_system: bool = False, poll_interval: float | None = 10.0, db_roots: Sequence[Path] = (),
               council_server: bool = False, operator_token: str | None = None,
               allowed_hosts: Sequence[str] = DEFAULT_HOSTS, max_pending_uploads: int = MAX_PENDING_UPLOADS,
               max_upload_storage: int = MAX_UPLOAD_STORAGE, min_free_disk: int = MIN_FREE_DISK,
               max_upload_databases: int = MAX_UPLOAD_DATABASES, max_upload_mb: int | None = None,
               council: str = PAPER.name, tensor_parallel: int | None = None) -> Starlette:
    """db_roots: folders holding <db>/<db>.sqlite for the demo's own databases (BIRD, Spider), so that
    their downloads include the database; the first folder that has a database is used.

    council_server: the live mode, a one-model council behind the resident vLLM server of the pod (exactly one
    model per job; /api/health and /api/settings say council_server: true).

    extra_system: a job may add the smaller systems of EXTRA_SYSTEMS to its benchmark (RunSettings.extra_systems; at the
    booth, a visitor's choice); /api/settings lists them in extra_systems. Without it a job naming one is refused.

    council: the council profile of the jobs (jobs.COUNCILS: "paper", the default, or "light"), tensor_parallel the
    tensor parallel size of their engines in place of the profile's (gateway --council, --tensor-parallel).
    /api/settings offers the profile's models, and its smaller systems (the light council has none). SettingsError for
    an unknown profile, and for a profile without live models in the live mode.

    operator: run.sh may be edited, but only by a request with the operator token (header X-Operator-Token):
    operator_token, or a random one (app.state.operator_token). Such a request is also exempt from the visitor's limits
    and may remove a database whose benchmark is finished. allowed_hosts: the Host names that are served.
    max_pending_uploads, max_upload_storage: what a visitor may upload (uploads without a job, their bytes);
    min_free_disk: the disk space that every upload leaves free. max_upload_databases: the databases a visitor's .zip
    may hold (at least 1; the operator has none). max_upload_mb: the size of an upload, and through it the conversion's
    limits (upload_limits); None: MAX_UPLOAD_BYTES and the defaults of convert (a local run of big datasets raises it)."""
    if max_upload_databases < 1:
        raise ValueError("max_upload_databases must be at least 1")
    profile = council_profile(council, tensor_parallel)
    if council_server and not profile.live_models:
        raise SettingsError(live_model_error(profile))
    limits = upload_limits(max_upload_mb)

    def upload_bytes() -> int:
        return max_upload_mb * 2**20 if max_upload_mb else MAX_UPLOAD_BYTES
    data_dir, gui_dist, state_dir = Path(data_dir), Path(gui_dist), Path(state_dir)
    db_roots = [Path(r) for r in db_roots]
    if operator and not operator_token:
        operator_token = secrets.token_urlsafe(24)
    if not operator:
        operator_token = None
    manager = JobManager(pod, state_dir, on_finished or log_finished, council_server=council_server,
                         on_benchmark=on_benchmark, resident=resident, on_partial=on_partial, two_awake=two_awake,
                         on_dropped=lambda job: remove_from_data(data_dir, job.db_id), council=profile)
    def settings_of(raw: object) -> RunSettings:
        s = _settings_from(raw, council_server, profile)
        if s.extra_systems and (not extra_system or on_benchmark is None):
            raise SettingsError("This gateway evaluates no smaller system (gateway --extra-system)")
        return s
    # Set when a job is queued: the poll thread ticks at once, so a lone job does not wait a whole interval in the queue
    wake = threading.Event()
    uploads = Uploads(state_dir / "uploads")
    data_file = data_dir / "abiss_demo_data.json"
    # The cached downloads of the demo databases were built with the db_roots of an earlier start
    uploaded = {n for m in uploads.metas() for n in export_names(m)}
    for cached in (state_dir / "exports").glob("*.zip"):
        if cached.stem not in uploaded:
            cached.unlink(missing_ok=True)

    def demo_ids() -> set[str] | None:
        """The names an upload may not take: the ids of the demo databases and of its collections; None when the data
        JSON cannot be read."""
        try:
            demo = json.loads(data_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.error("cannot read %s", data_file, exc_info=True)
            return None
        ablation = (demo.get("paper_results") or {}).get("ablation") or {}
        return {d["id"] for d in demo.get("databases", []) if isinstance(d, dict) and "id" in d} | \
            {c["id"] for c in demo.get("collections", []) if isinstance(c, dict) and isinstance(c.get("id"), str)} | \
            {k for k in ablation if isinstance(k, str)} | RESERVED_NAMES

    def demo_databases() -> set[str]:
        """The ids of the databases of the demo data alone (not its collections); empty when it cannot be read."""
        try:
            demo = json.loads(data_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        return {d["id"] for d in demo.get("databases", []) if isinstance(d, dict) and "id" in d}

    def is_operator(request: Request) -> bool:
        """The request carries the operator token of a gateway started with --operator."""
        given = request.headers.get(TOKEN_HEADER, "")
        return bool(operator_token) and hmac.compare_digest(given.encode(), operator_token.encode())

    def operator_refusal(request: Request, without_flag: str) -> JSONResponse | None:
        """None for the operator; else a 403 (without_flag when the gateway runs without --operator)."""
        if not operator:
            return _error(without_flag, 403)
        return None if is_operator(request) else _error(TOKEN_ERROR, 403)

    def imported(db_id: str) -> bool:
        """Its run is imported: a database (or, for a collection, a collection) of the demo data (a name an upload may
        take only by its import)."""
        return db_id in (demo_ids() or set())

    def age_of(meta: dict, now: float) -> float | None:
        """Seconds since the upload was converted (meta.json written), None if it is gone."""
        try:
            return now - (uploads.root / meta["upload_id"] / "meta.json").stat().st_mtime
        except OSError:
            return None

    def jobless(ids: set[str] | None = None) -> list[dict]:
        """Under uploads.lock: the uploads that never got a job and are not in the demo data (ids: the demo's ids)."""
        with_job = {j.db_id for j in manager.jobs()}
        ids = (demo_ids() or set()) if ids is None else ids
        return [m for m in uploads.metas() if m["db_id"] not in with_job and m["db_id"] not in ids]

    def drop_exports(meta: dict) -> None:
        for name in export_names(meta):
            (state_dir / "exports" / f"{name}.zip").unlink(missing_ok=True)

    def drop_upload(meta: dict) -> None:
        shutil.rmtree(uploads.root / meta["upload_id"], ignore_errors=True)
        drop_exports(meta)

    def sweep_uploads(now: float | None = None) -> list[str]:
        """Remove the uploads without a job (and not in the demo data) older than UPLOAD_TTL_S, OPERATOR_UPLOAD_TTL_S
        for the operator's; their names."""
        now = time.time() if now is None else now
        with uploads.lock:
            gone = []
            for meta in jobless():
                age = age_of(meta, now)
                if age is None or age < (OPERATOR_UPLOAD_TTL_S if meta.get("operator") else UPLOAD_TTL_S):
                    continue
                drop_upload(meta)
                gone.append(meta["db_id"])
        if gone:
            log.info("removed uploads without a job past their time: %s", ", ".join(gone))
        return gone

    async def body_json(request: Request) -> dict:
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise HTTPException(415, "The request body must be JSON (Content-Type: application/json)")
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "The request body must be JSON")
        if not isinstance(body, dict):
            raise HTTPException(400, "The request body must be a JSON object")
        return body

    def upload_of(body: dict) -> dict:
        meta = uploads.by_id(str(body.get("upload_id", "")))
        if meta is None:
            raise HTTPException(404, "Unknown upload")
        return meta

    # --- endpoints ---------------------------------------------------------------------

    async def health(request: Request):
        try:
            ok = await run_in_threadpool(pod.alive)
        except Exception:
            ok = False
        return JSONResponse({"pod": "ok" if ok else "unreachable", "operator": operator, "council_server": council_server,
                             "resident": manager.resident, "operator_ok": is_operator(request)})

    async def settings(request: Request):
        return JSONResponse({
            "council_server": council_server,
            "defaults": dataclasses.asdict(RunSettings.mini_run(council_server, profile)),
            "models": list(profile.live_models if council_server else profile.models), "categories": list(CATEGORIES),
            "styles": list(STYLES), "difficulties": list(DIFFICULTIES),
            "category_kinds": dict(KINDS), "n_samples_range": list(N_SAMPLES_RANGE),
            "max_upload_mb": upload_bytes() // 2**20,
            "extra_systems": list(profile.extra_systems) if extra_system and on_benchmark is not None and not council_server
            else []})

    def visitors_converting() -> list[Path]:
        """The folders of the visitors' conversions in progress."""
        return [f.parent for f in uploads.root.glob("*/.reserved") if not (f.parent / OPERATOR_MARK).exists()]

    def folder_bytes(folder: Path) -> int:
        total = 0
        for f in folder.rglob("*"):
            with contextlib.suppress(OSError):
                if f.is_file():
                    total += f.stat().st_size
        return total

    def storage_used(ids: set[str] | None = None) -> int:
        """Under uploads.lock: the bytes of the visitors' uploads without a job and of their conversions in progress
        (a database with a job or a finished benchmark no longer counts)."""
        folders = [uploads.root / m["upload_id"] for m in jobless(ids) if not m.get("operator")]
        return sum(folder_bytes(f) for f in folders + visitors_converting())

    def storage_refusal() -> JSONResponse:
        return _error(f"The uploads waiting for a run are limited to {max_upload_storage // 2**20} MB in all and this "
                      "one would go past it: upload a smaller database, or try again in a few minutes", 413)

    def disk_refusal(needed: int) -> JSONResponse | None:
        """Any upload, the operator's too: refused while the disk would keep less than min_free_disk free."""
        try:
            free = shutil.disk_usage(uploads.root).free
        except OSError:
            return None
        if free - needed < min_free_disk:
            return _error(f"The booth's disk is nearly full (less than {min_free_disk // 2**30} GB free): ask the "
                          "operator to free some space", 507)
        return None

    def visitor_upload_refusal(ids: set[str], declared: int) -> JSONResponse | None:
        """Under uploads.lock: a visitor's limits on uploads (count without a job, storage), or None. All the slots
        taken: the oldest visitor's upload past EVICT_AFTER_S is removed to make room."""
        now = time.time()
        waiting = sorted(((age_of(m, now) or 0.0, m) for m in jobless(ids) if not m.get("operator")),
                         key=lambda t: -t[0])
        pending = len(waiting) + len(visitors_converting())
        while pending >= max_pending_uploads and waiting and waiting[0][0] >= EVICT_AFTER_S:
            age, meta = waiting.pop(0)
            drop_upload(meta)
            pending -= 1
            log.info("upload %s (%d s without a run) removed to make room for a new one", meta["db_id"], age)
        if pending >= max_pending_uploads:
            wait_s = EVICT_AFTER_S - waiting[0][0] if waiting else 60
            return _error(f"There are already {pending} uploads waiting for a run: try again in about "
                          f"{max(1, math.ceil(wait_s / 60))} min", 429)
        if storage_used(ids) + declared > max_upload_storage:
            return storage_refusal()
        return None

    def _reserve(db_id: str, upload_id: str, visitor: bool = False,
                 declared: int = 0) -> tuple[Path | None, JSONResponse | None]:
        """Check the name (and a visitor's limits) and reserve it, atomically (runs in the threadpool, never across an
        await). declared: the size of the request body."""
        with uploads.lock:
            ids = demo_ids()
            if ids is None:
                return None, _error("The demo data cannot be read, so the name cannot be checked; "
                                    "uploads are unavailable", 503)
            if db_id in {i.lower() for i in ids}:
                return None, _error(f"The name '{db_id}' is already used by a database of the demo")
            if uploads.by_db(db_id) or uploads.reserved(db_id):
                return None, _error(f"The name '{db_id}' is already used by an upload; choose another name")
            refusal = disk_refusal(declared) or (visitor_upload_refusal(ids, declared) if visitor else None)
            if refusal is not None:
                return None, refusal
            folder = uploads.root / upload_id
            folder.mkdir()
            if not visitor:
                (folder / OPERATOR_MARK).touch()
            (folder / ".reserved").write_text(db_id)
            return folder, None

    async def post_upload(request: Request):
        # The size is capped before anything is parsed (Content-Length) and while the body streams
        cap = upload_bytes()
        too_big = _error(f"The upload is larger than {cap // 2**20} MB", 413)
        try:
            declared = int(request.headers.get("content-length", cap))
            if declared > cap + FORM_OVERHEAD:
                return too_big
        except ValueError:
            return _error("Invalid Content-Length")
        received = 0

        async def limited_receive():
            nonlocal received
            message = await request._receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > cap + FORM_OVERHEAD:
                    raise _TooBig()
            return message

        try:
            form = await Request(request.scope, limited_receive).form(max_files=1, max_fields=4)
        except _TooBig:
            return too_big
        except Exception as exc:
            log.info("bad upload form: %s", exc)
            return _error("The upload is not a valid form with one file")
        file = form.get("file")
        if file is None or not hasattr(file, "read"):
            return _error("Choose a file to upload")
        try:
            label = clean_label(str(form.get("name", "")))
        except ValueError as exc:
            return _error(str(exc))
        db_id = label.lower()
        upload_id = uuid.uuid4().hex[:12]
        visitor = not is_operator(request)
        folder, err = await run_in_threadpool(_reserve, db_id, upload_id, visitor, declared)
        if err is not None:
            return err
        return await _convert(file, folder, upload_id, db_id, visitor, label)

    async def _convert(file, folder: Path, upload_id: str, db_id: str, visitor: bool = False, label: str | None = None):
        suffix = Path(file.filename or "").suffix.lower()
        src = folder / f"source{suffix}"
        try:
            size = 0
            with open(src, "wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > upload_bytes():
                        raise ConversionError(f"The file is larger than {upload_bytes() // 2**20} MB")
                    out.write(chunk)
            limit = max_upload_databases if visitor else None
            report = await run_in_threadpool(lambda: convert_any(src, folder, db_id, max_databases=limit, limits=limits))
            # the converted database may be far larger than its source
            refusal = await run_in_threadpool(after_conversion, visitor)
            if refusal is not None:
                shutil.rmtree(folder, ignore_errors=True)
                return refusal
            if isinstance(report, CollectionReport):
                dbs = [{"db_id": name, "source_format": r.source_format, "warnings": list(r.warnings),
                        "tables": await run_in_threadpool(_tables_summary, r.db_path, _report_keys(r))}
                       for name, r in report.databases]
            else:
                tables = await run_in_threadpool(_tables_summary, report.db_path, _report_keys(report))
        except ConversionError as exc:
            shutil.rmtree(folder, ignore_errors=True)
            return _error(str(exc))
        except Exception as exc:
            shutil.rmtree(folder, ignore_errors=True)
            log.exception("upload conversion failed")  # details stay in the log: they may hold server paths
            return _error("The file could not be converted")
        if isinstance(report, CollectionReport):
            # a collection: db_id is its name, each database has its own schema
            meta = {"upload_id": upload_id, "db_id": db_id, "collection": True, "source_format": "collection",
                    "tables": [], "databases": dbs, "warnings": list(report.warnings), "operator": not visitor}
        else:
            meta = {"upload_id": upload_id, "db_id": db_id, "source_format": report.source_format,
                    "tables": tables, "warnings": list(report.warnings), "operator": not visitor}
        # the name as typed, shown on screen (an upload of before it has none: the id is shown)
        meta["label"] = label or db_id
        tmp = folder / "meta.json.tmp"
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, folder / "meta.json")
        (folder / ".reserved").unlink(missing_ok=True)
        return JSONResponse(meta)

    def after_conversion(visitor: bool) -> JSONResponse | None:
        """The disk, and a visitor's storage cap, once the database is converted (it may be far larger than its source)."""
        with uploads.lock:
            return disk_refusal(0) or (storage_refusal() if visitor and storage_used() > max_upload_storage else None)

    def _keys(body: dict) -> JSONResponse:
        """The keys of an uploaded CSV or Excel database, as the visitor confirmed or corrected them: the tables are rebuilt
        with them (convert.rekey checks that they hold) before any run; the schema answered marks them "chosen"."""
        with uploads.lock:
            try:
                meta = upload_of(body)
            except KeyError:
                return _error("Unknown upload", 404)
            if any(j.db_id == meta["db_id"] and j.phase not in (Phase.FAILED, Phase.CANCELLED) for j in manager.jobs()):
                return _error("The keys can be changed only before the run starts", 409)
            db = body.get("db")
            if meta.get("collection"):
                entry = next((d for d in meta["databases"] if d["db_id"] == db), None)
                if entry is None:
                    return _error("Unknown database of the collection", 404)
                path = uploads.sqlite_dir(meta) / db / f"{db}.sqlite"
            else:
                entry = meta
                path = uploads.sqlite_dir(meta) / f"{meta['db_id']}.sqlite"
            if entry.get("source_format") not in ("csv", "xlsx"):
                return _error("Only the keys of CSV and Excel files are inferred, and can be changed", 400)
            tables = body.get("tables")
            try:
                chosen = rekey(path, tables if isinstance(tables, dict) else {})
            except ConversionError as exc:
                return _error(str(exc))
            # the keys still inferred: those of the tables not changed now (a key of a changed table is the visitor's)
            changed = set(tables)
            inferred = {(t["name"], k["column"], k["kind"], (k["references"]["table"], k["references"]["column"])
                         if k["references"] else None)
                        for t in entry["tables"] if t["name"] not in changed for k in t["keys"] if k.get("inferred")}
            mine = {(t, c, kind, ref) for t, c, kind, ref in chosen}
            mine |= {(t["name"], k["column"], k["kind"], (k["references"]["table"], k["references"]["column"])
                      if k["references"] else None)
                     for t in entry["tables"] if t["name"] not in changed for k in t["keys"] if k.get("chosen")}
            fresh = _tables_summary(path, inferred)
            for t in fresh:
                for k in t["keys"]:
                    ref = (k["references"]["table"], k["references"]["column"]) if k["references"] else None
                    if (t["name"], k["column"], k["kind"], ref) in mine:
                        k["chosen"] = True
            entry["tables"] = fresh
            folder = uploads.root / meta["upload_id"]
            tmp = folder / "meta.json.tmp"
            tmp.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp, folder / "meta.json")
            return JSONResponse(meta)

    async def post_keys(request: Request):
        body = await body_json(request)
        return await run_in_threadpool(_keys, body)

    async def post_script(request: Request):
        body = await body_json(request)
        meta = upload_of(body)
        dbs = databases_of(meta)
        try:
            s = settings_of(body.get("settings"))
        except SettingsError as exc:
            return _error(str(exc))
        # A placeholder job id: run.sh finds its folder from its own location
        # candidates: what the Results tile will count (an ambiguous pair once); questions: both readings of each pair;
        # a collection: those of all its databases
        n = len(dbs or [1])
        return JSONResponse({"script": manager.generated_script("job", meta["db_id"], s, dbs),
                             "candidates": n * candidate_count(s), "questions": n * question_count(s)})

    class _Busy(Exception):
        """A visitor's limit on the queue (409)."""

    def visitor_queue_check(db_id: str) -> None:
        """Under uploads.lock: one queued or running job per database, at most MAX_QUEUED waiting."""
        jobs = manager.jobs()
        if any(j.db_id == db_id and (j.phase is Phase.QUEUED or j.phase in ACTIVE) for j in jobs):
            raise _Busy(f"A run of '{db_id}' is already queued or running")
        waiting = sum(j.phase is Phase.QUEUED for j in jobs)
        if waiting >= MAX_QUEUED:
            raise _Busy(f"The queue is full ({waiting} databases waiting): try again in a few minutes")

    def _submit(meta: dict, s: RunSettings, script: str | None, visitor: bool) -> Job:
        with uploads.lock:  # a delete cannot slip in between the check and the submit
            if uploads.by_id(meta["upload_id"]) is None:
                raise ValueError("The upload was removed")
            if visitor:
                visitor_queue_check(meta["db_id"])
            return manager.submit(meta["db_id"], uploads.sqlite_dir(meta), s, script, databases_of(meta),
                                  label=meta.get("label"))

    async def post_job(request: Request):
        body = await body_json(request)
        meta = upload_of(body)
        script = body.get("script")
        if script is not None:
            refusal = operator_refusal(request, "Editing run.sh is only possible in operator mode")
            if refusal is not None:
                return refusal
            if not isinstance(script, str) or not script.strip() or len(script) > MAX_SCRIPT_CHARS:
                return _error("script must be a non-empty string")
        visitor = not is_operator(request)
        try:
            s = settings_of(body.get("settings"))
            job = await run_in_threadpool(_submit, meta, s, script, visitor)
        except _Busy as exc:
            return _error(str(exc), 409)
        except (SettingsError, ValueError) as exc:
            return _error(str(exc))
        wake.set()
        return JSONResponse(job_json(job))

    async def get_jobs(request: Request):
        # M8: run.sh (maybe the operator's edit) only for the operator
        show = is_operator(request)
        return JSONResponse([job_json(j, script=show) for j in manager.jobs()])

    async def cancel_job(request: Request):
        job_id = request.path_params["job_id"]
        try:
            job = await run_in_threadpool(manager.cancel, job_id)  # may wait for a running tick
        except KeyError:
            return _error("Unknown job", 404)
        except ValueError as exc:
            return _error(str(exc), 409)
        except BridgeError as exc:
            return _error(f"The pod could not be reached: {exc}", 502)
        return JSONResponse(job_json(job, script=not job.edited or is_operator(request)))

    def _retry(job_id: str, request: Request) -> JSONResponse:
        dropped: list[str] = []
        response = _retry_locked(job_id, request, dropped)
        # the old job's pod copy goes too, outside the lock (I8: else no delete nor cleanup could ever find it)
        manager.remove_pod_copies(dropped)
        return response

    def _retry_locked(job_id: str, request: Request, dropped: list[str]) -> JSONResponse:
        """A failed or cancelled job again. One that failed after its generation finished (download, import) is imported
        again, the same job (200); any other runs again as a new job with the same database, settings and upload, and
        the old job is dropped (201)."""
        with uploads.lock:  # no delete or second retry in between
            try:
                job = manager.get(job_id)
            except KeyError:
                return _error("Unknown job", 404)
            if job.phase not in (Phase.FAILED, Phase.CANCELLED):
                return _error(f"Job {job_id} is {job.phase.value}: only a failed or cancelled job can be retried", 409)
            if manager.can_retry_benchmark(job):
                # its questions are in the demo: only the benchmark runs again (or is imported again), same job
                try:
                    again = manager.retry_benchmark(job.id)
                except ValueError as exc:
                    return _error(str(exc), 409)
                wake.set()
                return JSONResponse(job_json(again, script=not again.edited or is_operator(request)))
            if manager.can_retry_import(job):
                # its generation finished on the pod: download and import it again, same job (no new run on the GPUs)
                try:
                    again = manager.retry_import(job.id)
                except ValueError as exc:
                    return _error(str(exc), 409)
                wake.set()
                return JSONResponse(job_json(again, script=not again.edited or is_operator(request)))
            custom = manager.is_edited(job)
            if custom:
                refusal = operator_refusal(request, "This job ran an edited run.sh; retrying it is only possible in "
                                                    "operator mode")
                if refusal is not None:
                    return refusal
            meta = uploads.by_db(job.db_id)
            if meta is None:
                return _error("The upload of this database was removed", 404)
            try:
                s = settings_of(job.settings)
                if not is_operator(request):
                    # the job being retried is finished: the per-database check sees only others
                    visitor_queue_check(job.db_id)
                new = manager.submit(job.db_id, uploads.sqlite_dir(meta), s, job.script if custom else None,
                                     databases_of(meta), label=job.label or meta.get("label"))
            except _Busy as exc:
                return _error(str(exc), 409)
            except (SettingsError, ValueError) as exc:
                return _error(str(exc))
            with contextlib.suppress(KeyError, ValueError):
                manager.forget(job.id, remove_files=True)  # its staged database and run: the new job has its own
                dropped.append(job.id)
            wake.set()
            return JSONResponse(job_json(new), status_code=201)

    async def retry_job(request: Request):
        return await run_in_threadpool(_retry, request.path_params["job_id"], request)

    def _delete(db_id: str, request: Request) -> JSONResponse:
        removed: list[str] = []
        response = _delete_locked(db_id, request, removed)
        # outside the lock: the pod may be slow or away (I8: uploads leave the pod too)
        manager.remove_pod_copies(removed)
        return response

    def _delete_locked(db_id: str, request: Request, removed: list[str]) -> JSONResponse:
        with uploads.lock:  # whole critical section in one worker thread
            meta = uploads.by_db(db_id)
            if meta is None:
                return _error("Unknown uploaded database", 404)
            finished = imported(db_id) or any(j.db_id == db_id and (j.phase is Phase.READY or j.generation_imported)
                                              for j in manager.jobs())
            if finished and not is_operator(request):
                return _error(f"'{db_id}' has a finished benchmark: only the operator can remove it", 403)
            if any(j.db_id == db_id and (j.phase is Phase.QUEUED or j.phase in ACTIVE) for j in manager.jobs()):
                return _error("A job is queued or running on this database; cancel it first", 409)
            # its finished jobs go too, with their local copy of the database
            for j in manager.jobs():
                if j.db_id == db_id and j.phase in TERMINAL:
                    with contextlib.suppress(KeyError, ValueError):
                        manager.forget(j.id, remove_files=True)
                        removed.append(j.id)
            remove_from_data(data_dir, db_id)
            shutil.rmtree(uploads.root / meta["upload_id"], ignore_errors=True)
            drop_exports(meta)
            return JSONResponse({"deleted": db_id})

    async def delete_upload(request: Request):
        return await run_in_threadpool(_delete, request.path_params["db_id"], request)

    def ready_job(name: str):
        """The latest job of an upload (by its name) whose generation is imported (READY, or benchmarking since) and whose
        run was downloaded: its run folder is the native run."""
        for j in reversed(manager.jobs()):
            if j.db_id == name and (j.phase is Phase.READY or j.generation_imported) and \
                    (state_dir / "jobs" / j.id / "run").is_dir():
                return j
        return None

    def bench_of(job) -> Path | None:
        """The job's downloaded benchmark (bench<n>/ of its latest attempt) once its dialogues are imported, else None."""
        if job is None or job.phase is not Phase.READY or not job.bench_attempt:
            return None
        d = state_dir / "jobs" / job.id / bench_dir(job.bench_attempt)
        return d if (d / "results").is_dir() else None

    def member_of(db_id: str) -> tuple[dict, str] | None:
        """(the collection's upload, the database's own name) of <collection>.<db>, a database of an uploaded collection."""
        name, sep, db = db_id.partition(COLLECTION_SEP)
        meta = uploads.by_db(name) if sep else None
        if meta is None or db not in (databases_of(meta) or []):
            return None
        return meta, db

    async def export(request: Request):
        db_id = request.path_params["db_id"]
        try:
            check_id("db_id", db_id)
        except SettingsError:
            return _error("Unknown database", 404)
        meta = uploads.by_db(db_id)
        member = member_of(db_id) if meta is None else None
        # the databases of the demo and, for an uploaded collection, the collection: never BIRD, Spider or Uploaded (a
        # collection of the demo is not a database)
        names = demo_ids() or set()
        known = demo_databases() | ({db_id} & names if meta is not None and meta.get("collection") else set())
        if meta is None and member is None and db_id not in known:
            return _error("Unknown database", 404)
        # An upload is downloadable once a run of it is imported (it is then a database of the demo data): before
        # that, the zip would be the uploaded file itself, whatever it holds. Checked before the cache
        if (meta is not None or member is not None) and db_id not in known:
            return _error(f"'{db_id}' has no finished benchmark yet: its download is ready when its run is imported", 409)
        out = state_dir / "exports" / f"{db_id}.zip"
        # a zip built before the job's dialogues were imported (READY) is built again with them
        done = ready_job(db_id)
        stale = done is not None and done.phase is Phase.READY and done.finished is not None and \
            out.is_file() and out.stat().st_mtime < done.finished
        if not out.is_file() or stale or (data_file.is_file() and out.stat().st_mtime < data_file.stat().st_mtime):
            tmp = out.with_name(f"{db_id}.{uuid.uuid4().hex[:6]}.tmp")
            if meta is not None and meta.get("collection"):
                job = ready_job(db_id)
                native = state_dir / "jobs" / job.id / "run" if job else None
                build = lambda: build_collection_export(db_id, databases_of(meta), data_dir,  # noqa: E731
                                                        uploads.sqlite_dir(meta), tmp, native, label=meta.get("label"),
                                                        bench_dir=bench_of(job))
            elif member is not None:
                coll, db = member
                job = ready_job(coll["db_id"])
                native = state_dir / "jobs" / job.id / "run" if job else None
                build = lambda: build_export(db_id, data_dir, uploads.sqlite_dir(coll) / db, tmp, native,  # noqa: E731
                                             name=db, collection=coll["db_id"])
            else:
                if meta:
                    db_dir = uploads.sqlite_dir(meta)
                else:
                    db_dir = next((r for r in db_roots if (r / db_id / f"{db_id}.sqlite").is_file()), state_dir / "no-db")
                job = ready_job(db_id)
                native = state_dir / "jobs" / job.id / "run" if job else None
                label = meta.get("label") if meta else None
                build = lambda: build_export(db_id, data_dir, db_dir, tmp, native, label=label,  # noqa: E731
                                             bench_dir=bench_of(job))
            await run_in_threadpool(_locked, build)
            os.replace(tmp, out)
        return FileResponse(out, media_type="application/zip", filename=f"{db_id}_abiss_benchmark.zip")

    def _locked(build: Callable[[], object]) -> None:
        with DATA_LOCK:  # never halfway through an import's rewrite of the detail files
            build()

    async def stop_council_server(request: Request):
        """Operator only: stop the resident council server on the pod (its watchdog ends with it)."""
        refusal = operator_refusal(request, "Stopping the council server is only possible in operator mode")
        if refusal is not None:
            return refusal
        try:
            was_running = await run_in_threadpool(manager.stop_council_server)  # waits for a running tick
        except ValueError as exc:
            return _error(str(exc), 409)
        except BridgeError as exc:
            return _error(f"The pod could not be reached: {exc}", 502)
        return JSONResponse({"stopped": was_running})

    async def api_missing(request: Request):
        return _error("Not found", 404)

    async def gui(request: Request):
        rel = request.path_params.get("path", "")
        root = gui_dist.resolve()
        target = (root / rel).resolve()
        if rel and target.is_file() and target.is_relative_to(root):
            return FileResponse(target)
        index = root / "index.html"
        if index.is_file():
            return FileResponse(index)
        return Response("The GUI is not built", status_code=404)

    async def http_error(request: Request, exc: HTTPException):
        return _error(str(exc.detail), exc.status_code)

    # --- poll thread -------------------------------------------------------------------

    stop = threading.Event()

    def poll() -> None:
        last_sweep = time.time()
        while True:
            wake.wait(poll_interval)
            wake.clear()
            if stop.is_set():
                return
            try:
                manager.tick()
                if time.time() - last_sweep >= SWEEP_EVERY_S:
                    last_sweep = time.time()
                    sweep_uploads()
            except BaseException:  # the thread must never die
                log.exception("tick failed")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        thread = None
        if poll_interval:
            thread = threading.Thread(target=poll, name="abiss-poll", daemon=True)
            thread.start()
        try:
            yield
        finally:
            stop.set()
            wake.set()
            if thread:
                thread.join(timeout=2)

    routes = [
        Route("/api/health", health),
        Route("/api/settings", settings),
        Route("/api/uploads", post_upload, methods=["POST"]),
        Route("/api/uploads/{db_id}", delete_upload, methods=["DELETE"]),
        Route("/api/keys", post_keys, methods=["POST"]),
        Route("/api/script", post_script, methods=["POST"]),
        Route("/api/jobs", post_job, methods=["POST"]),
        Route("/api/jobs", get_jobs, methods=["GET"]),
        Route("/api/jobs/{job_id}/cancel", cancel_job, methods=["POST"]),
        Route("/api/jobs/{job_id}/retry", retry_job, methods=["POST"]),
        Route("/api/export/{db_id}.zip", export),
        Route("/api/council-server/stop", stop_council_server, methods=["POST"]),
        Route("/api/{rest:path}", api_missing),
        Mount("/data", app=StaticFiles(directory=data_dir, check_dir=False), name="data"),
        Route("/{path:path}", gui),
    ]
    middleware = [Middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts)),
                  Middleware(OriginCheck, allowed_hosts=list(allowed_hosts))]
    app = Starlette(routes=routes, lifespan=lifespan, exception_handlers={HTTPException: http_error},
                    middleware=middleware)
    app.state.manager = manager
    app.state.limits = limits
    app.state.state_dir = state_dir
    app.state.uploads = uploads
    app.state.operator_token = operator_token
    app.state.sweep_uploads = sweep_uploads
    sweep_uploads()
    return app
