"""Turn an uploaded database file into the layout ABISS reads: <out_root>/<db_id>/<db_id>.sqlite.

ABISS reads SQLite only (abiss, docs/guides/ADD_DATASET.md), so every other format is
converted here. The report says what the conversion had to guess, so that the GUI can show it
before the run starts.

A .zip may hold several databases (convert_any): a collection, as BIRD and Spider are. A database of an archive is a
SQLite file, a .sql dump, or a folder of CSV or XLSX tables (one folder, one database). A folder that holds a SQLite
file gives its SQLite files only: BIRD's database_description/ beside it is kept as its descriptions, Spider's
schema.sql is not a second database. One database in the archive: as before, under the visitor's name. Two or more:
each under its own file or folder name, in <out_root>/databases/<db>/<db>.sqlite.
"""

from __future__ import annotations

import csv
import datetime
import re
import shutil
import sqlite3
import tempfile
import time
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SQLITE_MAGIC = b"SQLite format 3\x00"


class ConversionError(Exception):
    """The upload cannot become a SQLite database; the message is shown to the visitor."""


@dataclass
class InferredKey:
    table: str
    column: str
    kind: str  # "primary" or "foreign"
    references: tuple[str, str] | None = None  # (table, column) for a foreign key


@dataclass
class ConversionReport:
    source_format: str
    db_path: Path
    inferred_keys: list[InferredKey] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def convert_upload(src: Path, out_root: Path, db_id: str, limits: "Limits | None" = None) -> ConversionReport:
    """One database of any format. limits: the upload's (Limits; the gateway's --max-upload-mb raises them); a .sql dump
    runs under its byte and time budget, a .zip under all of them (convert_any)."""
    src = Path(src)
    target_dir = Path(out_root) / db_id
    target = target_dir / f"{db_id}.sqlite"
    suffix = src.suffix.lower()
    if suffix in (".sqlite", ".db", ".sqlite3"):
        _require_sqlite(src)
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        return ConversionReport("sqlite", target)
    if suffix == ".csv":
        report = ConversionReport("csv", target)
        _write_tables([_read_csv(src)], target, report)
        return report
    if suffix == ".sql":
        report = ConversionReport("sql", target)
        _load_sql(src, target, report, _Budget(limits))
        return report
    if suffix == ".xlsx":
        report = ConversionReport("xlsx", target)
        _write_tables(_read_xlsx(src), target, report)
        return report
    if suffix == ".zip":
        report = convert_any(src, out_root, db_id, limits=limits)
        if isinstance(report, CollectionReport):
            raise ConversionError(f"{src.name} holds {len(report.databases)} databases: upload it as a collection")
        return report
    raise ConversionError(f"Unsupported format '{suffix}': use .sqlite, .db, .sql, .csv, .xlsx or .zip")


@dataclass
class RawTable:
    """A table read from a format without a schema (CSV, a spreadsheet sheet)."""

    name: str
    header: list[str]
    rows: list[list[object]]  # None for an empty cell


def _read_csv(path: Path) -> RawTable:
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                raise ConversionError(f"{path.name} is empty") from None
            rows = [[cell if cell != "" else None for cell in row] for row in reader if row]
    except UnicodeDecodeError:
        raise ConversionError(f"{path.name} is not UTF-8 text: save the CSV as UTF-8 and upload it again") from None
    return RawTable(_identifier(path.stem), [_identifier(h) for h in header], rows)


def _read_xlsx(path: Path) -> list[RawTable]:
    """One table per non-empty sheet; the first row is the header. Formulas give their cached value."""
    from openpyxl import load_workbook

    try:
        wb = load_workbook(path, read_only=True, data_only=True)
    except Exception as e:  # openpyxl raises several types for a broken file
        raise ConversionError(f"{path.name} is not a readable .xlsx file ({e.__class__.__name__})") from None
    tables = []
    try:
        for ws in wb.worksheets:
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            rows = [r for r in rows if any(c not in (None, "") for c in r)]
            if not rows:
                continue
            header = rows[0]
            keep = [i for i, h in enumerate(header) if h not in (None, "")]
            body = [[_xlsx_cell(r[i] if i < len(r) else None) for i in keep] for r in rows[1:]]
            tables.append(RawTable(_identifier(ws.title), [_identifier(str(header[i])) for i in keep], body))
    finally:
        wb.close()
    if not tables:
        raise ConversionError(f"{path.name} has no sheet with data")
    return tables


def _xlsx_cell(value: object) -> object:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, datetime.datetime):
        return value.date().isoformat() if value.time() == datetime.time() else value.isoformat(sep=" ")
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    return value


def _identifier(name: str) -> str:
    """A column or table name that needs no quoting tricks: letters, digits and underscores."""
    cleaned = re.sub(r"\W+", "_", name.strip()).strip("_")
    if not cleaned:
        raise ConversionError(f"'{name}' cannot be used as a table or column name")
    return cleaned if not cleaned[0].isdigit() else f"_{cleaned}"


_INT = re.compile(r"[+-]?(0|[1-9]\d*)")


def _column_type(values: list[object]) -> str:
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, int) and not isinstance(v, bool) or isinstance(v, str) and _INT.fullmatch(v) for v in present):
        return "INTEGER"
    if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) or isinstance(v, str) and _is_float(v) for v in present):
        return "REAL"
    return "TEXT"


def _is_float(text: str) -> bool:
    if _INT.fullmatch(text):
        return True
    try:
        float(text)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[+-]?\d*\.\d+([eE][+-]?\d+)?|[+-]?\d+\.\d*([eE][+-]?\d+)?", text))


def _cast(value: object, sql_type: str) -> object:
    if value is None:
        return None
    if sql_type == "INTEGER":
        return int(value)
    if sql_type == "REAL":
        return float(value)
    return value if isinstance(value, str) else str(value)


def _primary_key(table: RawTable, types: list[str]) -> str | None:
    """The first column named like the table's key whose values are unique and never empty."""
    singular = table.name[:-1] if table.name.endswith("s") else table.name
    candidates = ["id", f"{table.name}_id", f"{singular}_id"]
    # The first column is the key by convention when it is an id (device_deployments.deployment_id).
    if table.header and table.header[0].endswith("_id"):
        candidates.append(table.header[0])
    for name in candidates:
        if name not in table.header:
            continue
        i = table.header.index(name)
        values = [row[i] if i < len(row) else None for row in table.rows]
        if types[i] in ("INTEGER", "TEXT") and None not in values and len(set(values)) == len(values):
            return name
    return None


@dataclass
class _Plan:
    table: RawTable
    types: list[str]
    values: list[list[object]]  # cast values, one list per column
    pk: str | None
    fks: dict[str, tuple[str, str]] = field(default_factory=dict)  # column -> (table, column)


def _plan(table: RawTable) -> _Plan:
    width = len(table.header)
    raw = [[row[i] if i < len(row) else None for row in table.rows] for i in range(width)]
    types = [_column_type(values) for values in raw]
    cast = [[_cast(v, t) for v in values] for values, t in zip(raw, types)]
    return _Plan(table, types, cast, _primary_key(table, types))


def _singular(name: str) -> str:
    return name[:-1] if name.endswith("s") else name


def _foreign_keys(plans: list[_Plan]) -> None:
    """A column references another table's key when its name ends with that key's name
    (start_station_id -> stations.station_id, or member_id -> members.id) and every value has a parent."""
    for child in plans:
        for i, column in enumerate(child.table.header):
            if column == child.pk or not column.endswith("_id"):
                continue
            present = {v for v in child.values[i] if v is not None}
            if not present:
                continue
            for parent in plans:
                if parent is child or parent.pk is None:
                    continue
                key = parent.pk if parent.pk != "id" else f"{_singular(parent.table.name)}_id"
                if not (column == key or column.endswith(f"_{key}")):
                    continue
                parent_values = set(parent.values[parent.table.header.index(parent.pk)])
                if present <= parent_values:
                    child.fks[column] = (parent.table.name, parent.pk)
                    break


def _write_tables(raw_tables: list[RawTable], target: Path, report: ConversionReport) -> None:
    names = [t.name for t in raw_tables]
    if len(set(names)) != len(names):
        raise ConversionError(f"Two tables would have the same name: {sorted(names)}")
    plans = [_plan(t) for t in raw_tables]
    _foreign_keys(plans)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    con = sqlite3.connect(target)
    try:
        for plan in plans:
            header = plan.table.header
            defs = [f'"{name}" {t}' + (" PRIMARY KEY" if name == plan.pk else "") for name, t in zip(header, plan.types)]
            defs += [f'FOREIGN KEY ("{c}") REFERENCES "{p}" ("{pc}")' for c, (p, pc) in plan.fks.items()]
            con.execute(f'CREATE TABLE "{plan.table.name}" ({", ".join(defs)})')
            con.executemany(
                f'INSERT INTO "{plan.table.name}" VALUES ({", ".join("?" * len(header))})',
                zip(*plan.values) if header else [],
            )
            if plan.pk is not None:
                report.inferred_keys.append(InferredKey(plan.table.name, plan.pk, "primary"))
            for c, ref in plan.fks.items():
                report.inferred_keys.append(InferredKey(plan.table.name, c, "foreign", ref))
        con.commit()
    finally:
        con.close()


DESCRIPTION_DIR = "database_description"
# Booth uploads are small databases; this also stops an archive that unpacks to gigabytes.
MAX_UNPACKED_BYTES = 200 * 2**20
# The entries an archive may hold: generous (BIRD's dev set is about 100 files, Spider's whole release about 400), and
# a 1 MB zip of thousands of empty entries cannot keep the laptop busy
MAX_ZIP_ENTRIES = 10_000


@dataclass
class Limits:
    """The limits of one upload; None: the module's default, read at the call (the gateway's --max-upload-mb raises
    them for a local run). unpacked_bytes: the archive once unpacked; db_bytes: every database of the upload together;
    deadline_s: the whole conversion of an upload (every database of an archive together; a lone .sql dump has it
    too); entries: the files of an archive.

    The time budget interrupts a .sql dump only (its guard stops SQLite at the deadline). A SQLite copy, a CSV or an
    XLSX conversion is checked when it ends, before the next database starts: its own time is bounded by the
    unpacked-size and entry caps, not by the deadline."""

    unpacked_bytes: int | None = None
    db_bytes: int | None = None
    deadline_s: float | None = None
    entries: int | None = None


class _Budget:
    """What is left of an upload's bytes and time, spent by each database in turn: a .sql dump is stopped at the
    deadline and at the bytes left; any other database is charged when its conversion ends (spend)."""

    def __init__(self, limits: Limits | None = None):
        limits = limits or Limits()
        self.db_bytes = MAX_DB_BYTES if limits.db_bytes is None else limits.db_bytes
        self.deadline_s = SQL_DEADLINE_S if limits.deadline_s is None else limits.deadline_s
        self.deadline = time.monotonic() + self.deadline_s
        self.bytes_left = self.db_bytes

    def spend(self, db: Path) -> None:
        self.bytes_left -= db.stat().st_size
        if self.bytes_left < 0:
            raise ConversionError(f"The databases of the archive take more than {self.db_bytes // 2**20} MiB together: "
                                  "upload fewer or smaller databases")
        if time.monotonic() > self.deadline:
            raise ConversionError(f"The archive takes longer than {self.deadline_s:g} s to convert: upload fewer or "
                                  "smaller databases")


def _extract_zip(src: Path, dest: Path, limits: Limits | None = None) -> Path:
    limits = limits or Limits()
    unpacked = MAX_UNPACKED_BYTES if limits.unpacked_bytes is None else limits.unpacked_bytes
    entries = MAX_ZIP_ENTRIES if limits.entries is None else limits.entries
    try:
        archive = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise ConversionError(f"{src.name} is not a valid .zip archive") from None
    with archive:
        if len(archive.infolist()) > entries:
            raise ConversionError(f"The archive holds more than {entries} files: upload fewer databases at a time")
        if sum(info.file_size for info in archive.infolist()) > unpacked:
            raise ConversionError(f"The archive is too large once unpacked (limit {unpacked // 2**20} MiB)")
        for info in archive.infolist():
            parts = Path(info.filename).parts
            if info.filename.startswith(("/", "\\")) or ".." in parts or (parts and ":" in parts[0]):
                raise ConversionError(f"The archive holds an unsafe path: {info.filename}")
        archive.extractall(dest)
    return dest


SQLITE_SUFFIXES = (".sqlite", ".db", ".sqlite3")
DATA_SUFFIXES = (*SQLITE_SUFFIXES, ".sql", ".csv", ".xlsx")
# The folder of the databases of a collection upload, under its out_root
COLLECTION_DIR = "databases"
# server.NAME_RE: the name of a database, as the visitor's name is
_DB_NAME = re.compile(r"[a-z][a-z0-9_]{1,40}")


@dataclass
class CollectionReport:
    """A .zip of several databases: (name, report) of each, by name; warnings about the archive as a whole."""

    databases: list[tuple[str, ConversionReport]]
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Unit:
    """One database of an archive: a SQLite file, a .sql dump, or a folder of CSV or XLSX tables."""

    kind: str  # "sqlite", "sql", "csv" or "xlsx"
    folder: Path
    files: list[Path]
    raw_name: str  # the file stem or the folder name (the archive's own text)
    descriptions: list[Path] = field(default_factory=list)


def database_name(raw: str) -> str:
    """The name of a database of a collection, from its file or folder name: the GUI's nameFromFile (api.ts) — accents
    dropped, lowercase, any other character run to '_', a leading digit prefixed with "db_", at most 41 characters."""
    text = "".join(c for c in unicodedata.normalize("NFKD", raw or "") if not unicodedata.combining(c))
    name = re.sub(r"_{2,}", "_", re.sub(r"[^a-z0-9_]+", "_", re.sub(r"\s+", "_", text.strip().lower()))).strip("_")
    if name[:1].isdigit():
        name = f"db_{name}"
    name = name[:41].rstrip("_")
    if not _DB_NAME.fullmatch(name):
        raise ConversionError(f"'{raw}' cannot be the name of a database: rename it with 2 to 41 letters, digits or "
                              "underscores, starting with a letter")
    return name


def _units(root: Path) -> tuple[list[_Unit], list[Path], list[str]]:
    """The databases of an extracted archive, the description files, and one warning naming what is left out.

    If the archive holds any SQLite file, its databases are exactly its SQLite files (BIRD: dev.sql, dev.json beside
    dev_databases/ are not databases; Spider: schema.sql, dev_gold.sql, tables.json are not either). Else each .sql
    dump is a database. Else (CSV, or XLSX without CSV): a collection only when two or more sibling folders hold tables
    and nothing above them does, one folder one database; otherwise one database of all the tables, as before the
    collections. Linear in the files."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and not _ignored(p, root))
    descriptions = [p for p in files if DESCRIPTION_DIR in p.relative_to(root).parts[:-1]]
    is_desc = set(descriptions)
    rest = [p for p in files if p not in is_desc]
    by_kind: dict[str, list[Path]] = {}
    for p in rest:
        by_kind.setdefault(p.suffix.lower(), []).append(p)
    sqlite = sorted(p for suffix in SQLITE_SUFFIXES for p in by_kind.get(suffix, []))
    if sqlite:
        units = [_Unit("sqlite", p.parent, [p], p.stem) for p in sqlite]
    elif by_kind.get(".sql"):
        units = [_Unit("sql", p.parent, [p], p.stem) for p in by_kind[".sql"]]
    else:
        kind = ".csv" if by_kind.get(".csv") else ".xlsx"
        tables = by_kind.get(kind, [])
        folders: dict[Path, list[Path]] = {}
        for p in tables:
            folders.setdefault(p.parent, []).append(p)
        parents = {f.parent for f in folders}
        # sibling folders (one parent), none of them below another, no table above them
        if len(folders) >= 2 and len(parents) == 1 and not (parents & set(folders)):
            units = [_Unit(kind[1:], f, group, f.name) for f, group in sorted(folders.items())]
        else:
            units = [_Unit(kind[1:], root, tables, root.name)] if tables else []
    used = {p for u in units for p in u.files}
    left = [p.relative_to(root).as_posix() for p in rest if p not in used]
    warnings = []
    if left and units:
        shown = ", ".join(left[:12]) + (f" and {len(left) - 12} more" if len(left) > 12 else "")
        what = {"sqlite": "its SQLite files", "sql": "its .sql dumps"}.get(units[0].kind, "its tables")
        warnings.append(f"Not read (the archive is read for {what} only): {shown}")
    return units, descriptions, warnings


def convert_any(src: Path, out_root: Path, name: str, *, max_databases: int | None = None,
                limits: Limits | None = None) -> ConversionReport | CollectionReport:
    """An upload of any format. A .zip with one database (or a file that is not a .zip) gives the ConversionReport of
    <out_root>/<name>/<name>.sqlite, as convert_upload; a .zip with several gives a CollectionReport, each database in
    <out_root>/databases/<db>/<db>.sqlite. max_databases: the most databases an archive may hold (None: no limit),
    counted before anything is converted. limits: the upload's (Limits); the databases of an archive share its byte
    and time budget. Every database must convert, else the whole upload is refused with one line that names it."""
    src = Path(src)
    if src.suffix.lower() != ".zip":
        return convert_upload(src, out_root, name, limits)
    with tempfile.TemporaryDirectory() as tmp:
        root = _extract_zip(src, Path(tmp), limits)
        units, descriptions, warnings = _units(root)
        if not units:
            raise ConversionError("The archive holds no .sqlite, .db, .sql, .csv or .xlsx file")
        budget = _Budget(limits)
        if len(units) == 1:
            report = _convert_unit(units[0], Path(out_root) / name / f"{name}.sqlite", descriptions, budget)
            report.warnings.extend(w for w in warnings if w not in report.warnings)
            return report
        return _convert_collection(root, units, descriptions, warnings, Path(out_root) / COLLECTION_DIR, max_databases,
                                   budget)


def _convert_collection(root: Path, units: list[_Unit], descriptions: list[Path], warnings: list[str], out: Path,
                        max_databases: int | None, budget: _Budget) -> CollectionReport:
    if max_databases is not None and len(units) > max_databases:
        raise ConversionError(f"The archive holds {len(units)} databases; an upload holds at most {max_databases}: "
                              "split it into several uploads")
    where = lambda u: (u.files[0] if u.kind in ("sqlite", "sql") else u.folder).relative_to(root).as_posix()  # noqa: E731
    named: dict[str, _Unit] = {}
    for u in units:
        try:
            db = database_name(u.raw_name)
        except ConversionError as exc:
            raise ConversionError(f"Database '{where(u)}': {exc}") from None
        if db in named:
            raise ConversionError(f"Two databases of the archive are named '{db}' ({where(named[db])} and {where(u)}): "
                                  "rename one")
        named[db] = u
    owners: dict[Path, list[_Unit]] = {}
    for u in units:
        owners.setdefault(u.folder, []).append(u)
    for d in sorted({p.parent for p in descriptions}):
        mine = owners.get(d.parent, [])
        if len(mine) == 1:
            mine[0].descriptions += [p for p in descriptions if p.parent == d]
        else:
            warnings.append(f"{d.relative_to(root).as_posix()} belongs to no single database: not read")
    reports = []
    try:
        for db, u in sorted(named.items()):
            try:
                report = _convert_unit(u, out / db / f"{db}.sqlite", u.descriptions, budget)
            except ConversionError as exc:
                raise ConversionError(f"Database '{db}' cannot be converted: {exc}") from None
            budget.spend(report.db_path)
            reports.append((db, report))
    except ConversionError:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return CollectionReport(reports, warnings)


def _convert_unit(unit: _Unit, target: Path, descriptions: list[Path], budget: _Budget | None = None) -> ConversionReport:
    if unit.kind == "sqlite":
        _require_sqlite(unit.files[0])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(unit.files[0], target)
        report = ConversionReport("sqlite", target)
    elif unit.kind == "sql":
        report = ConversionReport("sql", target)
        _load_sql(unit.files[0], target, report, budget)
    elif unit.kind == "csv":
        report = ConversionReport("csv", target)
        _write_tables([_read_csv(p) for p in sorted(unit.files)], target, report)
    else:
        report = ConversionReport("xlsx", target)
        _write_tables([t for p in sorted(unit.files) for t in _read_xlsx(p)], target, report)
    if descriptions:
        out = target.parent / DESCRIPTION_DIR
        out.mkdir(exist_ok=True)
        for p in descriptions:
            shutil.copyfile(p, out / p.name)
    return report


def _ignored(path: Path, root: Path) -> bool:
    rel = path.relative_to(root).parts
    return any(part.startswith(".") or part == "__MACOSX" for part in rel)


# A .sql upload is run, statement by statement, on the booth laptop: only what a dump needs, inside the new database
# (no ATTACH, which reads or creates other files, nor VACUUM INTO, which ATTACHes its target; no view nor trigger,
# whose body would run unchecked whenever the database is read later, and which ABISS never reads), for at most
# SQL_DEADLINE_S seconds in all and up to MAX_DB_BYTES of database.
SQL_DEADLINE_S = 30.0
MAX_DB_BYTES = 512 * 2**20
MAX_VALUE_BYTES = 100 * 2**20
# PRAGMAs that dumps write (sqlite3 .dump starts with PRAGMA foreign_keys=OFF) and that touch nothing outside the file
SAFE_PRAGMAS = {"foreign_keys", "defer_foreign_keys"}
# Authorizer actions that a dump needs, on the main database only (the db_name argument of the callback)
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_DROP_VIEW,
    sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE, sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
    sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_REINDEX,
}
_ACTION_NAMES = {sqlite3.SQLITE_ATTACH: "ATTACH", sqlite3.SQLITE_DETACH: "DETACH", sqlite3.SQLITE_PRAGMA: "PRAGMA",
                 sqlite3.SQLITE_CREATE_TRIGGER: "CREATE TRIGGER", sqlite3.SQLITE_CREATE_VIEW: "CREATE VIEW",
                 sqlite3.SQLITE_CREATE_VTABLE: "CREATE VIRTUAL TABLE",
                 sqlite3.SQLITE_CREATE_TEMP_TABLE: "CREATE TEMP TABLE", sqlite3.SQLITE_ANALYZE: "ANALYZE"}


class _Guard:
    """The limits of one .sql upload, over every connection that runs it (the SQLite try and the translations)."""

    def __init__(self, name: str, budget: "_Budget | None" = None):
        """budget: the upload's (an archive's databases share its deadline and what is left of its bytes)."""
        self.name = name
        self.deadline_s = budget.deadline_s if budget else SQL_DEADLINE_S
        self.deadline = budget.deadline if budget else time.monotonic() + SQL_DEADLINE_S
        self.max_bytes = budget.bytes_left if budget else MAX_DB_BYTES
        self.denied: str | None = None
        self.timed_out = False

    def connect(self, target: Path) -> sqlite3.Connection:
        con = sqlite3.connect(target)
        con.execute(f"PRAGMA max_page_count = {max(1, self.max_bytes // con.execute('PRAGMA page_size').fetchone()[0])}")
        con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        # one string or blob (printf, zeroblob) may not take gigabytes of the laptop's memory
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        con.set_authorizer(self._authorize)
        con.set_progress_handler(self._progress, 10_000)
        return con

    def _authorize(self, action, arg1, arg2, db_name, _trigger):
        if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in SAFE_PRAGMAS and db_name in (None, "main"):
            return sqlite3.SQLITE_OK
        if action in _ALLOWED_ACTIONS and db_name in (None, "main"):
            return sqlite3.SQLITE_OK
        if self.denied is None:
            what = _ACTION_NAMES.get(action, f"statement {action}")
            self.denied = f"{what} {arg1}" if action == sqlite3.SQLITE_PRAGMA and arg1 else what
        return sqlite3.SQLITE_DENY

    def _progress(self) -> int:
        if time.monotonic() > self.deadline:
            self.timed_out = True
            return 1
        return 0

    def check(self, error: sqlite3.Error | None = None) -> None:
        """Raise the visitor's one line when the upload broke a limit (error: what SQLite raised, if anything)."""
        if self.denied in ("CREATE VIEW", "CREATE TRIGGER"):
            raise ConversionError(f"{self.name} runs {self.denied}, which is not allowed in an upload: the benchmark reads "
                                  "tables only, remove the views and triggers from the dump")
        if self.denied:
            raise ConversionError(f"{self.name} runs {self.denied}, which is not allowed in an upload")
        if self.timed_out:
            raise ConversionError(f"{self.name} takes longer than {self.deadline_s:g} s to load: upload a smaller dump")
        code = _error_code(error)
        if code == "SQLITE_FULL":  # max_page_count
            raise ConversionError(f"{self.name} makes a database larger than {self.max_bytes // 2**20} MiB")
        if code == "SQLITE_TOOBIG":  # SQLITE_LIMIT_LENGTH
            raise ConversionError(f"{self.name} holds a value larger than {MAX_VALUE_BYTES // 2**20} MiB")


# SQLite's own messages of the two size limits, for an error without its code: the whole message, never a word of it
# (a table "fullness" or a column "full_name" appears in other errors)
_LIMIT_MESSAGES = {"database or disk is full": "SQLITE_FULL", "string or blob too big": "SQLITE_TOOBIG"}


def _error_code(error: sqlite3.Error | None) -> str | None:
    """The SQLite error code of an error (sqlite_errorname, Python 3.11+), else that of SQLite's message of a limit."""
    if error is None:
        return None
    name = getattr(error, "sqlite_errorname", None)
    if name:
        return name
    return _LIMIT_MESSAGES.get(str(error).strip().lower())


def _load_sql(path: Path, target: Path, report: ConversionReport, budget: "_Budget | None" = None) -> None:
    """Run a SQL dump into a new SQLite file. A dump in SQLite's own dialect runs as is; otherwise
    each CREATE and INSERT is translated with sqlglot (MySQL, then PostgreSQL) and the rest is skipped.
    Every connection runs under one _Guard: a statement out of the allow-list, the deadline or the size cap
    refuses the upload at once (never a fallback to the next dialect)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    target.parent.mkdir(parents=True, exist_ok=True)
    guard = _Guard(path.name, budget)
    try:
        if _try_script(text, target, guard):
            report.warnings.clear()
        else:
            best: list[str] | None = None
            for dialect in ("mysql", "postgres"):
                warnings = _translate(text, dialect, target, guard)
                if warnings is not None and (best is None or len(warnings) < len(best)):
                    best, best_dialect = warnings, dialect
            if best is None:
                raise ConversionError(f"{path.name} could not be read as SQLite, MySQL or PostgreSQL SQL")
            _translate(text, best_dialect, target, guard)
            report.warnings.extend(best)
    except ConversionError:
        target.unlink(missing_ok=True)
        raise
    con = sqlite3.connect(target)
    try:
        n = con.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
    finally:
        con.close()
    if n == 0:
        raise ConversionError(f"{path.name} creates no table")


def _try_script(text: str, target: Path, guard: _Guard) -> bool:
    if target.exists():
        target.unlink()
    con = guard.connect(target)
    try:
        con.executescript(text)
        con.commit()
        return True
    except sqlite3.Error as e:
        guard.check(e)
        return False
    finally:
        con.close()


def _translate(text: str, dialect: str, target: Path, guard: _Guard) -> list[str] | None:
    """Warnings for the statements that were skipped, or None if the dialect does not parse at all."""
    import logging

    import sqlglot
    from sqlglot import exp

    # sqlglot logs every statement it cannot parse; the skipped ones go in the report instead.
    logging.getLogger("sqlglot").setLevel(logging.ERROR)

    try:
        statements = sqlglot.parse(text, read=dialect, error_level=sqlglot.ErrorLevel.IGNORE)
    except sqlglot.errors.SqlglotError:
        return None
    if target.exists():
        target.unlink()
    warnings: list[str] = []
    con = guard.connect(target)
    try:
        created = 0
        for stmt in statements:
            if time.monotonic() > guard.deadline:
                guard.timed_out = True
                guard.check()
            if stmt is None:
                continue
            snippet = " ".join(stmt.sql(dialect=dialect).split())[:80]
            if not isinstance(stmt, (exp.Create, exp.Insert)):
                warnings.append(f"skipped: {snippet}")
                continue
            # SQLite ignores type parameters, but AUTOINCREMENT needs exactly INTEGER PRIMARY KEY,
            # so INTEGER(11) from a MySQL dump would fail.
            for data_type in stmt.find_all(exp.DataType):
                data_type.set("expressions", [])
            # AUTOINCREMENT means nothing on a read-only copy and would add sqlite_sequence to
            # the schema that the models see.
            for constraint in list(stmt.find_all(exp.AutoIncrementColumnConstraint)):
                (constraint.parent if isinstance(constraint.parent, exp.ColumnConstraint) else constraint).pop()
            # public.stations of a PostgreSQL dump is the table stations of the one database
            for table in stmt.find_all(exp.Table):
                table.set("db", None)
                table.set("catalog", None)
            try:
                con.execute(stmt.sql(dialect="sqlite"))
                created += isinstance(stmt, exp.Create)
            except sqlite3.Error as e:
                guard.check(e)
                warnings.append(f"skipped ({e}): {snippet}")
        con.commit()
    finally:
        con.close()
    return warnings if created else None


def _require_sqlite(path: Path) -> None:
    with open(path, "rb") as f:
        if f.read(len(SQLITE_MAGIC)) != SQLITE_MAGIC:
            raise ConversionError(f"{path.name} is not a SQLite database")


# --- keys chosen by the visitor (CSV and Excel, whose keys the conversion inferred) -----------------------------------

def rekey(db_path: Path, tables: dict) -> list[tuple]:
    """Rebuild tables of a converted database with the keys the visitor chose: tables maps a table name to
    {"primary_key": column or None, "foreign_keys": {column: {"table": t, "column": c}}}. The keys must hold (ConversionError
    otherwise, the database unchanged): a primary key has unique values and no empty one; a foreign key references the
    primary key of another table (as it is after this change), and each of its values is a value of that key. Tables not
    named keep their keys. Returns the keys now declared in the named tables, as (table, column, kind, (table, column) or
    None)."""
    con = sqlite3.connect(db_path)
    try:
        q = lambda n: '"' + n.replace('"', '""') + '"'  # noqa: E731
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        info = {t: con.execute(f"PRAGMA table_info({q(t)})").fetchall() for t in names}
        pks = {t: next((c[1] for c in info[t] if c[5]), None) for t in names}
        if not isinstance(tables, dict) or not tables:
            raise ConversionError("No table to change")
        plan: dict[str, tuple[str | None, dict]] = {}
        for t, spec in tables.items():
            if t not in info:
                raise ConversionError(f"No table {t!r}")
            if not isinstance(spec, dict):
                raise ConversionError(f"The keys of {t!r} are not readable")
            pk = spec.get("primary_key")
            fks = spec.get("foreign_keys") or {}
            cols = [c[1] for c in info[t]]
            if pk is not None and pk not in cols:
                raise ConversionError(f"{t!r} has no column {pk!r}")
            if not isinstance(fks, dict) or any(c not in cols for c in fks):
                raise ConversionError(f"A foreign key of {t!r} names a column it does not have")
            plan[t] = (pk, {c: (r.get("table"), r.get("column")) for c, r in fks.items() if isinstance(r, dict)})
            pks[t] = pk
        for t, (pk, fks) in plan.items():
            if pk is not None:
                n, distinct, empty = con.execute(
                    f"SELECT COUNT(*), COUNT(DISTINCT {q(pk)}), SUM({q(pk)} IS NULL) FROM {q(t)}").fetchone()
                if empty or n != distinct:
                    raise ConversionError(f"{t}.{pk} cannot be the primary key: its values are not unique, or some are empty")
            for c, (rt, rc) in fks.items():
                if c == pk:
                    raise ConversionError(f"{t}.{c} is the primary key of {t}: it cannot also reference another table")
                if rt not in info or rt == t or rc is None or rc != pks.get(rt):
                    raise ConversionError(f"{t}.{c} must reference the primary key of another table")
                missing = con.execute(
                    f"SELECT COUNT(*) FROM {q(t)} WHERE {q(c)} IS NOT NULL AND {q(c)} NOT IN (SELECT {q(rc)} FROM {q(rt)})"
                ).fetchone()[0]
                if missing:
                    raise ConversionError(f"{t}.{c} cannot reference {rt}.{rc}: {missing} of its values are not in {rt}")
        done = []
        con.execute("BEGIN")
        for t, (pk, fks) in plan.items():
            defs = [f'{q(c[1])} {c[2]}' + (" PRIMARY KEY" if c[1] == pk else "") for c in info[t]]
            defs += [f'FOREIGN KEY ({q(c)}) REFERENCES {q(rt)} ({q(rc)})' for c, (rt, rc) in fks.items()]
            tmp = f"{t}__rekey"
            con.execute(f"CREATE TABLE {q(tmp)} ({', '.join(defs)})")
            con.execute(f"INSERT INTO {q(tmp)} SELECT * FROM {q(t)}")
            con.execute(f"DROP TABLE {q(t)}")
            con.execute(f"ALTER TABLE {q(tmp)} RENAME TO {q(t)}")
            if pk is not None:
                done.append((t, pk, "primary", None))
            done += [(t, c, "foreign", (rt, rc)) for c, (rt, rc) in fks.items()]
        con.commit()
        return done
    except sqlite3.Error as exc:
        con.rollback()
        raise ConversionError(f"The keys could not be changed: {exc}") from None
    finally:
        con.close()
