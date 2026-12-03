import re
import sqlite3
import zipfile
from pathlib import Path

import pytest

from abiss_gateway.convert import ConversionError, InferredKey, convert_upload


def make_sqlite(path: Path) -> Path:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE stations (station_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE trips (trip_id INTEGER PRIMARY KEY,
                            start_station_id INTEGER REFERENCES stations(station_id));
        INSERT INTO stations VALUES (1, 'Duomo'), (2, 'Stazione');
        INSERT INTO trips VALUES (10, 1), (11, 2);
        """
    )
    con.commit()
    con.close()
    return path


def tables(db: Path) -> list[str]:
    con = sqlite3.connect(db)
    names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    con.close()
    return names


def test_sqlite_upload_lands_in_abiss_layout(tmp_path):
    src = make_sqlite(tmp_path / "upload.sqlite")
    report = convert_upload(src, tmp_path / "out", "toy")
    out = tmp_path / "out" / "toy" / "toy.sqlite"
    assert out.is_file()
    assert tables(out) == ["stations", "trips"]
    assert report.source_format == "sqlite"
    assert report.inferred_keys == []


def test_db_extension_is_read_as_sqlite(tmp_path):
    src = make_sqlite(tmp_path / "upload.db")
    report = convert_upload(src, tmp_path / "out", "toy")
    assert report.source_format == "sqlite"


def test_file_that_is_not_sqlite_is_refused(tmp_path):
    fake = tmp_path / "fake.sqlite"
    fake.write_text("not a database")
    with pytest.raises(ConversionError, match="not a SQLite"):
        convert_upload(fake, tmp_path / "out", "toy")


def test_unknown_extension_is_refused(tmp_path):
    other = tmp_path / "data.parquet"
    other.write_bytes(b"PAR1")
    with pytest.raises(ConversionError, match="format"):
        convert_upload(other, tmp_path / "out", "toy")


def columns(db: Path, table: str) -> dict[str, tuple[str, int, int]]:
    """name -> (declared type, notnull, pk position)"""
    con = sqlite3.connect(db)
    rows = con.execute(f'PRAGMA table_info("{table}")').fetchall()
    con.close()
    return {r[1]: (r[2], r[3], r[5]) for r in rows}


def test_csv_becomes_a_table_with_inferred_types(tmp_path):
    src = tmp_path / "stations.csv"
    src.write_text("station_id,name,capacity,lat\n1,Duomo,20,45.46\n2,Stazione,,45.48\n")
    report = convert_upload(src, tmp_path / "out", "toy")
    cols = columns(report.db_path, "stations")
    assert [c for c in cols] == ["station_id", "name", "capacity", "lat"]
    assert cols["station_id"][0] == "INTEGER"
    assert cols["name"][0] == "TEXT"
    assert cols["capacity"][0] == "INTEGER"
    assert cols["lat"][0] == "REAL"
    con = sqlite3.connect(report.db_path)
    assert con.execute("SELECT capacity FROM stations WHERE station_id = 2").fetchone() == (None,)
    assert con.execute("SELECT lat FROM stations WHERE station_id = 1").fetchone() == (45.46,)
    assert report.source_format == "csv"


def test_csv_primary_key_is_inferred_from_the_column_name(tmp_path):
    src = tmp_path / "stations.csv"
    src.write_text("station_id,name\n1,Duomo\n2,Stazione\n")
    report = convert_upload(src, tmp_path / "out", "toy")
    assert columns(report.db_path, "stations")["station_id"][2] == 1
    assert report.inferred_keys == [InferredKey("stations", "station_id", "primary")]


def test_id_column_with_duplicates_is_not_a_primary_key(tmp_path):
    src = tmp_path / "stations.csv"
    src.write_text("station_id,name\n1,Duomo\n1,Stazione\n")
    report = convert_upload(src, tmp_path / "out", "toy")
    assert columns(report.db_path, "stations")["station_id"][2] == 0
    assert report.inferred_keys == []


def test_leading_zeros_keep_the_column_as_text(tmp_path):
    src = tmp_path / "stations.csv"
    src.write_text("station_id,zip\n1,00123\n2,40121\n")
    report = convert_upload(src, tmp_path / "out", "toy")
    con = sqlite3.connect(report.db_path)
    assert con.execute("SELECT zip FROM stations WHERE station_id = 1").fetchone() == ("00123",)


def make_zip(path: Path, files: dict[str, str | bytes]) -> Path:
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return path


STATIONS = "station_id,name\n1,Duomo\n2,Stazione\n3,Porta\n"
TRIPS = "trip_id,start_station_id,end_station_id,minutes\n10,1,2,12\n11,2,3,30\n"


def foreign_keys(db: Path, table: str) -> set[tuple[str, str, str]]:
    """(column, parent table, parent column)"""
    con = sqlite3.connect(db)
    rows = con.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
    con.close()
    return {(r[3], r[2], r[4]) for r in rows}


def test_zip_of_csv_files_infers_foreign_keys_by_name_and_values(tmp_path):
    src = make_zip(tmp_path / "up.zip", {"stations.csv": STATIONS, "trips.csv": TRIPS})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert report.source_format == "csv"
    assert foreign_keys(report.db_path, "trips") == {
        ("start_station_id", "stations", "station_id"),
        ("end_station_id", "stations", "station_id"),
    }
    assert InferredKey("trips", "start_station_id", "foreign", ("stations", "station_id")) in report.inferred_keys
    con = sqlite3.connect(report.db_path)
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []


def test_no_foreign_key_when_a_value_has_no_parent(tmp_path):
    trips = "trip_id,start_station_id\n10,1\n11,99\n"
    src = make_zip(tmp_path / "up.zip", {"stations.csv": STATIONS, "trips.csv": trips})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert foreign_keys(report.db_path, "trips") == set()
    assert all(k.kind == "primary" for k in report.inferred_keys)


def test_description_csvs_in_a_zip_are_kept_not_loaded_as_tables(tmp_path):
    desc = "original_column_name,column_name,column_description,data_format,value_description\nname,name,station name,text,\n"
    src = make_zip(tmp_path / "up.zip", {"stations.csv": STATIONS, "database_description/stations.csv": desc})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert tables(report.db_path) == ["stations"]
    assert (tmp_path / "out" / "toy" / "database_description" / "stations.csv").read_text() == desc


def test_zip_with_a_sqlite_file_uses_it_as_is(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite")
    src = make_zip(tmp_path / "up.zip", {"mydb/mydb.sqlite": db.read_bytes()})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert report.source_format == "sqlite"
    assert tables(report.db_path) == ["stations", "trips"]


def test_zip_entry_outside_the_archive_is_refused(tmp_path):
    src = make_zip(tmp_path / "up.zip", {"../evil.csv": STATIONS})
    with pytest.raises(ConversionError, match="unsafe path"):
        convert_upload(src, tmp_path / "out", "toy")
    assert not (tmp_path / "evil.csv").exists()


def make_xlsx(path: Path) -> Path:
    import datetime

    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "stations"
    ws.append(["station_id", "name", "opened"])
    ws.append([1, "Duomo", datetime.date(2025, 3, 1)])
    ws.append([2, "Stazione", datetime.date(2025, 4, 15)])
    trips = wb.create_sheet("trips")
    trips.append(["trip_id", "start_station_id", "minutes"])
    trips.append([10, 1, 12.5])
    trips.append([11, 2, None])
    wb.save(path)
    return path


def test_xlsx_sheets_become_tables_with_keys(tmp_path):
    report = convert_upload(make_xlsx(tmp_path / "up.xlsx"), tmp_path / "out", "toy")
    assert report.source_format == "xlsx"
    assert tables(report.db_path) == ["stations", "trips"]
    assert foreign_keys(report.db_path, "trips") == {("start_station_id", "stations", "station_id")}
    assert columns(report.db_path, "trips")["minutes"][0] == "REAL"


def test_xlsx_dates_become_iso_text(tmp_path):
    report = convert_upload(make_xlsx(tmp_path / "up.xlsx"), tmp_path / "out", "toy")
    con = sqlite3.connect(report.db_path)
    assert con.execute("SELECT opened FROM stations WHERE station_id = 1").fetchone() == ("2025-03-01",)


def test_zip_with_an_xlsx_file_is_converted(tmp_path):
    xlsx = make_xlsx(tmp_path / "book.xlsx")
    src = make_zip(tmp_path / "up.zip", {"book.xlsx": xlsx.read_bytes()})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert report.source_format == "xlsx"
    assert tables(report.db_path) == ["stations", "trips"]


SQLITE_DUMP = """
BEGIN TRANSACTION;
CREATE TABLE stations (station_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE trips (trip_id INTEGER PRIMARY KEY,
                    start_station_id INTEGER REFERENCES stations(station_id));
INSERT INTO stations VALUES (1, 'Duomo'), (2, 'Stazione');
INSERT INTO trips VALUES (10, 1);
COMMIT;
"""

MYSQL_DUMP = """
SET NAMES utf8mb4;
DROP TABLE IF EXISTS `stations`;
CREATE TABLE `stations` (
  `station_id` int(11) NOT NULL AUTO_INCREMENT,
  `name` varchar(100) NOT NULL,
  PRIMARY KEY (`station_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
LOCK TABLES `stations` WRITE;
INSERT INTO `stations` VALUES (1,'Duomo'),(2,'Stazione');
UNLOCK TABLES;
CREATE TABLE `trips` (
  `trip_id` int(11) NOT NULL,
  `start_station_id` int(11) DEFAULT NULL,
  PRIMARY KEY (`trip_id`),
  CONSTRAINT `fk_start` FOREIGN KEY (`start_station_id`) REFERENCES `stations` (`station_id`)
) ENGINE=InnoDB;
INSERT INTO `trips` VALUES (10,1);
"""


def test_sqlite_dump_keeps_declared_keys(tmp_path):
    src = tmp_path / "dump.sql"
    src.write_text(SQLITE_DUMP)
    report = convert_upload(src, tmp_path / "out", "toy")
    assert report.source_format == "sql"
    assert report.inferred_keys == []
    assert foreign_keys(report.db_path, "trips") == {("start_station_id", "stations", "station_id")}


def test_mysql_dump_is_translated_and_keeps_its_keys(tmp_path):
    src = tmp_path / "dump.sql"
    src.write_text(MYSQL_DUMP)
    report = convert_upload(src, tmp_path / "out", "toy")
    assert tables(report.db_path) == ["stations", "trips"]
    assert foreign_keys(report.db_path, "trips") == {("start_station_id", "stations", "station_id")}
    assert columns(report.db_path, "stations")["station_id"][2] == 1
    con = sqlite3.connect(report.db_path)
    assert con.execute("SELECT name FROM stations ORDER BY station_id").fetchall() == [("Duomo",), ("Stazione",)]
    assert any("skipped" in w for w in report.warnings)


def test_zip_with_a_sql_dump_is_converted(tmp_path):
    src = make_zip(tmp_path / "up.zip", {"dump.sql": SQLITE_DUMP})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert report.source_format == "sql"
    assert tables(report.db_path) == ["stations", "trips"]


def test_sql_file_without_tables_is_refused(tmp_path):
    src = tmp_path / "dump.sql"
    src.write_text("SELECT 1;")
    with pytest.raises(ConversionError, match="no table"):
        convert_upload(src, tmp_path / "out", "toy")


def test_archive_larger_than_the_limit_once_unpacked_is_refused(tmp_path, monkeypatch):
    import abiss_gateway.convert as convert

    monkeypatch.setattr(convert, "MAX_UNPACKED_BYTES", 100)
    src = make_zip(tmp_path / "up.zip", {"stations.csv": STATIONS + "4,x\n" * 50})
    with pytest.raises(ConversionError, match="too large"):
        convert_upload(src, tmp_path / "out", "toy")


def test_first_id_column_is_the_key_even_when_not_named_after_the_table(tmp_path):
    deployments = "deployment_id,serial\n1,A\n2,B\n"
    tickets = "ticket_id,deployment_id\n10,1\n11,2\n"
    src = make_zip(tmp_path / "up.zip", {"device_deployments.csv": deployments, "support_tickets.csv": tickets})
    report = convert_upload(src, tmp_path / "out", "toy")
    assert columns(report.db_path, "device_deployments")["deployment_id"][2] == 1
    assert foreign_keys(report.db_path, "support_tickets") == {("deployment_id", "device_deployments", "deployment_id")}


# --- C1: a .sql upload runs only what a dump needs, inside the new database --------------------

TOY_EXPORTS = Path.home() / "abiss-live/toy_db/exports"


def _outside_files(root: Path) -> set[Path]:
    return {p for p in root.rglob("*") if p.is_file()}


def _dump_is_refused(tmp_path, text: str, match: str):
    victim = tmp_path / "victim" / "History"
    victim.parent.mkdir()
    make_sqlite(victim)
    src = tmp_path / "up" / "dump.sql"
    src.parent.mkdir()
    src.write_text(text.replace("VICTIM", str(victim)).replace("OUTSIDE", str(tmp_path / "victim")))
    before = _outside_files(tmp_path / "victim")
    with pytest.raises(ConversionError, match=match) as info:
        convert_upload(src, tmp_path / "out", "toy")
    assert "\n" not in str(info.value)
    # nothing was written outside the upload folder
    assert _outside_files(tmp_path / "victim") == before
    return info


def test_an_attach_dump_is_refused(tmp_path):
    _dump_is_refused(tmp_path, """
        ATTACH DATABASE 'VICTIM' AS v;
        CREATE TABLE stolen AS SELECT * FROM v.stations;
    """, "not allowed")


def test_an_attach_that_creates_a_file_outside_is_refused(tmp_path):
    _dump_is_refused(tmp_path, """
        CREATE TABLE t (id INTEGER);
        ATTACH DATABASE 'OUTSIDE/new.sqlite' AS n;
        CREATE TABLE n.x (a);
    """, "not allowed")


def test_a_vacuum_into_dump_is_refused(tmp_path):
    _dump_is_refused(tmp_path, """
        CREATE TABLE t (id INTEGER);
        INSERT INTO t VALUES (1);
        VACUUM INTO 'OUTSIDE/copy.sqlite';
    """, "not allowed")


def test_a_dangerous_pragma_is_refused_and_foreign_keys_is_allowed(tmp_path):
    _dump_is_refused(tmp_path, "PRAGMA writable_schema = ON;\nCREATE TABLE t (id INTEGER);\n", "not allowed")
    src = tmp_path / "ok.sql"
    src.write_text("PRAGMA foreign_keys=OFF;\n" + SQLITE_DUMP)
    assert tables(convert_upload(src, tmp_path / "out2", "toy").db_path) == ["stations", "trips"]


def test_a_runaway_recursive_query_hits_the_deadline(tmp_path, monkeypatch):
    import time
    import abiss_gateway.convert as convert
    monkeypatch.setattr(convert, "SQL_DEADLINE_S", 1.0)
    t0 = time.time()
    _dump_is_refused(tmp_path, """
        CREATE TABLE t (x INTEGER);
        INSERT INTO t WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT x FROM c;
    """, "longer than")
    assert time.time() - t0 < 10


def test_a_dump_that_grows_past_the_size_cap_is_refused(tmp_path, monkeypatch):
    import abiss_gateway.convert as convert
    monkeypatch.setattr(convert, "MAX_DB_BYTES", 1024 * 1024)
    _dump_is_refused(tmp_path, """
        CREATE TABLE t (x INTEGER, pad TEXT);
        INSERT INTO t WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 100000)
            SELECT x, hex(randomblob(100)) FROM c;
    """, "larger than")


def test_the_translated_path_is_guarded_too(tmp_path, monkeypatch):
    import abiss_gateway.convert as convert
    monkeypatch.setattr(convert, "SQL_DEADLINE_S", 1.0)
    # a MySQL dump (SQLite refuses its backticked ENGINE= clause), whose INSERT never ends
    _dump_is_refused(tmp_path, """
        CREATE TABLE `t` (`x` int(11)) ENGINE=InnoDB;
        INSERT INTO `t` WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT x FROM c;
    """, "longer than")


@pytest.mark.parametrize("name", ["bikeshare_toy.sql", "healthtech_toy.sql"])
def test_the_toy_sql_exports_still_convert(tmp_path, name):
    report = convert_upload(TOY_EXPORTS / name, tmp_path / "out", "toy")
    assert report.source_format == "sql" and len(tables(report.db_path)) >= 4


POSTGRES_DUMP = """
SET statement_timeout = 0;
SET client_encoding = 'UTF8';
SELECT pg_catalog.set_config('search_path', '', false);
CREATE TABLE public.stations (
    station_id integer NOT NULL,
    name character varying(100) NOT NULL
);
INSERT INTO public.stations VALUES (1, 'Duomo');
INSERT INTO public.stations VALUES (2, 'Stazione');
ALTER TABLE ONLY public.stations ADD CONSTRAINT stations_pkey PRIMARY KEY (station_id);
"""


def test_a_postgres_dump_still_converts(tmp_path):
    src = tmp_path / "pg.sql"
    src.write_text(POSTGRES_DUMP)
    report = convert_upload(src, tmp_path / "out", "toy")
    assert tables(report.db_path) == ["stations"]
    con = sqlite3.connect(report.db_path)
    assert con.execute("SELECT count(*) FROM stations").fetchone() == (2,)


def test_a_csv_that_is_not_utf8_says_to_save_it_as_utf8(tmp_path):
    src = tmp_path / "t.csv"
    src.write_bytes("id,città\n1,Palermo\xa0\n".encode("cp1252"))
    with pytest.raises(ConversionError, match="save the CSV as UTF-8"):
        convert_upload(src, tmp_path / "out", "toy")


def test_a_huge_value_is_refused(tmp_path, monkeypatch):
    import abiss_gateway.convert as convert
    monkeypatch.setattr(convert, "MAX_VALUE_BYTES", 1024)
    _dump_is_refused(tmp_path, "CREATE TABLE t (x BLOB);\nINSERT INTO t VALUES (zeroblob(100000));\n", "larger than")


# --- fix wave 2, item 2: the size limits are recognised by SQLite's error code, not by words of the message ---------

@pytest.mark.parametrize("dump", [
    # a table "fullness" that the dump never created: "no such table: fullness"
    "CREATE TABLE t (id INTEGER PRIMARY KEY, full_name TEXT);\nINSERT INTO t VALUES (1, 'Ada');\n"
    "INSERT INTO fullness VALUES (1);\n",
    # a table "too big", likewise
    'CREATE TABLE t (id INTEGER PRIMARY KEY, full_name TEXT);\nINSERT INTO t VALUES (1, \'Ada\');\n'
    'INSERT INTO "too big" VALUES (1);\n',
    # a duplicate key on the column full_name: "UNIQUE constraint failed: t.full_name"
    "CREATE TABLE t (id INTEGER PRIMARY KEY, full_name TEXT UNIQUE);\nINSERT INTO t VALUES (1, 'Ada');\n"
    "INSERT INTO t VALUES (2, 'Ada');\n",
])
def test_an_error_whose_text_says_full_or_too_big_is_not_a_size_limit(tmp_path, dump):
    src = tmp_path / "words.sql"
    src.write_text(dump)
    report = convert_upload(src, tmp_path / "out", "toy")
    assert tables(report.db_path) == ["t"]
    con = sqlite3.connect(report.db_path)
    assert con.execute("SELECT full_name FROM t WHERE id = 1").fetchone() == ("Ada",)


def test_the_size_limits_are_told_by_the_sqlite_error_code():
    from abiss_gateway.convert import _Guard
    g = _Guard("x.sql")
    full = sqlite3.OperationalError("database or disk is full")
    full.sqlite_errorname = "SQLITE_FULL"
    with pytest.raises(ConversionError, match="larger than 512 MiB"):
        g.check(full)
    big = sqlite3.DataError("string or blob too big")
    big.sqlite_errorname = "SQLITE_TOOBIG"
    with pytest.raises(ConversionError, match="value larger than"):
        g.check(big)
    # without the error code (an error raised by Python itself): only SQLite's whole message counts
    g.check(sqlite3.OperationalError("no such table: fullness"))
    g.check(sqlite3.OperationalError('no such table: too big'))
    with pytest.raises(ConversionError, match="larger than 512 MiB"):
        g.check(sqlite3.OperationalError("database or disk is full"))


# --- fix wave 2, item 5: a view or a trigger is refused at creation (ABISS reads tables) --------------------------

@pytest.mark.parametrize("dump,what", [
    ("CREATE TABLE t (id INTEGER PRIMARY KEY);\nCREATE VIEW files AS SELECT * FROM pragma_database_list;\n",
     "CREATE VIEW"),
    ("CREATE TABLE t (id INTEGER PRIMARY KEY);\nCREATE VIEW forever AS WITH RECURSIVE c(n) AS "
     "(SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT n FROM c;\n", "CREATE VIEW"),
    ("CREATE TABLE t (id INTEGER PRIMARY KEY);\nCREATE TRIGGER tr AFTER INSERT ON t BEGIN DELETE FROM t; END;\n",
     "CREATE TRIGGER"),
    # a MySQL dump goes through the translation: the same refusal
    ("CREATE TABLE `t` (`id` int(11) NOT NULL AUTO_INCREMENT, PRIMARY KEY (`id`)) ENGINE=InnoDB;\n"
     "CREATE VIEW `v` AS SELECT `id` FROM `t`;\n", "CREATE VIEW"),
])
def test_a_dump_with_a_view_or_a_trigger_is_refused_in_one_line(tmp_path, dump, what):
    info = _dump_is_refused(tmp_path, dump, what)
    assert "tables" in str(info.value)  # says why: the benchmark reads tables only
    assert not (tmp_path / "out" / "toy" / "toy.sqlite").exists()


# --- multi-database uploads: a .zip with several databases becomes a collection ------------------------------------

from abiss_gateway.convert import COLLECTION_DIR, CollectionReport, convert_any, database_name  # noqa: E402

DESC = "original_column_name,column_name,column_description,data_format,value_description\nname,name,station name,text,\n"


def _collection(tmp_path, files: dict, name: str = "toys", **kw) -> CollectionReport:
    report = convert_any(make_zip(tmp_path / "up.zip", files), tmp_path / "out", name, **kw)
    assert isinstance(report, CollectionReport), report
    return report


def _dbs(report: CollectionReport) -> dict[str, list[str]]:
    return {db: tables(r.db_path) for db, r in report.databases}


def test_a_zip_of_two_sqlite_files_is_a_collection_of_two_databases(tmp_path):
    """Before: "The archive holds more than one SQLite database: upload one at a time". Now two databases."""
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    report = _collection(tmp_path, {"shop.sqlite": db, "Bike Share.db": db})
    assert _dbs(report) == {"bike_share": ["stations", "trips"], "shop": ["stations", "trips"]}
    for name, r in report.databases:
        assert r.db_path == tmp_path / "out" / COLLECTION_DIR / name / f"{name}.sqlite"
        assert r.source_format == "sqlite"


def test_a_zip_of_two_sql_dumps_is_a_collection(tmp_path):
    report = _collection(tmp_path, {"one.sql": SQLITE_DUMP, "two.sql": MYSQL_DUMP})
    assert _dbs(report) == {"one": ["stations", "trips"], "two": ["stations", "trips"]}
    assert {r.source_format for _, r in report.databases} == {"sql"}


def test_a_zip_of_two_csv_folders_is_a_collection_one_folder_one_database(tmp_path):
    report = _collection(tmp_path, {"north/stations.csv": STATIONS, "north/trips.csv": TRIPS,
                                    "south/stations.csv": STATIONS})
    assert _dbs(report) == {"north": ["stations", "trips"], "south": ["stations"]}
    north = dict(report.databases)["north"]
    assert InferredKey("trips", "start_station_id", "foreign", ("stations", "station_id")) in north.inferred_keys


def test_a_bird_shaped_zip_gives_two_databases_and_keeps_their_descriptions_where_abiss_reads_them(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    report = _collection(tmp_path, {
        "dev_databases/financial/financial.sqlite": db,
        "dev_databases/financial/database_description/stations.csv": DESC,
        "dev_databases/superhero/superhero.sqlite": db,
        "dev_databases/superhero/database_description/trips.csv": DESC,
    })
    assert _dbs(report) == {"financial": ["stations", "trips"], "superhero": ["stations", "trips"]}
    out = tmp_path / "out" / COLLECTION_DIR
    assert sorted(p.name for p in (out / "financial" / "database_description").iterdir()) == ["stations.csv"]
    assert sorted(p.name for p in (out / "superhero" / "database_description").iterdir()) == ["trips.csv"]


def test_a_spider_shaped_zip_gives_two_databases_and_schema_sql_is_not_a_database(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    report = _collection(tmp_path, {
        "test_database/hr_1/hr_1.sqlite": db, "test_database/hr_1/schema.sql": "CREATE TABLE extra (x INT);",
        "test_database/store_1/store_1.sqlite": db, "test_database/store_1/schema.sql": SQLITE_DUMP,
    })
    assert _dbs(report) == {"hr_1": ["stations", "trips"], "store_1": ["stations", "trips"]}


@pytest.mark.parametrize("files,fmt,want", [
    ({"stations.csv": STATIONS, "trips.csv": TRIPS}, "csv", ["stations", "trips"]),
    ({"export/stations.csv": STATIONS, "export/trips.csv": TRIPS}, "csv", ["stations", "trips"]),
    ({"mydb/mydb.sqlite": "SQLITE"}, "sqlite", ["stations", "trips"]),
    ({"x/x.sqlite": "SQLITE", "x/schema.sql": "CREATE TABLE extra (x INT);"}, "sqlite", ["stations", "trips"]),
    ({"one.sql": SQLITE_DUMP}, "sql", ["stations", "trips"]),
    ({"stations.csv": STATIONS, "database_description/stations.csv": DESC}, "csv", ["stations"]),
])
def test_a_zip_with_one_database_behaves_as_before(tmp_path, files, fmt, want):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    files = {k: (db if v == "SQLITE" else v) for k, v in files.items()}
    report = convert_any(make_zip(tmp_path / "up.zip", files), tmp_path / "out", "toy")
    assert not isinstance(report, CollectionReport)
    assert report.source_format == fmt
    assert report.db_path == tmp_path / "out" / "toy" / "toy.sqlite"
    assert tables(report.db_path) == want


@pytest.mark.parametrize("name", ["bikeshare_toy.zip", "bikeshare_toy_csv.zip", "healthtech_toy.zip",
                                  "healthtech_toy_csv.zip"])
def test_the_toy_zip_exports_are_one_database_each(tmp_path, name):
    report = convert_any(TOY_EXPORTS / name, tmp_path / "out", "toy")
    assert not isinstance(report, CollectionReport)
    assert len(tables(report.db_path)) >= 5


def test_two_databases_with_the_same_name_are_refused_naming_it(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    src = make_zip(tmp_path / "up.zip", {"a/shop.sqlite": db, "b/Shop.sqlite": db})
    with pytest.raises(ConversionError, match="'shop'"):
        convert_any(src, tmp_path / "out", "toys")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").rglob("*.sqlite"))


def test_more_databases_than_the_limit_are_refused_and_no_limit_accepts_them(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    files = {f"db{i}/db{i}.sqlite": db for i in range(6)}
    with pytest.raises(ConversionError, match="6 databases.*at most 5"):
        convert_any(make_zip(tmp_path / "up.zip", files), tmp_path / "out", "toys", max_databases=5)
    report = convert_any(make_zip(tmp_path / "up2.zip", files), tmp_path / "out2", "toys", max_databases=None)
    assert isinstance(report, CollectionReport) and len(report.databases) == 6


def test_one_database_that_cannot_be_converted_refuses_the_upload_naming_it(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    src = make_zip(tmp_path / "up.zip", {"good/good.sqlite": db, "broken/broken.sqlite": "not a database at all"})
    with pytest.raises(ConversionError) as info:
        convert_any(src, tmp_path / "out", "toys")
    message = str(info.value)
    assert message.startswith("Database 'broken'") and "\n" not in message


# --- fix round 1, item 5: the unit rule. Any SQLite file: the SQLite files only. Else .sql dumps. Else CSV/XLSX: a
# collection only for two or more sibling folders of tables with nothing above them, else one database as before ------

def test_with_a_sqlite_file_only_the_sqlite_files_are_read_and_the_rest_is_one_warning(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    report = convert_any(make_zip(tmp_path / "up.zip", {"stations.csv": STATIONS, "shop/shop.sqlite": db,
                                                       "notes/readme.json": "[]"}), tmp_path / "out", "toys")
    assert not isinstance(report, CollectionReport) and report.source_format == "sqlite"
    assert tables(report.db_path) == ["stations", "trips"]
    left = [w for w in report.warnings if "not read" in w.lower()]
    assert len(left) == 1 and "stations.csv" in left[0] and "notes/readme.json" in left[0]


@pytest.mark.parametrize("files,want", [
    # the cases of the review (oldnew.py): each gives what the gateway gave before the collections
    ({"export/customers.csv": "id,name\n1,a\n", "export/lookup/regions.csv": "id,r\n1,x\n"}, ["customers", "regions"]),
    ({"customers.csv": "id,name\n1,a\n", "lookup/regions.csv": "id,r\n1,x\n"}, ["customers", "regions"]),
    ({"data/mydb.sqlite": "SQLITE", "docs/notes.csv": "a,b\n1,2\n"}, ["stations", "trips"]),
])
def test_the_archives_of_before_the_collections_give_one_database_again(tmp_path, files, want):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    files = {k: (db if v == "SQLITE" else v) for k, v in files.items()}
    report = convert_any(make_zip(tmp_path / "up.zip", files), tmp_path / "out", "v_name")
    assert not isinstance(report, CollectionReport)
    assert report.db_path == tmp_path / "out" / "v_name" / "v_name.sqlite" and tables(report.db_path) == want


def test_two_dumps_named_by_one_letter_are_refused_naming_the_file(tmp_path):
    """Before the collections: "more than one .sql file"; now two databases, whose names cannot be a database's."""
    src = make_zip(tmp_path / "up.zip", {"dumps/a.sql": "CREATE TABLE a(x int);", "dumps/b.sql": "CREATE TABLE b(x int);"})
    with pytest.raises(ConversionError, match=r"^Database 'dumps/a.sql': 'a' cannot be the name of a database"):
        convert_any(src, tmp_path / "out", "v_name")


def _sq(tmp_path: Path, name: str, table_names: list[str]) -> bytes:
    con = sqlite3.connect(tmp_path / f"{name}.sqlite")
    for t in table_names:
        con.execute(f"CREATE TABLE {t} (id INTEGER PRIMARY KEY, v TEXT)")
    con.commit()
    con.close()
    return (tmp_path / f"{name}.sqlite").read_bytes()


def test_a_real_shaped_bird_dev_subset_gives_exactly_its_databases(tmp_path):
    files = {"dev.sql": "SELECT 1\tfinancial\n", "dev.json": "[]", "dev_tables.json": "[]",
             "__MACOSX/dev_databases/._financial": "x", "dev_databases/.DS_Store": "x"}
    for db, ts in (("financial", ["account", "loan"]), ("california_schools", ["schools", "frpm"])):
        files[f"dev_databases/{db}/{db}.sqlite"] = _sq(tmp_path, db, ts)
        for t in ts:
            files[f"dev_databases/{db}/database_description/{t}.csv"] = DESC
    report = convert_any(make_zip(tmp_path / "bird.zip", files), tmp_path / "out", "bird_dev")
    assert isinstance(report, CollectionReport)
    assert _dbs(report) == {"california_schools": ["frpm", "schools"], "financial": ["account", "loan"]}
    out = tmp_path / "out" / COLLECTION_DIR
    assert sorted(p.name for p in (out / "financial" / "database_description").iterdir()) == ["account.csv", "loan.csv"]
    left = [w for w in report.warnings if "not read" in w.lower()]
    assert len(left) == 1 and all(n in left[0] for n in ("dev.sql", "dev.json", "dev_tables.json"))


def test_a_real_shaped_spider_subset_gives_exactly_its_databases(tmp_path):
    files = {"spider/dev_gold.sql": "SELECT count(*) FROM singer\tconcert_singer\n",
             "spider/train_gold.sql": "SELECT 1\tpets_1\n", "spider/tables.json": "[]"}
    for db, ts in (("concert_singer", ["singer", "concert"]), ("pets_1", ["pets"])):
        files[f"spider/database/{db}/{db}.sqlite"] = _sq(tmp_path, db, ts)
        files[f"spider/database/{db}/schema.sql"] = "".join(f"CREATE TABLE {t}(x int);\n" for t in ts)
    report = convert_any(make_zip(tmp_path / "spider.zip", files), tmp_path / "out", "spider_dev")
    assert isinstance(report, CollectionReport)
    assert _dbs(report) == {"concert_singer": ["concert", "singer"], "pets_1": ["pets"]}


def test_csv_sibling_folders_are_a_collection_and_csv_wins_over_xlsx_as_before(tmp_path):
    xlsx = make_xlsx(tmp_path / "book.xlsx").read_bytes()
    report = convert_any(make_zip(tmp_path / "up.zip", {"north/stations.csv": STATIONS, "south/stations.csv": STATIONS,
                                                       "south/book.xlsx": xlsx}), tmp_path / "out", "toys")
    assert isinstance(report, CollectionReport)
    assert _dbs(report) == {"north": ["stations"], "south": ["stations"]}
    assert any("south/book.xlsx" in w for w in report.warnings)


# --- fix round 1, item 1: linear in the entries, a cap on the entries, the databases counted before any conversion --

def test_an_archive_of_thousands_of_databases_is_refused_at_once(tmp_path):
    import time as _time
    p = tmp_path / "many.zip"
    with zipfile.ZipFile(p, "w") as z:
        for i in range(3000):
            z.writestr(f"d/database_description/t{i}.csv", "")
            z.writestr(f"s{i}/x{i}.sqlite", "")
            z.writestr(f"s{i}/y{i}.csv", "")
    t = _time.monotonic()
    with pytest.raises(ConversionError, match="3000 databases"):
        convert_any(p, tmp_path / "out", "toys", max_databases=5)
    assert _time.monotonic() - t < 10  # 49 s before the fix (the reviewer's quad.py)
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").rglob("*.sqlite"))


def test_an_archive_with_more_entries_than_the_cap_is_refused_before_it_is_unpacked(tmp_path, monkeypatch):
    import abiss_gateway.convert as convert
    assert convert.MAX_ZIP_ENTRIES == 10_000
    monkeypatch.setattr(convert, "MAX_ZIP_ENTRIES", 10)
    src = make_zip(tmp_path / "up.zip", {f"t{i}.csv": "a\n1\n" for i in range(11)})
    with pytest.raises(ConversionError, match="more than 10 files"):
        convert_any(src, tmp_path / "out", "toys")
    assert not (tmp_path / "out").exists()


# --- fix round 1, item 4: one byte and time budget for all the databases of an upload --------------------------------

def test_the_databases_of_an_archive_share_one_byte_budget(tmp_path):
    from abiss_gateway.convert import Limits
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    # each fits alone, the two do not
    convert_any(make_zip(tmp_path / "one.zip", {"a1/a1.sqlite": db}), tmp_path / "o1", "x",
                limits=Limits(db_bytes=len(db) + 10))
    with pytest.raises(ConversionError, match="together"):
        convert_any(make_zip(tmp_path / "two.zip", {"a1/a1.sqlite": db, "b2/b2.sqlite": db}), tmp_path / "o2", "x",
                    limits=Limits(db_bytes=len(db) + 10))
    assert not (tmp_path / "o2" / COLLECTION_DIR).exists()


def test_the_dumps_of_an_archive_share_one_deadline_and_the_bytes_left(tmp_path, monkeypatch):
    import abiss_gateway.convert as convert
    seen = []
    real = convert._Guard.connect

    def spy(self, target):
        seen.append((self.deadline, self.max_bytes))
        return real(self, target)
    monkeypatch.setattr(convert._Guard, "connect", spy)
    report = convert_any(make_zip(tmp_path / "up.zip", {"one.sql": SQLITE_DUMP, "two.sql": SQLITE_DUMP}),
                         tmp_path / "out", "toys")
    assert isinstance(report, CollectionReport)
    assert len({d for d, _ in seen}) == 1  # one deadline for the whole upload
    first = report.databases[0][1].db_path.stat().st_size
    assert seen[-1][1] <= convert.MAX_DB_BYTES - first  # the second dump has what the first left


def test_the_time_budget_holds_for_the_whole_archive(tmp_path):
    from abiss_gateway.convert import Limits
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    with pytest.raises(ConversionError, match="longer than"):
        convert_any(make_zip(tmp_path / "up.zip", {"a1/a1.sqlite": db, "b2/b2.sqlite": db}), tmp_path / "out", "x",
                    limits=Limits(deadline_s=-1))


@pytest.mark.parametrize("raw", ["x", "--", "日本"])
def test_a_name_error_inside_a_collection_names_the_file(tmp_path, raw):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    src = make_zip(tmp_path / "up.zip", {f"{raw}/{raw}.sqlite": db, "ok/ok.sqlite": db})
    with pytest.raises(ConversionError, match=rf"^Database '{re.escape(raw)}/{re.escape(raw)}.sqlite': "):
        convert_any(src, tmp_path / "out", "toys")


@pytest.mark.parametrize("raw,want", [("Bike Share", "bike_share"), ("2024-sales", "db_2024_sales"),
                                      ("Città_é", "citta_e"), ("a" * 60, "a" * 41)])
def test_database_names_are_cleaned_as_the_gui_cleans_a_file_name(raw, want):
    assert database_name(raw) == want


@pytest.mark.parametrize("raw", ["x", "--", "日本", "_"])
def test_a_name_that_cannot_be_a_database_name_is_refused(raw):
    with pytest.raises(ConversionError):
        database_name(raw)


def test_hostile_folder_names_never_reach_a_path_or_a_script(tmp_path):
    db = make_sqlite(tmp_path / "inner.sqlite").read_bytes()
    report = _collection(tmp_path, {"evil/$(touch pwned).sqlite": db, "a;b/a;b.sqlite": db, "ok/ok.sqlite": db})
    names = [n for n, _ in report.databases]
    assert all(re.fullmatch(r"[a-z][a-z0-9_]{1,40}", n) for n in names), names
    assert not (tmp_path / "pwned").exists()
