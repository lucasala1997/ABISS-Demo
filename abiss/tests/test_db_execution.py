"""Tests for database access: read-only execution under a time limit, the result cache, database paths,
the database list and the schema prompt."""
import logging
import sqlite3

import pytest

import db_datasets.db_dataset as db_module
from db_datasets.db_dataset import DBDataset
from db_datasets.sql_schema_prompts import generate_schema_prompt, open_read_only_connection

# Counts to two million; takes a few hundred milliseconds
SLOW_SQL = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 2000000) "
            "SELECT COUNT(*) FROM c")


def _make_db(root, db_id: str) -> str:
    """Create root/<db_id>/<db_id>.sqlite with a small 'items' table and return its path."""
    db_dir = root / db_id
    db_dir.mkdir(parents=True)
    path = db_dir / f"{db_id}.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT)")
    conn.executemany("INSERT INTO items (name) VALUES (?)", [("Apple",), ("avocado",), ("pear",)])
    conn.execute("CREATE VIEW item_names AS SELECT name FROM items")
    conn.commit()
    conn.close()
    return str(path)


@pytest.fixture
def shop_db(tmp_path) -> DBDataset:
    _make_db(tmp_path / "root", "shop")
    dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
    yield dataset
    dataset.close_connections()


class TestReadOnlyExecution:
    """A predicted statement cannot change what later statements see."""

    @pytest.mark.parametrize("statement", [
        "CREATE TEMP TABLE items AS SELECT 999 AS id, 'x' AS name",
        "CREATE TEMP VIEW v AS SELECT 1",
        "PRAGMA case_sensitive_like = 1",
        "UPDATE items SET name = 'x'",
        "DELETE FROM items",
        "INSERT INTO items (name) VALUES ('x')",
        "CREATE TABLE extra (a)",
        "DROP TABLE items",
        "BEGIN",
    ])
    def test_state_changing_statement_fails_and_changes_nothing(self, shop_db, statement):
        before = shop_db.execute_query("shop", "SELECT id, name FROM items")
        execution = shop_db.execute_query_detailed("shop", statement)
        assert execution.ok is False
        assert execution.timed_out is False
        assert "not authorized" in execution.error
        # New query texts bypass the result cache
        assert shop_db.execute_query("shop", "SELECT id, name FROM items ORDER BY id") == before
        assert shop_db.execute_query("shop", "SELECT COUNT(*) FROM items WHERE name LIKE 'a%'") == [(2,)]

    def test_attach_is_denied_and_creates_no_file(self, shop_db, tmp_path):
        target = tmp_path / "attached.sqlite"
        execution = shop_db.execute_query_detailed("shop", f"ATTACH DATABASE '{target}' AS other")
        assert execution.ok is False
        assert not target.exists()

    def test_denied_prediction_scores_like_a_failing_query(self, shop_db):
        assert shop_db.compare_query_results("shop", "DELETE FROM items", "SELECT name FROM items") is None

    @pytest.mark.parametrize("sql", [
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 3) SELECT x FROM c",
        "SELECT name, ROW_NUMBER() OVER (ORDER BY id) FROM items",
        "SELECT name FROM item_names WHERE name IN (SELECT name FROM items WHERE id > 1)",
        "SELECT a.name FROM items a JOIN items b ON a.id = b.id",
        "SELECT UPPER(name), LENGTH(name) FROM items",
        "SELECT name FROM sqlite_master",
    ])
    def test_read_queries_still_run(self, shop_db, sql):
        execution = shop_db.execute_query_detailed("shop", sql)
        assert execution.ok is True, execution.error
        assert len(execution.rows) > 0


class TestExecuteQueryDetailed:
    """execute_query_detailed reports failures and timeouts without raising."""

    def test_timeout_is_reported(self, tmp_path):
        _make_db(tmp_path / "root", "shop")
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test", max_execution_time=0.01)
        execution = dataset.execute_query_detailed("shop", SLOW_SQL)
        assert execution.ok is False
        assert execution.timed_out is True
        dataset.close_connections()

    def test_cached_result_serves_only_calls_with_an_equal_or_longer_limit(self, tmp_path):
        # A result under 30 seconds serves a call under 60 (the same elapsed time shows the
        # reuse), but never hides the timeout of a call under 0.01 seconds
        _make_db(tmp_path / "root", "shop")
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test", max_execution_time=0.01)
        first = dataset.execute_query_detailed("shop", SLOW_SQL, max_execution_time=30)
        assert first.ok is True
        assert dataset.execute_query_detailed("shop", SLOW_SQL, max_execution_time=60).elapsed_seconds == first.elapsed_seconds
        assert dataset.execute_query_detailed("shop", SLOW_SQL).timed_out is True
        assert dataset.execute_query("shop", SLOW_SQL) is None
        dataset.close_connections()

    @pytest.mark.parametrize("predicted_time_limit", [None, 0.01], ids=["sql-executability", "challenger"])
    def test_the_generation_comparison_runs_a_timed_out_prediction_once(self, tmp_path, monkeypatch,
                                                                         predicted_time_limit):
        # The generation's comparisons run a prediction once: no retry, and None
        # for a prediction that runs out of time (only EX retries). Stage 2 calls with
        # the dataset's limit, the challengers with their own; here both limits are short
        _make_db(tmp_path / "root", "shop")
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test",
                            max_execution_time=0.01 if predicted_time_limit is None else 3.0)
        real = dataset.execute_query_detailed
        executed: list[str] = []

        def counting(db_id, sql, **kwargs):
            executed.append(sql)
            return real(db_id=db_id, sql=sql, **kwargs)

        monkeypatch.setattr(dataset, "execute_query_detailed", counting)

        # The reference reads three rows, far below the 1,000 steps after which SQLite checks the time
        assert dataset.compare_query_results("shop", SLOW_SQL, "SELECT COUNT(*) FROM items",
                                             predicted_time_limit=predicted_time_limit) is None
        assert executed.count(SLOW_SQL) == 1
        dataset.close_connections()

    def test_a_result_above_the_cache_bound_is_not_cached(self, shop_db, monkeypatch):
        # A full run keeps one dataset object, so results of a million rows must not pile up
        monkeypatch.setattr(db_module, "QUERY_CACHE_MAX_ROWS", 2)
        large, small = "SELECT name FROM items ORDER BY id", "SELECT name FROM items WHERE id = 1"
        first_large, first_small = shop_db.execute_query("shop", large), shop_db.execute_query("shop", small)
        assert ("shop", large) not in shop_db._query_cache and ("shop", small) in shop_db._query_cache
        assert shop_db.execute_query("shop", large) == first_large == [("Apple",), ("avocado",), ("pear",)]
        assert shop_db.execute_query("shop", small) == first_small == [("Apple",)]


class TestDatabasePaths:
    """Databases open from any folder name, missing ones fail loudly, and the list is sorted."""

    def test_folder_name_with_uri_characters_opens_the_right_file(self, tmp_path):
        root = tmp_path / "data #1?x=%41"
        db_path = _make_db(root, "shop")
        dataset = DBDataset(db_root_path=str(root), db_name="test")
        assert dataset.execute_query("shop", "SELECT COUNT(*) FROM items") == [(3,)]
        assert "CREATE TABLE items" in generate_schema_prompt(db_path, num_rows=2)
        dataset.close_connections()

    def test_missing_database_raises_and_creates_nothing(self, tmp_path):
        (tmp_path / "root" / "ghost").mkdir(parents=True)
        missing = tmp_path / "root" / "ghost" / "ghost.sqlite"
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
        with pytest.raises(FileNotFoundError):
            dataset.execute_query("ghost", "SELECT 1")
        with pytest.raises(FileNotFoundError):
            dataset.get_schema_prompt("ghost", rows=5)
        assert not missing.exists()

    def test_get_db_ids_is_sorted_and_lists_only_database_folders(self, tmp_path):
        root = tmp_path / "root"
        for db_id in ["zoo", "bank", "Mall"]:
            _make_db(root, db_id)
        (root / "empty_folder").mkdir()
        (root / "wrong_name").mkdir()
        (root / "wrong_name" / "other.sqlite").write_bytes(b"")
        (root / "notes.txt").write_text("not a database")
        dataset = DBDataset(db_root_path=str(root), db_name="test")
        assert dataset.get_db_ids() == ["Mall", "bank", "zoo"]


class TestSchemaPrompt:
    """SQLite's internal table is hidden, and quoted table names work."""

    def test_sqlite_sequence_is_not_shown(self, tmp_path):
        db_path = _make_db(tmp_path / "root", "shop")
        prompt = generate_schema_prompt(db_path, num_rows=2)
        assert "CREATE TABLE items" in prompt
        assert "sqlite_sequence" not in prompt

    def test_table_name_with_double_quote_is_sampled(self, tmp_path):
        db_path = _make_db(tmp_path / "root", "shop")
        conn = sqlite3.connect(db_path)
        conn.execute('CREATE TABLE "odd""name" (v INTEGER)')
        conn.execute('INSERT INTO "odd""name" VALUES (42)')
        conn.commit()
        conn.close()
        prompt = generate_schema_prompt(db_path, num_rows=1)
        assert 'SELECT * FROM "odd""name" LIMIT 1;' in prompt
        assert "42" in prompt


def test_a_missing_database_root_is_named(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        DBDataset(str(tmp_path / "missing"), "test").select_db_ids(None)


def test_the_read_only_open_warns_only_about_rows_in_a_write_ahead_log(tmp_path, caplog):
    """The read-only open reads only the main file, so rows that wait in a write-ahead log are invisible,
    and it warns about them. A database without such rows gives no warning."""
    plain = tmp_path / "plain.sqlite"
    conn = sqlite3.connect(plain)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.commit()
    conn.close()
    with caplog.at_level(logging.WARNING, logger="db_datasets.sql_schema_prompts"):
        open_read_only_connection(str(plain)).close()
    assert not caplog.records

    path = tmp_path / "wal.sqlite"
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE t (x INTEGER)")
    writer.executemany("INSERT INTO t VALUES (?)", [(1,), (2,), (3,)])
    writer.commit()
    try:
        with caplog.at_level(logging.WARNING, logger="db_datasets.sql_schema_prompts"):
            open_read_only_connection(str(path)).close()
        assert any("write-ahead log" in record.getMessage() for record in caplog.records)
    finally:
        writer.close()
