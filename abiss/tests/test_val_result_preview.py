"""Tests of the result preview that the judges of Stages 3, 4 and 7 see (validators/prompts/result_preview.py)."""
import sqlite3

import pytest

from db_datasets.db_dataset import DBDataset, tables_read
from validators.prompts.result_preview import PREVIEW_CELL_CHARS, PREVIEW_ROWS, result_preview


@pytest.fixture
def zoo_db(tmp_path):
    """A database 'zoo' with seven animals in two pens."""
    folder = tmp_path / "zoo"
    folder.mkdir()
    conn = sqlite3.connect(folder / "zoo.sqlite")
    conn.execute("CREATE TABLE pens (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("CREATE TABLE animals (id INTEGER PRIMARY KEY, name TEXT, pen_id INTEGER)")
    conn.executemany("INSERT INTO pens (name) VALUES (?)", [("north",), ("south",)])
    conn.executemany("INSERT INTO animals (name, pen_id) VALUES (?, ?)",
                     [(f"animal {i}", 1 + i % 2) for i in range(7)])
    conn.commit()
    conn.close()
    dataset = DBDataset(db_root_path=str(tmp_path), db_name="test")
    yield dataset
    dataset.close_connections()


def test_a_long_result_shows_its_true_size_its_columns_its_first_rows_and_the_tables_it_reads(zoo_db):
    # The size of the result and of its tables is what reveals a "top 10%" that keeps three
    # rows; a CTE is not a table of the database, so it gets no size
    sql = ("WITH named AS (SELECT a.name AS animal, p.name AS pen FROM animals a JOIN pens p ON a.pen_id = p.id) "
           "SELECT animal, pen FROM named ORDER BY animal")
    preview = result_preview(zoo_db, "zoo", sql)

    first_rows = zoo_db.execute_query(db_id="zoo", sql_query=sql)[:PREVIEW_ROWS]
    assert preview == (f"**Query Execution Results:** 7 rows with the columns animal, pen. "
                       f"The first {PREVIEW_ROWS} rows: {first_rows}\n"
                       "**Sizes of the tables that the query reads:** animals 7 rows, pens 2 rows\n")


def test_an_empty_result_shows_its_columns(zoo_db):
    assert result_preview(zoo_db, "zoo", "SELECT name FROM pens WHERE id > 9") == (
        "**Query Execution Results:** 0 rows with the columns name\n"
        "**Sizes of the tables that the query reads:** pens 2 rows\n")


def test_a_failing_query_gives_no_preview_so_the_caller_keeps_its_own_text(zoo_db):
    assert result_preview(zoo_db, "zoo", "SELECT missing_column FROM pens") is None


def test_tables_read_lists_each_table_once_without_ctes():
    # SQLite's table names ignore case, so PENS and pens are one table
    sql = "WITH x AS (SELECT * FROM pens) SELECT * FROM x JOIN animals ON 1 JOIN PENS ON 1"
    assert [name.lower() for name in tables_read(sql)] == ["animals", "pens"]
    # SQL that does not parse gives None, "cannot tell", and the preview then shows no sizes
    assert tables_read("this is not SQL (") is None


# Queries and the tables that they read: constants read none, anything over a
# table of the database reads it, and SQLite's own catalog holds no data of the database
TABLES_READ_CASES = [
    ("SELECT 'This question cannot be answered' AS response", []),
    ("-- Not about the database\nSELECT 'I am doing well, thank you!'", []),
    ("SELECT 2 * 3 AS six", []),
    ("WITH t AS (SELECT 1 AS a) SELECT a FROM t", []),
    ("SELECT COUNT(*) FROM animals", ["animals"]),
    ("WITH t AS (SELECT pen_id FROM animals) SELECT COUNT(*) FROM t", ["animals"]),
    ("SELECT 1 WHERE EXISTS (SELECT 1 FROM pens)", ["pens"]),
    ("SELECT (SELECT MAX(id) FROM animals) AS top", ["animals"]),
    ("SELECT name FROM sqlite_master", []),
    # The preview lists table sizes in this order, the alphabetical order
    ("SELECT pens.name FROM pens JOIN animals ON animals.pen_id = pens.id", ["animals", "pens"]),
]


@pytest.mark.parametrize("sql, tables", TABLES_READ_CASES)
def test_tables_read_finds_the_tables_of_the_database(sql, tables):
    assert tables_read(sql) == tables


@pytest.mark.parametrize("sql", ["-- The question cannot be answered", "/* No table holds this. */", "SELEC name FROM pens"])
def test_tables_read_cannot_tell_for_sql_that_does_not_parse(sql):
    # A comment-only query does not parse, so the challengers keep their own test for a query
    # without result columns
    assert tables_read(sql) is None


def test_tables_read_agrees_with_sqlite(zoo_db):
    # The rule rests on the parser, so a later sqlglot release must not change what it sees:
    # SQLite's authorizer reports every table that a statement reads when it compiles it
    conn = sqlite3.connect(f"file:{zoo_db.db_path('zoo')}?mode=ro", uri=True)
    for sql, _ in TABLES_READ_CASES:
        reads: set[str] = set()

        def authorizer(action, table, column, database, source):
            if action == sqlite3.SQLITE_READ and table and not table.lower().startswith("sqlite_"):
                reads.add(table.lower())
            return sqlite3.SQLITE_OK

        conn.set_authorizer(authorizer)
        conn.execute("EXPLAIN " + sql).fetchall()
        assert sorted(reads) == sorted(name.lower() for name in tables_read(sql)), sql
    conn.close()


def test_a_long_text_value_is_cut_with_its_length(zoo_db):
    # One wide row of long text (eight XML columns in european_football_2's Match) can push a judge's
    # prompt beyond the context; the preview keeps the start of each long value and says how long it is
    long_text = "<goal>" + "x" * 500 + "</goal>"
    preview = result_preview(zoo_db, "zoo", f"SELECT '{long_text}' AS goal, 7 AS n, 'short' AS name")
    cut = long_text[:PREVIEW_CELL_CHARS] + f"… ({len(long_text):,} characters)"
    assert preview.startswith(f"**Query Execution Results:** 1 row with the columns goal, n, name: [('{cut}', 7, 'short')]")


def test_a_long_binary_value_is_cut_with_its_length(zoo_db):
    # A binary value would fill a judge's prompt as a long text does; a short one stays whole
    preview = result_preview(zoo_db, "zoo", "SELECT zeroblob(500) AS data, X'0A0B' AS flag, 7 AS n")
    row = (f"{bytes(PREVIEW_CELL_CHARS)!r}… (500 bytes)", bytes([10, 11]), 7)
    assert preview.startswith(f"**Query Execution Results:** 1 row with the columns data, flag, n: {[row]}")
