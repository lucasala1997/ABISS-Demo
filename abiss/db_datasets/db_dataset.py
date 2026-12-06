"""Read-only access to the SQLite databases of a dataset: schema prompts, SQL execution and the result comparison of EX.

Generation, validation and scoring all run SQL through DBDataset. Every query runs
read-only and under a time limit, and the result comparison decides whether two
queries return the same result. Under an outer ORDER BY, rows that
tie on every key may come in any order. For EX, a comparison
also says why it gave its result, and a predicted query that runs out of time may be
executed again (compare_query_results_detailed).
"""
import math
import os
import re
import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal
import sqlite3
import threading
import time
import sqlglot
from sqlglot.tokens import TokenType
from db_datasets.sql_schema_prompts import generate_schema_prompt, open_read_only_connection


logger = logging.getLogger(__name__)

# Time limits of SQL execution, in seconds. Scoring runs every query with 3 seconds. The
# challengers of validation Stages 5 to 7 play the systems'
# role, so they get the same limit. Reference SQL gets half of it in
# Stage 2 of generation, so that a reference query that passes generation keeps a margin
# of two to one on a slower benchmark machine. Every dataset keeps the
# scoring limit as its own: Stage 2 and the challenger code pass their limits explicitly.
SCORING_TIME_LIMIT_SECONDS: float = 3.0
CHALLENGER_TIME_LIMIT_SECONDS: float = SCORING_TIME_LIMIT_SECONDS
REFERENCE_SQL_TIME_LIMIT_SECONDS: float = 1.5

# Statements may only read: plain and recursive SELECTs, table reads and function calls.
# Everything else (writes, DDL, TEMP objects, ATTACH, PRAGMA, transactions) is denied.
_ALLOWED_SQL_ACTIONS: frozenset[int] = frozenset({
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
})

# Work that the column-mapping search may spend on wrong guesses, counted in result
# cells that are projected and compared (about half a second on a laptop). A search
# that never guesses wrong always finishes, whatever the size of the results.
COLUMN_MATCH_MAX_CELLS: int = 20_000_000

# Floats match after rounding to this many significant digits, so that floating-point
# noise such as -1754.9299999999998 against -1754.93 does not fail an answer. None
# keeps exact equality. The rule rounds instead of using math.isclose, because the
# comparison matches columns by hashing their values. EX and generation (the challenger
# votes and the distinct-meanings check of Stage 2) share it.
FLOAT_SIGNIFICANT_DIGITS: int | None = 10

# A text that is exactly the plain decimal spelling of a number equals that number, because
# whether a column holds a number as text or as a number is a storage detail, not part of the
# answer: a reference that returns the text '2' and a query that casts it to 2.0 give the
# same answer. Leading
# zeros, a plus sign, spaces and exponents keep a text a text, so codes such as '01234' stay
# strict. False keeps texts and numbers apart. EX and generation share it, as the float rule.
NUMERIC_TEXT_MATCHES_NUMBER: bool = True
# A result with more rows than this is not cached. A full run keeps one DBDataset for a whole
# dataset, and some BIRD queries return a million rows, so caching every result can hold tens of
# millions of rows. Such a query runs again when it is asked again.
QUERY_CACHE_MAX_ROWS: int = 100_000
# Block size of read_database_files
_FILE_READ_BLOCK_BYTES: int = 1 << 20
_PLAIN_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


def _canonical_value(value: Any) -> Any:
    """Turn a text that spells a plain number into that number, and round a finite float to
    FLOAT_SIGNIFICANT_DIGITS significant digits, but never more coarsely than whole units;
    return any other value unchanged.

    The whole-unit floor: above 10**FLOAT_SIGNIFICANT_DIGITS, ten significant digits would
    round to tens or coarser, so 12345678901.0 would become 12345678900.0 and would not equal
    the integer 12345678901. That exact match must not turn
    into a failure under a rule whose purpose is to forgive floating-point noise.
    Rounding such floats to whole units keeps that match, still forgives noise
    (12345678901.000002 equals 12345678901.0) and still separates real differences
    (12345678901.3 against 12345678904.9).
    """
    if NUMERIC_TEXT_MATCHES_NUMBER and isinstance(value, str) and _PLAIN_NUMBER.fullmatch(value):
        try:
            value = float(value) if "." in value else int(value)
        except ValueError:
            # A whole number with more digits than int() converts (sys.get_int_max_str_digits) stays text
            return value
    if FLOAT_SIGNIFICANT_DIGITS is None or not isinstance(value, float) or not math.isfinite(value):
        return value
    if abs(value) >= 10 ** FLOAT_SIGNIFICANT_DIGITS:
        return float(round(value))
    return float(f"{value:.{FLOAT_SIGNIFICANT_DIGITS}g}")


def result_has_values(rows: list[tuple[Any, ...]]) -> bool:
    """True when one value of a result is not NULL. A result of only NULL values counts as empty:
    Stage 2 removes such a reference, and Stage 7 counts such an attempt as no rows."""
    return any(value is not None for row in rows for value in row)


def _canonical_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Return the rows in the form in which results are compared: every value through _canonical_value."""
    if FLOAT_SIGNIFICANT_DIGITS is None and not NUMERIC_TEXT_MATCHES_NUMBER:
        return rows
    return [tuple(_canonical_value(value) for value in row) for row in rows]


def _read_only_authorizer(action: int, arg1: str | None, arg2: str | None,
                          db_name: str | None, trigger_or_view: str | None) -> int:
    """SQLite authorizer that allows only the read actions in _ALLOWED_SQL_ACTIONS."""
    return sqlite3.SQLITE_OK if action in _ALLOWED_SQL_ACTIONS else sqlite3.SQLITE_DENY


@lru_cache(maxsize=4096)
def _has_top_level_order_by(sql_query: str) -> bool:
    """
    Return whether the outermost query has an ORDER BY clause.

    An ORDER BY outside every parenthesis belongs to the outermost SELECT or
    compound SELECT. ORDER BY inside a subquery, a CTE or a window is nested in
    parentheses. The tokenizer skips strings and comments, and it also handles
    queries that the sqlglot parser rejects. If tokenizing fails, the function
    returns True, which keeps the strict row-order rule.
    """
    try:
        tokens = sqlglot.tokenize(sql_query, read="sqlite")
    except Exception:
        logger.warning("Could not tokenize reference SQL; comparing rows in order: %s", sql_query)
        return True
    depth = 0
    # The previous token's upper-case text when it is a plain word at depth 0, else None
    previous_word: str | None = None
    for token in tokens:
        if token.token_type == TokenType.L_PAREN:
            depth += 1
        elif token.token_type == TokenType.R_PAREN:
            depth -= 1
        elif token.token_type == TokenType.ORDER_BY and depth == 0:
            return True
        # sqlglot emits one ORDER_BY token only when whitespace separates the two words. With a
        # comment between them it emits two plain words, ORDER and BY. ORDER is a
        # reserved word in SQLite, so an unquoted ORDER followed by BY is always the clause.
        elif (depth == 0 and token.token_type == TokenType.VAR and previous_word == "ORDER"
              and token.text.upper() == "BY"):
            return True
        is_plain_word = depth == 0 and token.token_type == TokenType.VAR
        previous_word = token.text.upper() if is_plain_word else None
    return False


def tables_read(sql: str) -> list[str] | None:
    """The tables of the database that a query reads, each once in alphabetical order, or None when it does not parse.

    The names of the query's CTEs and SQLite's own catalog tables (sqlite_master,
    sqlite_sequence and the like) are left out, because they hold no data of the database.
    So a query that only selects constants, such as SELECT 'This question cannot be
    answered' AS response, reads no table, while count(*), a subquery, an EXISTS or a CTE
    over a real table all read one. This list agrees with the tables that SQLite's authorizer
    reports for a query that SQLite compiles. A query that sqlglot cannot parse, such as a query
    that holds only a comment, gives None, so a caller can tell "no table" from "cannot tell".
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    if tree is None:
        return None
    ctes = {cte.alias_or_name.lower() for cte in tree.find_all(sqlglot.exp.CTE)}
    names: dict[str, str] = {}
    for table in tree.find_all(sqlglot.exp.Table):
        key = table.name.lower()
        if table.name and key not in ctes and not key.startswith("sqlite_"):
            names.setdefault(key, table.name)
    return [names[key] for key in sorted(names)]


@dataclass(frozen=True)
class KeyedQuery:
    """A query rewritten to also return the keys of its outer ORDER BY (keyed_query)."""
    # The rewritten SQL
    sql: str
    # How many columns the original query returns; its columns come first in each row
    width: int
    # The position of each ORDER BY key in a row of the rewritten query
    key_positions: tuple[int, ...]
    # The original LIMIT, or None without one
    limit: int | None


def keyed_query(sql: str, extra_rows: int = 0) -> KeyedQuery | None:
    """The query rewritten to also return the keys of its outer ORDER BY, or None.

    EX needs the keys to see which rows tie, and the query may not return them, as in
    SELECT name ... ORDER BY height. A key that names an output column, by its name or its
    position, points to that column. Any other key is appended after the query's own
    columns. A LIMIT grows by extra_rows, so that a caller can look past the cut. None when
    the query has no outer ORDER BY or cannot be rewritten safely: it does not parse, it is
    a compound query, it selects *, or it has DISTINCT, an OFFSET or a LIMIT that is not a
    number. Callers then keep the strict order.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(tree, sqlglot.exp.Select) or tree.args.get("distinct") or tree.args.get("offset"):
        return None
    order = tree.args.get("order")
    # With * or table.* the query's own width is unknown, so the key positions would be wrong
    selects_star = any(isinstance(e, sqlglot.exp.Star) or (isinstance(e, sqlglot.exp.Column) and isinstance(e.this, sqlglot.exp.Star))
                       for e in tree.expressions)
    if order is None or selects_star:
        return None
    width = len(tree.expressions)
    outputs = {e.alias_or_name.lower(): i for i, e in enumerate(tree.expressions)}
    keyed = tree.copy()
    positions: list[int] = []
    for n, term in enumerate(order.expressions):
        key = term.this
        if isinstance(key, sqlglot.exp.Column) and not key.table and key.name.lower() in outputs:
            positions.append(outputs[key.name.lower()])
        elif isinstance(key, sqlglot.exp.Literal) and key.is_int and 1 <= int(key.this) <= width:
            positions.append(int(key.this) - 1)
        else:
            keyed.append("expressions", sqlglot.exp.alias_(key.copy(), f"order_key_{n}"))
            positions.append(len(keyed.expressions) - 1)
    limit = None
    if tree.args.get("limit") is not None:
        value = tree.args["limit"].expression
        if not (isinstance(value, sqlglot.exp.Literal) and value.is_int):
            return None
        limit = int(value.this)
        keyed.set("limit", sqlglot.exp.Limit(expression=sqlglot.exp.Literal.number(limit + extra_rows)))
    return KeyedQuery(sql=keyed.sql(dialect="sqlite"), width=width, key_positions=tuple(positions), limit=limit)


def _blocks(keys: list[tuple[Any, ...]]) -> list[int]:
    """The block of each row: rows whose keys equal the previous row's share its block."""
    blocks = [0] * len(keys)
    for i in range(1, len(keys)):
        blocks[i] = blocks[i - 1] + (keys[i] != keys[i - 1])
    return blocks


def result_column_key_positions(sql: str, columns: list[str]) -> tuple[int, ...] | None:
    """The positions, in a query's own result, of the keys of its outer ORDER BY, or None.

    It serves the queries that keyed_query cannot rewrite (a compound query, *, DISTINCT or
    an OFFSET): when every key names a result column, by an unqualified name that occurs once
    among the result's columns or by its position, the keys can be read from the result
    itself. Any other key gives None, and the caller keeps the strict order.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    order = tree.args.get("order")
    if order is None:
        return None
    names = [column.lower() for column in columns]
    positions: list[int] = []
    for term in order.expressions:
        key = term.this
        if isinstance(key, sqlglot.exp.Column) and not key.table and names.count(key.name.lower()) == 1:
            positions.append(names.index(key.name.lower()))
        elif isinstance(key, sqlglot.exp.Literal) and key.is_int and 1 <= int(key.this) <= len(columns):
            positions.append(int(key.this) - 1)
        else:
            return None
    return tuple(positions)


class _ColumnSearchBudgetExceeded(Exception):
    """Raised when the column-mapping search spends more than COLUMN_MATCH_MAX_CELLS on wrong guesses."""


@dataclass
class QueryExecution:
    """Outcome of one SQL execution, with SQLite's message when it failed."""
    ok: bool
    columns: list[str]
    rows: list[tuple]
    error: str | None
    elapsed_seconds: float
    timed_out: bool


# Why a comparison of a predicted query with a reference gave its result.
# "match" and "mismatch": both queries ran and the results are equivalent or not. "error":
# the predicted query failed to run and did not time out. "timeout": the predicted query ran
# out of time on its last execution. "no_result": the comparison has no result for another
# reason, a failing reference or the column search's work limit.
ComparisonStatus = Literal["match", "mismatch", "error", "timeout", "no_result"]


@dataclass
class QueryComparison:
    """Outcome of compare_query_results_detailed.

    Attributes:
        result: True if the results are equivalent, False if not, None without a result,
            as compare_query_results returns it.
        status: Why the comparison gave its result (see ComparisonStatus).
        predicted_seconds: The elapsed time of the predicted query's execution that counted,
            the last one when a timeout was retried (QueryExecution.elapsed_seconds, so for a
            result from the query cache the time of the execution that produced it).
    """
    result: bool | None
    status: ComparisonStatus
    predicted_seconds: float


class DBDataset:
    """The databases of one dataset: <db_root_path>/<db_id>/<db_id>.sqlite (docs/guides/ADD_DATASET.md).

    Both entry points build one and pass it to every part that reads a database: the prompts
    take their schema from get_schema_prompt, validation and scoring run SQL with
    execute_query or execute_query_detailed, and compare_query_results is the EX comparator. It
    caches schema prompts, successful executions and read-only connections.
    """

    def __init__(self, db_root_path: str, db_name: str,
                 max_execution_time: float = SCORING_TIME_LIMIT_SECONDS) -> None:
        """
        Args:
            db_root_path: The root folder, with one folder per database.
            db_name: The dataset's label, such as bird_dev, which the run records.
            max_execution_time: The time limit of every query that does not pass its own.
                Generation and the benchmark both keep the scoring limit.
        """
        self.db_root_path: str = db_root_path
        self.db_name = db_name
        self.max_execution_time: float = max_execution_time
        self._schema_cache: dict[tuple[str, int | None], str] = {}
        # Successful executions by database and SQL text: (columns, rows, elapsed seconds,
        # the time limit of the execution, None for no limit)
        self._query_cache: dict[tuple[str, str], tuple[list[str], list[tuple[Any, ...]], float, float | None]] = {}
        # One connection per database and thread: the models of a council may run at once (models.parallel), and
        # a connection runs one query at a time
        self._connections: dict[tuple[str, int], sqlite3.Connection] = {}
        # Connections that read every table and index backwards, for Stage 2's scan-order check
        self._reversed_connections: dict[tuple[str, int], sqlite3.Connection] = {}

    ### Database interaction methods ###
    def db_path(self, db_id: str) -> str:
        """Return the path of a database's SQLite file: <db_root_path>/<db_id>/<db_id>.sqlite."""
        return os.path.join(self.db_root_path, db_id, f"{db_id}.sqlite")

    def get_db_ids(self) -> list[str]:
        """Return, sorted, the folders that hold a database file named after the folder."""
        return sorted(
            name for name in os.listdir(self.db_root_path)
            if os.path.isfile(self.db_path(name))
        )

    def select_db_ids(self, requested: list[str] | None) -> list[str]:
        """Return the databases of a run: every database of the root, or the requested ones.

        Raises:
            ValueError: If the root does not exist or holds no database, as a root in another
                layout, such as the folder above the databases, does; or if a requested database
                is not in the root.
        """
        if not os.path.isdir(self.db_root_path):
            raise ValueError(f"The database root {self.db_root_path} does not exist. Give the folder that holds "
                             f"one folder per database (docs/guides/ADD_DATASET.md).")
        db_ids = self.get_db_ids()
        if not db_ids:
            raise ValueError(f"The database root {self.db_root_path} holds no database. A run expects one "
                             f"folder per database, each with a file named after the folder: <db_id>/<db_id>.sqlite.")
        if requested is not None:
            available_db_ids = set(db_ids)
            for db_id in requested:
                if db_id not in available_db_ids:
                    raise ValueError(f"Database ID '{db_id}' not found in dataset. Available IDs: {sorted(available_db_ids)}")
            db_ids = list(requested)
        return db_ids

    def _get_connection(self, db_id: str, reversed_scans: bool = False) -> sqlite3.Connection:
        connections = self._reversed_connections if reversed_scans else self._connections
        key = (db_id, threading.get_ident())
        if key not in connections:
            conn = open_read_only_connection(self.db_path(db_id))
            if reversed_scans:
                # Set before the authorizer, which denies every PRAGMA
                conn.execute("PRAGMA reverse_unordered_selects = ON")
            # The connection is shared by all queries on this database, so no query
            # may change state that a later query or the result cache depends on.
            conn.set_authorizer(_read_only_authorizer)
            connections[key] = conn
        return connections[key]

    def close_connections(self) -> None:
        for conn in list(self._connections.values()) + list(self._reversed_connections.values()):
            conn.close()
        self._connections.clear()
        self._reversed_connections.clear()

    def read_database_files(self, db_ids: Iterable[str]) -> dict[str, int]:
        """Read each database file once, in full, and return the bytes read by database id.

        The time limit of a query counts wall-clock time, so it includes the wait for the
        disk, so the first query on a table can run out of time on a correct answer. Reading
        the files before the queries puts them
        in the operating system's file cache, so that the first query does not pay for the
        first read. The bytes are discarded. A missing file raises FileNotFoundError, as a
        query on it does.
        """
        bytes_read: dict[str, int] = {}
        for db_id in db_ids:
            count = 0
            with open(self.db_path(db_id), "rb") as f:
                while block := f.read(_FILE_READ_BLOCK_BYTES):
                    count += len(block)
            bytes_read[db_id] = count
        return bytes_read

    ### Generation methods ###
    def get_schema_prompt(self, db_id: str, rows: int | None) -> str:
        """Return the schema of a database as the prompts show it.

        It holds every table's CREATE TABLE statement, its column descriptions and as many of
        its first rows as the argument rows says. None or 0 shows no rows.
        """
        cache_key = (db_id, rows)
        if cache_key not in self._schema_cache:
            self._schema_cache[cache_key] = generate_schema_prompt(
                db_path=self.db_path(db_id),
                num_rows=rows
            )
        return self._schema_cache[cache_key]

    ### Query execution and result comparison methods ###
    def execute_query_detailed(self, db_id: str, sql: str, max_execution_time: float | None = None,
                               reversed_scans: bool = False) -> QueryExecution:
        """
        Execute one SQL statement read-only and report the outcome without raising.

        A statement that fails, is denied by the read-only authorizer, or runs longer
        than the time limit gives ok=False, with SQLite's own message in `error`.
        A timeout sets timed_out=True; SQLite's message for it is "interrupted".
        A missing database file is not a query failure: it raises FileNotFoundError.

        max_execution_time overrides the dataset's limit for this call; None uses the
        dataset's limit. A successful result is cached with the time limit it ran under,
        and a call reuses it only when that limit is not longer than the call's own: a
        query that finished within 1.5 seconds also finishes within 3 seconds, so a
        result obtained under a longer limit never hides a timeout. For a
        cached result, elapsed_seconds is the time of the execution that produced it.

        reversed_scans runs the query on a connection where SQLite reads every table and
        index backwards (PRAGMA reverse_unordered_selects), so that rows which depend on scan
        order come out differently. Such results are never cached, and neither is a result
        with more than QUERY_CACHE_MAX_ROWS rows.
        """
        time_limit = self.max_execution_time if max_execution_time is None else max_execution_time
        cache_key = (db_id, sql)
        if not reversed_scans and cache_key in self._query_cache:
            columns, rows, elapsed, cached_limit = self._query_cache[cache_key]
            if time_limit is None or (cached_limit is not None and cached_limit <= time_limit):
                return QueryExecution(ok=True, columns=columns, rows=rows, error=None,
                                      elapsed_seconds=elapsed, timed_out=False)

        conn = self._get_connection(db_id, reversed_scans)
        timed_out = False
        start = time.monotonic()

        if time_limit is not None:
            def progress_handler() -> int:
                # Called every N VM steps; return non-zero to abort
                nonlocal timed_out
                if time.monotonic() - start > time_limit:
                    timed_out = True
                    return 1  # abort query -> raises sqlite3.OperationalError
                return 0

            # Check the time limit every 1,000 SQLite virtual-machine steps
            conn.set_progress_handler(progress_handler, 1000)

        cursor = conn.cursor()
        try:
            cursor.execute(sql)
            rows = cursor.fetchall()
            # Get column names from cursor description
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
        except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
            # ValueError covers SQL text that cannot be encoded, e.g. lone surrogates
            return QueryExecution(ok=False, columns=[], rows=[], error=str(exc),
                                  elapsed_seconds=time.monotonic() - start, timed_out=timed_out)
        finally:
            # Always clear handler
            conn.set_progress_handler(None, 0)
            cursor.close()

        elapsed = time.monotonic() - start
        # A cached result that could not serve this call ran under a longer limit, so the
        # new one, under a shorter limit, serves more calls. A large result is not cached
        # (QUERY_CACHE_MAX_ROWS).
        if not reversed_scans and len(rows) <= QUERY_CACHE_MAX_ROWS:
            self._query_cache[cache_key] = (columns, rows, elapsed, time_limit)
        return QueryExecution(ok=True, columns=columns, rows=rows, error=None,
                              elapsed_seconds=elapsed, timed_out=False)

    def execute_query(self, db_id: str, sql_query: str, max_execution_time: float | None = None) -> list[tuple] | None:
        """Execute a query and return only its rows, or None when it fails.

        max_execution_time works as in execute_query_detailed.
        """
        execution = self.execute_query_detailed(db_id=db_id, sql=sql_query, max_execution_time=max_execution_time)
        return execution.rows if execution.ok else None
    
    def _compare_results_relaxed(self,
                                  cols_generated: list[str],
                                  result_generated: list[tuple[Any, ...]],
                                  cols_ground_truth: list[str],
                                  result_ground_truth: list[tuple[Any, ...]],
                                  *,
                                  row_order_matters: bool,
                                  row_blocks: list[int] | None = None) -> bool | None:
        """
        Compare query results using relaxed semantic equivalence.

        Rules:
        1. Row count must match (LIMIT correctness is verified)
        2. Generated query must return at least as many columns as the ground truth,
           also when both results are empty
        3. Generated query can return a superset of columns
        4. Columns are matched by their data content, not by name
        5. Row ordering must match only if row_order_matters (the ground truth has a
           top-level ORDER BY); otherwise rows are compared as multisets. With an order,
           row_blocks gives the block of each ground-truth row: rows that tie on every
           ORDER BY key share a block, the blocks must come in order, and inside a block
           the rows may come in any order. None makes every row its own block
        6. Floats match after rounding to FLOAT_SIGNIFICANT_DIGITS significant digits, but
           never more coarsely than whole units. A text that is exactly the plain
           decimal spelling of a number equals that number (NUMERIC_TEXT_MATCHES_NUMBER).
           Integers, other texts and NULL must be equal

        Returns:
            True if results are semantically equivalent under these criteria, False if
            not. None if the column search spends more than COLUMN_MATCH_MAX_CELLS on
            wrong guesses: the result is then unknown, and a warning is logged.
        """
        # Handle row count mismatch (also catches LIMIT differences)
        if len(result_generated) != len(result_ground_truth):
            return False

        n_gt = len(cols_ground_truth)
        n_gen = len(cols_generated)

        # Generated must have at least as many columns as ground truth
        if n_gen < n_gt:
            return False

        # Two empty results carry no values to match columns on
        if len(result_generated) == 0:
            return True

        # Round the floats before any column vector is built, because both column searches
        # below match columns by hashing their values (rule 6)
        result_generated = _canonical_rows(result_generated)
        result_ground_truth = _canonical_rows(result_ground_truth)

        # Each column as the ordered vector of its values
        gen_columns = [tuple(row[j] for row in result_generated) for j in range(n_gen)]
        gt_columns = [tuple(row[i] for row in result_ground_truth) for i in range(n_gt)]

        has_ties = row_blocks is not None and len(set(row_blocks)) < len(row_blocks)
        if row_order_matters and not has_ties:
            # With aligned rows, a ground-truth column can only map to a generated column
            # with the same vector. Equal vectors are interchangeable, so a one-to-one
            # mapping exists if every ground-truth vector occurs at least as often among
            # the generated columns.
            gen_vector_counts = Counter(gen_columns)
            return all(count <= gen_vector_counts[vector] for vector, count in Counter(gt_columns).items())
        if row_order_matters:
            # Tied rows: one more column on both sides holds the block of each position, in
            # values that no real column holds. Only this column can map to it, so the
            # multiset search below matches a row only with a row of the same block.
            blocks = tuple(("__block__", block) for block in row_blocks)  # type: ignore[union-attr]
            gen_columns.append(blocks)
            gt_columns.append(blocks)

        try:
            return self._match_columns_as_multiset(gen_columns, gt_columns)
        except _ColumnSearchBudgetExceeded:
            # An unknown result is no result: a challenger leaves the vote, a pair in Stage 2's
            # distinct-meanings check is removed, and EX scores the system's answer as wrong
            logger.warning(
                "Column matching stopped after %d cells of wrong guesses (%d rows, %d generated and %d ground-truth columns); "
                "the comparison has no result.",
                COLUMN_MATCH_MAX_CELLS, len(result_generated), n_gen, n_gt,
            )
            return None

    @staticmethod
    def _match_columns_as_multiset(gen_columns: list[tuple[Any, ...]],
                                   gt_columns: list[tuple[Any, ...]]) -> bool:
        """
        Search a one-to-one mapping from ground-truth columns to generated columns
        under which both results hold the same multiset of rows.

        Raises _ColumnSearchBudgetExceeded when wrong guesses cost more than COLUMN_MATCH_MAX_CELLS.
        """
        n_rows = len(gt_columns[0]) if gt_columns else 0

        # Identical generated columns are interchangeable, so the search tries each
        # distinct column once and tracks how many copies are still unused.
        gen_vector_counts = Counter(gen_columns)
        distinct_gen = list(gen_vector_counts)
        unused_copies = [gen_vector_counts[vector] for vector in distinct_gen]

        # Candidates must hold the same multiset of values as the ground-truth column
        gen_value_counts = [Counter(vector) for vector in distinct_gen]
        candidates: list[list[int]] = []
        for gt_vector in gt_columns:
            gt_value_counts = Counter(gt_vector)
            cands = [k for k, counts in enumerate(gen_value_counts) if counts == gt_value_counts]
            if not cands:
                return False
            candidates.append(cands)

        # Map the most constrained ground-truth columns first
        n_gt = len(gt_columns)
        gt_order = sorted(range(n_gt), key=lambda i: len(candidates[i]))
        # A search without wrong guesses visits one node per depth 0..n_gt, and node
        # `depth` costs n_rows * (depth + 1) cells. That work is always allowed.
        cells_left = COLUMN_MATCH_MAX_CELLS + n_rows * (n_gt + 1) * (n_gt + 2) // 2

        def search(depth: int, gen_partial: list[tuple[Any, ...]], gt_partial: list[tuple[Any, ...]]) -> bool:
            nonlocal cells_left
            cells_left -= n_rows * (depth + 1)
            if cells_left < 0:
                raise _ColumnSearchBudgetExceeded()
            # Equal row multisets imply equal multisets for every subset of columns,
            # so a partial mapping that already differs cannot be completed.
            if Counter(gen_partial) != Counter(gt_partial):
                return False
            if depth == n_gt:
                return True

            gt_index = gt_order[depth]
            gt_next = [prefix + (value,) for prefix, value in zip(gt_partial, gt_columns[gt_index])]
            for k in candidates[gt_index]:
                if unused_copies[k] == 0:
                    continue
                unused_copies[k] -= 1
                gen_next = [prefix + (value,) for prefix, value in zip(gen_partial, distinct_gen[k])]
                if search(depth + 1, gen_next, gt_next):
                    return True
                unused_copies[k] += 1
            return False

        empty_rows: list[tuple[Any, ...]] = [() for _ in range(n_rows)]
        return search(0, empty_rows, empty_rows)

    def compare_query_results(self,
                              db_id: str,
                              predicted_sql: str,
                              ground_truth_sql: str,
                              predicted_time_limit: float | None = None) -> bool | None:
        """
        Compare results of two SQL queries using relaxed semantic equivalence.

        predicted_sql is treated as the generated query (can have more columns)
        ground_truth_sql is treated as the ground truth query; row order counts
        only if it has a top-level ORDER BY, and then not among rows that tie on every
        ORDER BY key (row_blocks). Floats match after rounding to
        FLOAT_SIGNIFICANT_DIGITS significant digits, and a text that spells a plain number
        equals that number (see _compare_results_relaxed).

        Args:
            predicted_time_limit: The time limit of the predicted query, for example the
                challengers' limit at generation. None uses the dataset's limit,
                which the reference query always uses.

        Returns:
            True if semantically equivalent, False if not. None if the result is unknown:
            a query failed to run, or the column search reached its work limit.
            Every caller counts None as no result, never as a match.
        """
        return self.compare_query_results_detailed(db_id, predicted_sql, ground_truth_sql, predicted_time_limit).result

    def compare_query_results_detailed(self,
                                       db_id: str,
                                       predicted_sql: str,
                                       ground_truth_sql: str,
                                       predicted_time_limit: float | None = None,
                                       timeout_retries: int = 0) -> QueryComparison:
        """
        Compare two queries as compare_query_results does, and say why the result is what it is.

        Args:
            predicted_time_limit: As in compare_query_results.
            timeout_retries: How many times a predicted query that runs out of time is executed
                again; the last execution counts. EX passes 1. The default 0 executes
                it once, as every comparison of the generation does.

        Returns:
            The result of compare_query_results, its status (see ComparisonStatus) and the
            elapsed time of the predicted execution that counted. A failing predicted query
            gives "timeout" or "error" also when the reference fails too.
        """
        predicted = self.execute_query_detailed(db_id=db_id, sql=predicted_sql, max_execution_time=predicted_time_limit)
        for _ in range(timeout_retries):
            if not predicted.timed_out:
                break
            predicted = self.execute_query_detailed(db_id=db_id, sql=predicted_sql,
                                                    max_execution_time=predicted_time_limit)
        reference = self.execute_query_detailed(db_id=db_id, sql=ground_truth_sql)
        if not predicted.ok:
            return QueryComparison(None, "timeout" if predicted.timed_out else "error", predicted.elapsed_seconds)
        if not reference.ok:
            return QueryComparison(None, "no_result", predicted.elapsed_seconds)
        ordered = _has_top_level_order_by(ground_truth_sql)
        result = self._compare_results_relaxed(
            predicted.columns, predicted.rows, reference.columns, reference.rows,
            row_order_matters=ordered,
            row_blocks=(self.row_blocks(db_id, ground_truth_sql, len(reference.rows), reference.rows, reference.columns)
                        if ordered else None),
        )
        status: ComparisonStatus = "no_result" if result is None else ("match" if result else "mismatch")
        return QueryComparison(result, status, predicted.elapsed_seconds)

    def row_blocks(self, db_id: str, sql: str, n_rows: int,
                   reference_rows: list[tuple[Any, ...]] | None = None,
                   reference_columns: list[str] | None = None) -> list[int] | None:
        """The block of each row of a reference's result, for EX's order rule (rule 5 of _compare_results_relaxed).

        Rows that tie on every key of the outer ORDER BY share a block. The blocks depend
        only on where the keys change, so they hold whatever order SQLite gives the tied
        rows. Keys are compared as EX compares values (_canonical_value), so keys that
        differ only by floating-point noise tie. None when the
        keys cannot be read (keyed_query gives None, or its query fails or returns another
        number of rows), or when the keyed query's rows, without the key columns, differ
        from reference_rows: sqlglot renders the SQL again, and a rendering that sorts
        differently, such as CAST(x AS DATE) as DATE(x), must not decide the blocks. Every
        row is then its own block, the strict order.

        A query that keyed_query cannot rewrite (a compound query, *, DISTINCT or an OFFSET)
        gets its blocks from its own result when every key names one of its result columns
        (result_column_key_positions, given reference_rows and reference_columns), so that tied
        rows may come in any order there too.
        """
        keyed = keyed_query(sql)
        if keyed is None and reference_rows is not None and reference_columns is not None:
            positions = result_column_key_positions(sql, reference_columns)
            if positions is None or len(reference_rows) != n_rows:
                return None
            return _blocks([tuple(_canonical_value(row[p]) for p in positions) for row in reference_rows])
        execution = self.execute_query_detailed(db_id=db_id, sql=keyed.sql) if keyed is not None else None
        if execution is None or not execution.ok or len(execution.rows) != n_rows:
            return None
        if reference_rows is not None and (_canonical_rows([row[:keyed.width] for row in execution.rows])  # type: ignore[union-attr]
                                           != _canonical_rows(reference_rows)):
            return None
        return _blocks([tuple(_canonical_value(row[p]) for p in keyed.key_positions) for row in execution.rows])  # type: ignore[union-attr]
