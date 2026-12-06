"""Information-policy check for simulated-user answers.

The simulated user must answer in plain language. find_leakage applies this rule to every
answer, a leaking answer is sampled again, and after three leaking tries the next member of
the turn's drawn order answers (users/simulated_user.py). The
check flags only clear leaks, so that ordinary words that happen to be column names
("name", "date") never trigger it. It looks for four patterns:

- SQL keywords written in capitals (SELECT, FROM, WHERE, JOIN, GROUP BY, ORDER BY,
  HAVING, DISTINCT) and aggregate calls such as COUNT(;
- ``table.column`` references whose two parts are a table name and a column name
  of the database;
- identifiers with an underscore that equal a table or column name of the database;
- table or column names with an internal capital and at least five characters, such
  as ``edhrecRank``, written exactly as the database writes them. Plain words
  such as "name" and short terms such as "IgG" stay allowed.
"""

from dataclasses import dataclass
from functools import lru_cache
import re

from db_datasets.db_dataset import DBDataset
from db_datasets.sql_schema_prompts import open_read_only_connection, quote_identifier


@dataclass(frozen=True)
class SchemaNames:
    """Table and column names of one database.

    ``tables`` and ``columns`` hold the names in lower case. ``exact_names`` holds every
    table and column name as the database writes it, for the case-sensitive pattern.
    """
    tables: frozenset[str]
    columns: frozenset[str]
    exact_names: frozenset[str] = frozenset()


# No names: only the keyword pattern applies. Tests without database files use it.
EMPTY_SCHEMA = SchemaNames(tables=frozenset(), columns=frozenset())

_SQL_KEYWORDS = re.compile(r"\b(SELECT|FROM|WHERE|JOIN|GROUP BY|ORDER BY|HAVING|DISTINCT)\b")
_AGGREGATE_CALLS = re.compile(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(")
_DOTTED_NAMES = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")
_UNDERSCORE_NAMES = re.compile(r"\b[A-Za-z0-9]*_[A-Za-z0-9_]*\b")
# A capital letter right after a letter or a digit, as in camelCase names
_INTERNAL_CAPITAL = re.compile(r"[A-Za-z0-9][A-Z]")
_MIN_EXACT_NAME_LENGTH = 5


def read_schema_names(db_path: str) -> SchemaNames:
    """Read the table and column names of one SQLite database file."""
    conn = open_read_only_connection(db_path)
    try:
        tables = [
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            if row[0] != "sqlite_sequence"
        ]
        columns: set[str] = set()
        for table in tables:
            for row in conn.execute(f"PRAGMA table_info({quote_identifier(table)})"):
                columns.add(row[1])
    finally:
        conn.close()
    return SchemaNames(
        tables=frozenset(table.lower() for table in tables),
        columns=frozenset(column.lower() for column in columns),
        exact_names=frozenset(tables) | frozenset(columns),
    )


def schema_names_for(db: DBDataset, db_id: str) -> SchemaNames:
    """Schema names of a benchmark database.

    A missing or unreadable database file raises, because without its names three of
    the four patterns of this module would silently stop working.
    """
    return read_schema_names(db.db_path(db_id))


@lru_cache(maxsize=64)
def _exact_name_pattern(exact_names: frozenset[str]) -> re.Pattern[str] | None:
    """Pattern that finds, case-sensitively, the names with an internal capital and at least
    five characters, each as a whole word. None when the schema has no such name."""
    names = sorted(
        (
            name for name in exact_names
            if len(name) >= _MIN_EXACT_NAME_LENGTH and _INTERNAL_CAPITAL.search(name)
        ),
        key=len,
        reverse=True,
    )
    if not names:
        return None
    alternatives = "|".join(re.escape(name) for name in names)
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{alternatives})(?![A-Za-z0-9_])")


def find_leakage(answer: str, schema: SchemaNames) -> list[str]:
    """Return a description of each leak in an answer, or an empty list if it is clean.

    Each distinct finding is listed once, in order of appearance within its pattern.
    """
    violations: list[str] = []

    def add(finding: str) -> None:
        if finding not in violations:
            violations.append(finding)

    for match in _SQL_KEYWORDS.finditer(answer):
        add(f"SQL keyword {match.group(1)}")
    for match in _AGGREGATE_CALLS.finditer(answer):
        add(f"SQL function {match.group(1)}(")
    for match in _DOTTED_NAMES.finditer(answer):
        table, column = match.group(1), match.group(2)
        if table.lower() in schema.tables and column.lower() in schema.columns:
            add(f"table.column reference {match.group(0)}")
    for match in _UNDERSCORE_NAMES.finditer(answer):
        name = match.group(0)
        if name.lower() in schema.tables or name.lower() in schema.columns:
            add(f"database name {name}")
    exact_pattern = _exact_name_pattern(schema.exact_names)
    if exact_pattern is not None:
        for match in exact_pattern.finditer(answer):
            add(f"database name {match.group(0)}")
    return violations
