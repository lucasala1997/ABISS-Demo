"""Read-only access to the SQLite databases of the items.

The database root of each dataset comes from a machine file, the same TOML file that the
benchmark reads (configs/machine.example.toml): its [databases] table maps each dataset name to a
folder with one <db_id>/<db_id>.sqlite per database. The coordinator commands take it with
--machine, and the Streamlit app reads the file that the environment variable ABISS_MACHINE_FILE
names. Without a machine file, the tool reads the databases from an annotator package's own
data/ folder.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import time

# The folder that holds annotation_tool/: the repository, or the root of an annotator's package.
ROOT = Path(__file__).resolve().parents[1]
MACHINE_ENV = 'ABISS_MACHINE_FILE'
PLACEHOLDER = '__SET_ME__'
# Where a package keeps each dataset's databases, under its root.
PACKAGE_FOLDERS = {'bird_dev': 'data/databases/bird_dev/dev_databases',
                   'spider_test': 'data/databases/spider_test/test_databases'}
DISPLAY_NAMES = {'bird_dev': 'BIRD', 'spider_test': 'Spider'}
# The read actions that the benchmark's own read-only authorizer allows.
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
# The database roots in use: set by use_machine_file, or None for the environment or the package layout.
ROOTS = None


def read_machine_file(path):
    """The [databases] table of a machine file, as {dataset: root}; a relative root is read from the file's folder."""
    import tomllib  # Python 3.11 or newer; an annotator's package never reads a machine file
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f'Cannot read the machine file {path}: {exc}') from exc
    databases = data.get('databases')
    if not isinstance(databases, dict) or not databases:
        raise ValueError(f'{path}: the machine file needs a [databases] table with the root of each dataset')
    roots = {}
    for name, root in databases.items():
        if not isinstance(root, str) or not root or PLACEHOLDER in root:
            raise ValueError(f"{path}: set the database root of '{name}' in the [databases] table")
        roots[name] = (path.resolve().parent / root).resolve()
    return roots


def use_machine_file(path):
    """Read the database roots from this machine file from now on."""
    global ROOTS
    ROOTS = read_machine_file(path)


def database_roots():
    """The database root of each dataset: the machine file in use, else ABISS_MACHINE_FILE, else the package's data/."""
    if ROOTS is not None:
        return ROOTS
    if os.environ.get(MACHINE_ENV):
        return read_machine_file(os.environ[MACHINE_ENV])
    return {name: ROOT / folder for name, folder in PACKAGE_FOLDERS.items()}


def display_name(dataset):
    return DISPLAY_NAMES.get(dataset, dataset)


def database_file(dataset, db_id):
    """The SQLite file of one database of a dataset."""
    roots = database_roots()
    if dataset not in roots:
        raise ValueError(f'No database root for the dataset {dataset!r}: add it to the [databases] table '
                         'of the machine file')
    root = Path(roots[dataset]).resolve()
    path = (root / db_id / f'{db_id}.sqlite').resolve()
    if not path.is_relative_to(root):
        raise ValueError('Invalid database ID')
    return path


@contextmanager
def connection(path, timeout=3):
    path = Path(path).resolve(strict=True)
    db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True, timeout=timeout)
    try:
        db.execute('PRAGMA query_only=ON')
        deadline = time.monotonic() + timeout
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        yield db
    finally:
        db.close()


def unique_columns(columns):
    used, result = set(), []
    for col in columns:
        name, n = col, 1
        while name in used:
            name = f'{col}_{n}'
            n += 1
        result.append(name)
        used.add(name)
    return result


def preview(path, sql, limit=5, timeout=3):
    """Run a query read-only and return its first rows, for the annotator's query box."""
    try:
        with connection(path, timeout) as db:
            db.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in READ_ACTIONS else sqlite3.SQLITE_DENY)
            cursor = db.execute(sql)
            if cursor.description is None:
                raise ValueError('Only read-only queries with result columns can be previewed')
            rows = cursor.fetchmany(limit + 1)
            return {'columns': unique_columns([col[0] for col in cursor.description]),
                    'rows': rows[:limit], 'truncated': len(rows) > limit, 'error': None}
    except (OSError, sqlite3.Error, ValueError) as exc:
        return {'columns': [], 'rows': [], 'truncated': False, 'error': str(exc)}


def execute(path, sql, timeout=3.0):
    """Run one query read-only and return all its rows, as the benchmark's DBDataset.execute_query does.

    The connection is read-only and immutable, the authorizer allows only reading, and the
    query stops after `timeout` seconds of wall-clock time, counted from its start. The result
    holds the column names, every row, and SQLite's message when the query failed (then the
    columns and rows are None).
    """
    try:
        with connection(path, timeout) as db:
            db.set_authorizer(lambda action, *args: sqlite3.SQLITE_OK if action in READ_ACTIONS else sqlite3.SQLITE_DENY)
            start = time.monotonic()
            db.set_progress_handler(lambda: int(time.monotonic() - start > timeout), 1000)
            cursor = db.execute(sql)
            rows = cursor.fetchall()
            columns = [col[0] for col in cursor.description] if cursor.description else []
            return {'columns': columns, 'rows': rows, 'error': None}
    except (sqlite3.Error, sqlite3.Warning, ValueError) as exc:
        return {'columns': None, 'rows': None, 'error': str(exc)}


def as_prompt_text(rows):
    """Write each value as the systems' schema prompt does, with str()."""
    return [[str(value) for value in row] for row in rows]


def schema(path, rows=5):
    """Each table's columns, foreign keys, CREATE TABLE text and first rows, in the database's table order."""
    with connection(path) as db:
        tables = db.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        result = {}
        for table, ddl in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            columns = db.execute(f'PRAGMA table_info({quoted})').fetchall()
            fks = db.execute(f'PRAGMA foreign_key_list({quoted})').fetchall()
            result[table] = {'columns': [(col[1], col[2]) for col in columns],
                             'foreign_keys': [dict(from_column=fk[3], to_table=fk[2], to_column=fk[4]) for fk in fks],
                             'ddl': ddl,
                             'example': db.execute(f'SELECT * FROM {quoted} LIMIT ?', (rows,)).fetchall()}
        return result


def description_block(columns, texts):
    """A table's column descriptions as the systems' schema prompt writes them after CREATE TABLE.

    The same text as _description_block in db_datasets/sql_schema_prompts.py: one line per
    described column, in the table's column order, inside one SQL comment, or '' when the table
    has no description. `texts` maps lower-case column names to their descriptions.
    """
    lines = [f'{column}: {texts[column.lower()]}' for column in columns if column.lower() in texts]
    if not lines:
        return ''
    return ' \n /* \n Column descriptions: \n ' + ' \n '.join(lines) + ' \n */'
