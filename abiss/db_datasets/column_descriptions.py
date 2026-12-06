"""Column descriptions of a database, in BIRD's format, for the schema prompt.

The format is BIRD's: a folder database_description/ next to the database file, with one CSV
file per table, named after the table, and the columns original_column_name, column_name,
column_description, data_format and value_description. A dataset that has no such folder,
such as Spider, simply has no descriptions, and its schema prompt is unchanged. Another
dataset supplies descriptions by writing this layout.

The files are used as the dataset ships them. BIRD's files mix encodings (UTF-8, UTF-8 with
a byte-order mark, Windows-1252), contain line breaks inside fields, and some entries are
wrong (for example, financial describes its dates as YYMMDD); the paper says so.

A column's line joins the expanded name (column_name) when it says more than the column name,
the description when it says more than the expanded name, and the value description, with
line breaks and repeated spaces collapsed. data_format is left out, because the CREATE TABLE
statement already gives the type. A column without any informative field gets no line.
"""
import csv
import io
import re
from hashlib import sha256
from pathlib import Path

DESCRIPTION_FOLDER = "database_description"


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def _clean(text: str | None) -> str:
    """The text on one line: each bullet "•", which starts a list item in BIRD's value
    descriptions, and each run of whitespace become one space."""
    return re.sub(r"\s+", " ", (text or "").replace("•", " ")).strip()


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def description_text(column: str, name: str, description: str, values: str) -> str | None:
    """One column's description, or None when no field says more than the column name.

    The schema prompt puts the column's name, as the table spells it, in front of it.
    """
    column, name, description, values = _clean(column), _clean(name), _clean(description), _clean(values)
    parts = []
    if name and _letters(name) != _letters(column):
        parts.append(name)
    if description and _letters(description) not in {_letters(name), _letters(column)}:
        parts.append(description)
    text = ". ".join(parts)
    if values:
        text = f"{text}. Values: {values}" if text else f"Values: {values}"
    return text or None


def load_column_descriptions(db_folder: str | Path) -> dict[str, dict[str, str]]:
    """The descriptions of one database, by table and column name in lower case.

    Returns an empty dictionary when the database has no description folder.
    """
    folder = Path(db_folder) / DESCRIPTION_FOLDER
    descriptions: dict[str, dict[str, str]] = {}
    if not folder.is_dir():
        return descriptions
    for path in sorted(folder.glob("*.csv")):
        lines: dict[str, str] = {}
        for row in csv.DictReader(io.StringIO(_read_text(path))):
            row = {(key or "").strip(): value for key, value in row.items()}
            column = _clean(row.get("original_column_name"))
            if not column:
                continue
            text = description_text(column, row.get("column_name") or "", row.get("column_description") or "",
                                    row.get("value_description") or "")
            if text:
                lines[column.lower()] = text
        descriptions[path.stem.lower()] = lines
    return descriptions


def column_descriptions_sha256(db_folder: str | Path) -> str | None:
    """The sha256 of the database's description files, in name order, or None when it has none.

    The run metadata records it next to the database file's hash, because the descriptions
    are part of every prompt that shows the schema.
    """
    folder = Path(db_folder) / DESCRIPTION_FOLDER
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    if not files:
        return None
    digest = sha256()
    for path in files:
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()
