"""The result of a query as the judges of Stages 3, 4, 7 and 9 see it.

Stage 9 shows it through the question section that it shares with Stage 3.

A judge that decides whether a query answers a question needs more than a few bare rows. A
"top 10%" that keeps 3 rows, or "every account" that returns 682 of 4,500 accounts, shows
only in the size of the result and of the tables that it reads. So the preview gives the
result's column names, its row count, its first rows, and the row count of each table that
the query reads. Only the validators see it: the tested systems never see a result preview.
"""
from db_datasets.db_dataset import DBDataset, tables_read

PREVIEW_ROWS = 5
# A text value longer than this is cut, with its full length noted, and so is a binary value
# longer than this many bytes. Without the cut, a reference such as `SELECT * FROM "Match"`
# (european_football_2, eight XML columns) can give a judge's prompt longer than the model's
# context, which stops the run.
PREVIEW_CELL_CHARS = 100


def _cut(value):
    if isinstance(value, str) and len(value) > PREVIEW_CELL_CHARS:
        return f"{value[:PREVIEW_CELL_CHARS]}… ({len(value):,} characters)"
    # The paper's databases hold no binary values, so this cut applies only to other databases
    if isinstance(value, bytes) and len(value) > PREVIEW_CELL_CHARS:
        return f"{value[:PREVIEW_CELL_CHARS]!r}… ({len(value):,} bytes)"
    return value


def _rows_text(rows: list[tuple]) -> str:
    return str([tuple(_cut(value) for value in row) for row in rows])


def result_preview(db: DBDataset, db_id: str, sql: str, max_execution_time: float | None = None) -> str | None:
    """The query's result for a judge: its row count, column names and first rows, and the sizes of the tables it reads.

    A text value longer than PREVIEW_CELL_CHARS is shown cut, with its full length, so that one
    wide table cannot push a judge's prompt beyond the context. max_execution_time is the time
    limit of the query; None uses the dataset's limit. Returns
    None when the query does not run, so that the caller keeps its own text for that case.
    """
    execution = db.execute_query_detailed(db_id=db_id, sql=sql, max_execution_time=max_execution_time)
    if not execution.ok:
        return None
    count = len(execution.rows)
    text = f"**Query Execution Results:** {count:,} {'row' if count == 1 else 'rows'} with the columns " \
           f"{', '.join(execution.columns)}"
    if count > PREVIEW_ROWS:
        text += f". The first {PREVIEW_ROWS} rows: {_rows_text(execution.rows[:PREVIEW_ROWS])}"
    elif count:
        text += f": {_rows_text(execution.rows)}"
    text += "\n"
    sizes = []
    # A query that does not parse gives no sizes (tables_read returns None)
    for table in tables_read(sql) or []:
        quoted = table.replace('"', '""')
        size = db.execute_query_detailed(db_id=db_id, sql=f'SELECT COUNT(*) FROM "{quoted}"')
        if size.ok and size.rows:
            sizes.append(f"{table} {size.rows[0][0]:,} rows")
    if sizes:
        text += f"**Sizes of the tables that the query reads:** {', '.join(sizes)}\n"
    return text
