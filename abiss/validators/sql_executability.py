"""Stage 2: the reference SQL of a question must not read the current date or time, it must run
within the reference time limit and return rows with at least one value that is not NULL, it
must return at most 25 columns and must not average or sum a column whose values are words,
its SQL must fix which rows it returns, and the two meanings of an ambiguous question must
have references whose results EX tells apart."""
import logging
import re
from collections import Counter

import sqlglot
from sqlglot import exp

from validators.validator import Validator
from dataset_dataclasses.council_tracking import EVENT_REFERENCE_SQL_FAILED, EVENT_SAME_RESULTS, StageEvent, StageResult
from dataset_dataclasses.question import Question, QuestionUnanswerable
from db_datasets.db_dataset import (REFERENCE_SQL_TIME_LIMIT_SECONDS, DBDataset, _canonical_rows, _canonical_value,
                                     keyed_query, result_has_values)
from db_datasets.sql_clock import reads_the_clock
from tqdm import tqdm

logger = logging.getLogger(__name__)

# A reference may return at most this many columns. EX requires an
# answer to contain every column of the reference, and no user asks for a table this wide, such
# as SELECT * over european_football_2's Match (115 columns).
MAX_REFERENCE_COLUMNS = 25

# A column holds words when at least this share of its sampled non-empty values are texts that
# do not spell a number. SQLite reads such a text as 0 in AVG and SUM, so the result means nothing.
WORD_SHARE = 0.8
WORD_SAMPLE_ROWS = 200
_NUMBER = re.compile(r"\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*")

# How far past a LIMIT the check for rows left open looks for rows that tie at the cut. A tie
# that runs on beyond this many rows is still found: only rows past it go unseen.
TIE_LOOKAHEAD_ROWS = 1000


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_columns(db: DBDataset, db_id: str, table: str) -> set[str]:
    execution = db.execute_query_detailed(db_id=db_id, sql=f"SELECT * FROM {_quote(table)} LIMIT 0")
    return {column.lower() for column in execution.columns} if execution.ok else set()


def _column_holds_words(db: DBDataset, db_id: str, table: str, column: str) -> bool:
    execution = db.execute_query_detailed(
        db_id=db_id, sql=f"SELECT {_quote(column)} FROM {_quote(table)} WHERE {_quote(column)} IS NOT NULL "
                         f"LIMIT {WORD_SAMPLE_ROWS}")
    if not execution.ok:
        return False
    values = [row[0] for row in execution.rows if not (isinstance(row[0], str) and not row[0].strip())]
    if not values:
        return False
    words = sum(1 for value in values if isinstance(value, str) and not _NUMBER.fullmatch(value))
    return words >= WORD_SHARE * len(values)


def aggregated_column_of_words(db: DBDataset, db_id: str, sql: str) -> str | None:
    """Return "table.column" when the query averages or sums a column whose values are words, else None.

    Only a bare column inside AVG or SUM counts (DISTINCT included): an argument that the query
    converts or computes, such as a CAST, is the query's own choice. A column is looked up in
    every table of the query that its qualifier (alias or table name) names, or, without a
    qualifier, in every table of the query, and only a table that has the column counts. The
    same alias may name different tables in different parts of a query, and a table without
    the column would turn the quoted name into a text literal of words. A
    column of a CTE or subquery is not checked. SQL that does not parse gives None, so the
    rule never removes a question by mistake. A table whose columns cannot be read counts as
    a table without the column, and a column whose values cannot be read counts as a column
    without words. None of these cases is logged.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    if tree is None:
        return None
    ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    tables: dict[str, set[str]] = {}
    for table in tree.find_all(exp.Table):
        if table.name and table.name.lower() not in ctes:
            tables.setdefault(table.alias_or_name.lower(), set()).add(table.name)
            tables.setdefault(table.name.lower(), set()).add(table.name)
    for node in tree.find_all(exp.Avg, exp.Sum):
        argument = node.this
        if isinstance(argument, exp.Distinct) and len(argument.expressions) == 1:
            argument = argument.expressions[0]
        if not isinstance(argument, exp.Column) or not argument.name:
            continue
        if argument.table:
            candidates = tables.get(argument.table.lower(), set())
        else:
            candidates = set().union(*tables.values())
        owners = [name for name in sorted(candidates) if argument.name.lower() in _table_columns(db, db_id, name)]
        if owners and all(_column_holds_words(db, db_id, owner, argument.name) for owner in owners):
            return f"{owners[0]}.{argument.name}"
    return None


def rows_left_open(db: DBDataset, db_id: str, sql: str) -> str | None:
    """Why a reference's SQL does not fix the rows it returns, or None.

    EX can score an answer only against rows that the reference's SQL defines, so the
    reference must not leave them to SQLite. Two things leave them open. A LIMIT can cut
    through rows that tie on every key of the outer ORDER BY, so that SQLite picks which
    of them stay, as in "the most recent attribute entry" when nine entries share the
    latest date. Tied rows that look the same in the result leave nothing open. And a part
    of the query can depend on the order in which SQLite reads the tables, such as a LIMIT
    without ORDER BY, or a bare column beside COUNT; its rows then change when SQLite reads
    every table backwards (PRAGMA reverse_unordered_selects). Ties inside an
    ordered result leave no row open, because EX accepts them in any order. A query whose
    keys cannot be read, or that fails on the reversed connection, is not judged open.

    Some ties are not checked. SQLite orders tied rows the
    same way after a sort, a GROUP BY or a MIN or MAX however it reads the tables, so the
    reversed read cannot expose a tie inside a window function's ORDER BY (ROW_NUMBER,
    NTILE, LAG, a ROWS frame), a bare column beside GROUP BY or beside a tied MIN or MAX,
    or a LIMIT inside a subquery. A LIMIT is checked only when keyed_query can read the
    ORDER BY keys, so not in a DISTINCT, SELECT *, compound or OFFSET query, and only when the
    rewritten query keeps the reference's own rows. A check of these would have to rewrite the
    SQL in another way.
    """
    forward = db.execute_query_detailed(db_id=db_id, sql=sql)
    keyed = keyed_query(sql, extra_rows=TIE_LOOKAHEAD_ROWS)
    if keyed is not None and keyed.limit:
        execution = db.execute_query_detailed(db_id=db_id, sql=keyed.sql)
        rows = execution.rows if execution.ok else []
        # sqlglot's rendering of a key can give other values, as CAST(d AS DATE) rendered as
        # DATE(d) does, so the keys count only when the rewritten query keeps the reference's rows
        faithful = forward.ok and (Counter(_canonical_rows([row[:keyed.width] for row in rows[:keyed.limit]]))
                                   == Counter(_canonical_rows(forward.rows)))
        if faithful and len(rows) > keyed.limit:
            # Keys and rows compare as EX compares values, so float noise is a tie
            def key(row: tuple) -> tuple:
                return tuple(_canonical_value(row[p]) for p in keyed.key_positions)
            boundary = key(rows[keyed.limit - 1])
            tied = {tuple(_canonical_value(value) for value in row[:keyed.width]) for row in rows if key(row) == boundary}
            if key(rows[keyed.limit]) == boundary and len(tied) > 1:
                return (f"keeps {keyed.limit} rows, but its LIMIT cuts through rows that tie on the ORDER BY, "
                        f"so SQLite picks which of them it returns")
    backward = db.execute_query_detailed(db_id=db_id, sql=sql, reversed_scans=True)
    if forward.ok and backward.ok and Counter(_canonical_rows(forward.rows)) != Counter(_canonical_rows(backward.rows)):
        return "returns other rows when SQLite reads the tables in another order"
    return None


def why_meanings_not_distinct(db: DBDataset, members: list[QuestionUnanswerable]) -> str | None:
    """Return why the meanings of one ambiguous question cannot be scored apart, or None if they can.

    EX compares results, so each meaning's reference, used as an answer, must fail the other
    meaning's reference. Otherwise the answer for one meaning would also score as the answer
    for the other, and the question would not show whether a system resolved the ambiguity.
    The comparator is asymmetric (extra predicted columns are allowed, and the row-order rule
    comes from the reference), so both directions are checked. A comparison without a result,
    because a query failed or the column search reached its work limit, also removes the pair.
    """
    for left_pos, left in enumerate(members):
        for right in members[left_pos + 1:]:
            for predicted, reference in ((left, right), (right, left)):
                equivalent = db.compare_query_results(
                    db_id=left.db_id,
                    predicted_sql=predicted.sql,  # type: ignore[arg-type]
                    ground_truth_sql=reference.sql,  # type: ignore[arg-type]
                )
                if equivalent is None:
                    return ("the reference results could not be compared: a query failed, "
                            "or the comparison reached its work limit")
                if equivalent:
                    return (f"results are equivalent under the EX comparator "
                            f"(prediction {predicted.sql!r}, reference {reference.sql!r})")
    return None


class SQLExecutability(Validator):
    """Stage 2: keeps a question only if its reference SQL runs within the time limit and returns rows, and the meanings of an ambiguous question only if EX tells their references apart.

    A reference that reads the current date or time (reads_the_clock), such as
    date('now', '-5 years') or CURRENT_DATE, is removed before it runs: its rows can change
    from day to day, so it cannot be a stable answer key. The other meaning of an ambiguous
    question then leaves with it through the generator's pair rule.

    A result whose values are all NULL counts as empty. An aggregate over a
    filter that matches nothing returns one NULL row, and every query whose filter also
    matches nothing returns the same row, so EX and the challenger stages would score such
    a query as correct. A zero still counts as a value, because it can be the true answer.

    For the same reason, a reference must not average or sum a column whose values are words
    (aggregated_column_of_words): SQLite reads each word as 0, so the result is a number
    that answers nothing, such as an average defensive work rate of 0.04. A reference
    must also return at most MAX_REFERENCE_COLUMNS (25) columns, because EX requires an answer
    to contain every column of the reference. And its SQL must fix which
    rows it returns (rows_left_open): a LIMIT that cuts through
    tied rows, or rows that depend on the order in which SQLite reads the tables, would let
    a correct answer fail by chance. Ties inside an ordered result are not removed, because
    EX accepts tied rows in any order.

    The time limit is REFERENCE_SQL_TIME_LIMIT_SECONDS (1.5 seconds), half of the scoring
    limit. A reference query that does not finish within it could make the
    question unsolvable on a slower benchmark machine, for reasons unrelated to the model.
    Only this stage applies the shorter limit. Later stages run reference SQL with
    the dataset's limit, the scoring limit, so that timing noise cannot remove a question
    there, also in a resumed run whose result cache is empty.

    The stage then compares the two references of every ambiguous question whose meanings
    both passed the first check (why_meanings_not_distinct). Each meaning's reference,
    used as an answer, must fail the other meaning's reference under the EX comparator, so
    two rankings that differ only in the order of tied rows cannot be told apart. This
    check needs only the references, so it runs here, before any council stage, and a pair
    that fails it costs no model call. Its queries run with the dataset's limit, the scoring
    limit, as a system's answer would be scored. A pair with a failed reference is not
    compared, because the generator's pair rule removes its other meaning, so each
    removal has one reason. Each meaning of a pair that fails the comparison has an event of
    kind "interpretations_not_distinct".
    """

    stage_name = "sql_executability"

    def __init__(self, db: DBDataset) -> None:
        self.db: DBDataset = db

    def validate(self, questions: list[Question]) -> StageResult:
        valids: list[bool] = []
        events: list[StageEvent] = []
        for question in tqdm(questions, desc="SQL Executability Validation"):
            if reads_the_clock(question.sql):
                reason = "reads the current date or time, so its rows can change from day to day"
                logger.info("[SQLExecutability] Removing question (db_id=%s): reference SQL %s | %r",
                            question.db_id, reason, question.question)
                valids.append(False)
                events.append(StageEvent.for_question(EVENT_REFERENCE_SQL_FAILED, question,
                                                      detail=f"reference SQL {reason}"))
                continue
            execution = self.db.execute_query_detailed(db_id=question.db_id, sql=question.sql,
                                                       max_execution_time=REFERENCE_SQL_TIME_LIMIT_SECONDS)
            # Rows count only when at least one of their values is not NULL
            has_values: bool = execution.ok and result_has_values(execution.rows)
            too_wide = has_values and len(execution.columns) > MAX_REFERENCE_COLUMNS
            words_column = (aggregated_column_of_words(self.db, question.db_id, question.sql)
                            if has_values and not too_wide else None)
            left_open = (rows_left_open(self.db, question.db_id, question.sql)
                         if has_values and not too_wide and words_column is None else None)
            if has_values and not too_wide and words_column is None and left_open is None:
                valids.append(True)
                continue
            if too_wide:
                reason = f"returns {len(execution.columns)} columns, more than the limit of {MAX_REFERENCE_COLUMNS}"
            elif words_column is not None:
                reason = f"averages or sums the column {words_column}, whose values are words, not numbers"
            elif left_open is not None:
                reason = left_open
            elif execution.timed_out:
                reason = f"did not finish within the time limit of {REFERENCE_SQL_TIME_LIMIT_SECONDS:g} seconds"
            elif not execution.ok:
                reason = f"error: {execution.error}"
            elif execution.rows:
                reason = "returned only NULL values"
            else:
                reason = "returned no rows"
            # Timeouts are the case of a reference that a slower machine could not run in time,
            # so they are logged where they are always seen
            log = logger.warning if execution.timed_out else logger.info
            log("[SQLExecutability] Removing question (db_id=%s): reference SQL %s | %r",
                question.db_id, reason, question.question)
            valids.append(False)
            events.append(StageEvent.for_question(EVENT_REFERENCE_SQL_FAILED, question,
                                                  detail=f"reference SQL {reason}"))
        self._remove_meanings_not_distinct(questions, valids, events)
        return StageResult(
            stage_name=self.stage_name,
            validities=valids,
            events=events,
        )

    def _remove_meanings_not_distinct(self, questions: list[Question], valids: list[bool],
                                      events: list[StageEvent]) -> None:
        """Remove both meanings of each ambiguous question whose references EX cannot tell apart.

        valids and events are the per-reference results, which this method extends in place.
        """
        groups: dict[str | None, list[int]] = {}
        for i, question in enumerate(questions):
            if isinstance(question, QuestionUnanswerable):
                groups.setdefault(question.ambiguity_group_id, []).append(i)
        for group_id, indices in groups.items():
            if not all(valids[i] for i in indices):
                # The pair rule removes the other meaning, so the pair keeps one reason
                continue
            reason = why_meanings_not_distinct(self.db, [questions[i] for i in indices])  # type: ignore[misc]
            if reason is None:
                continue
            for i in indices:
                valids[i] = False
                logger.info("[SQLExecutability] Removing group %s: %s | %r", group_id, reason, questions[i].question)
                events.append(StageEvent.for_question(EVENT_SAME_RESULTS, questions[i], detail=reason))
