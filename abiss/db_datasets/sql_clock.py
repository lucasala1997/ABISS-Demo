"""Whether a query reads the current date or time.

Stage 2 of the generation removes a reference that reads the clock, and the benchmark leaves out a
question whose reference reads it, with this one check.
"""
import logging

import sqlglot
from sqlglot.tokens import TokenType

logger = logging.getLogger(__name__)


# SQLite's date and time functions, whose time value 'now' reads the clock, and the keywords
# that read it
_CLOCK_FUNCTIONS: frozenset[str] = frozenset(
    {"date", "time", "datetime", "julianday", "strftime", "unixepoch", "timediff"})
_CLOCK_KEYWORDS: frozenset[TokenType] = frozenset(
    {TokenType.CURRENT_DATE, TokenType.CURRENT_TIME, TokenType.CURRENT_TIMESTAMP})
# The tokens of the time value 'now': a string, or a double-quoted name, which SQLite reads as a
# string when no column has that name
_TIME_VALUE_TOKENS: frozenset[TokenType] = frozenset({TokenType.STRING, TokenType.IDENTIFIER})
# How many arguments a call takes before its time value. SQLite uses 'now' when the time value is
# missing, so date() and strftime('%Y') read the clock. timediff has no default time value.
_ARGUMENTS_BEFORE_TIME_VALUE: dict[str, int] = {
    "date": 0, "time": 0, "datetime": 0, "julianday": 0, "unixepoch": 0, "strftime": 1}


def reads_the_clock(sql: str) -> bool:
    """Whether a query reads the current date or time, so that its rows can change from day to day.

    Such a query cannot be a stable answer key. Stage 2 of the generation removes a reference
    that reads the clock (validators/sql_executability.py), and the benchmark leaves out a
    question whose reference reads it (benchmarks/run_setup.leave_out_clock_references).

    A query reads the clock through the time value 'now' as an argument of one of SQLite's
    date and time functions (_CLOCK_FUNCTIONS), such as datetime('now'), strftime('%Y', 'now')
    or date("now") with double quotes, through a call of such a function without a time value, which SQLite
    reads as 'now', such as date() or strftime('%Y'), or through CURRENT_DATE, CURRENT_TIME or
    CURRENT_TIMESTAMP. The
    check reads sqlglot's tokens, as _has_top_level_order_by in db_datasets/db_dataset.py does: the tokens tell a string
    from a name or a comment and keep each function's name as written, while sqlglot's parse
    tree gives some of these functions classes that depend on its version and on the number
    of arguments. So status = 'now' and datetime(event_date) do not read the clock. A query
    that cannot be tokenized is logged and counts as not reading the clock.
    """
    try:
        tokens = sqlglot.tokenize(sql, read="sqlite")
    except Exception:
        logger.warning("Could not tokenize reference SQL for the clock check: %s", sql)
        return False
    # Each open parenthesis, innermost last: its function (None for a parenthesis without one) and
    # the number of arguments seen so far
    calls: list[list] = []
    previous: str | None = None
    for token in tokens:
        if token.token_type in _CLOCK_KEYWORDS:
            return True
        if token.token_type == TokenType.R_PAREN and calls:
            function, arguments = calls.pop()
            if arguments == _ARGUMENTS_BEFORE_TIME_VALUE.get(function, -1):
                return True
        else:
            if calls and token.token_type != TokenType.COMMA and calls[-1][1] == 0:
                calls[-1][1] = 1
            elif calls and token.token_type == TokenType.COMMA:
                calls[-1][1] += 1
            if token.token_type == TokenType.L_PAREN:
                calls.append([previous, 0])
            elif (token.token_type in _TIME_VALUE_TOKENS and token.text.lower() == "now"
                  and calls and calls[-1][0] in _CLOCK_FUNCTIONS):
                return True
        previous = token.text.lower() if token.token_type != TokenType.STRING else None
    return False
