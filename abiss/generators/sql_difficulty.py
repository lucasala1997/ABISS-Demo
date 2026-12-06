"""The difficulty level that a query's SQL shows, by a keyword approximation of the criteria
that the generation prompt states.

The generator sets each question's measured difficulty with classify_sql_difficulty after Phase 2.
"""
import re
from dataset_dataclasses.question import QuestionDifficulty


# String literals, quoted identifiers and comments, matched left to right so that a quote
# inside a comment, or a dash inside a string, is read correctly.
_LITERALS_AND_COMMENTS = re.compile(
    r"'(?:[^']|'')*'"        # string literal
    r'|"(?:[^"]|"")*"'       # double-quoted identifier
    r"|`[^`]*`"              # backtick identifier
    r"|\[[^\]]*\]"            # bracketed identifier
    r"|--[^\n]*"             # line comment
    r"|/\*.*?(?:\*/|$)",      # block comment
    re.DOTALL,
)


# Prefix of a quoted name after masking. It makes the name one word that no keyword rule
# reads, also when the name itself is a keyword such as "Union".
_QUOTED_NAME_PREFIX = "Q_"


def _mask_literals_and_comments(sql: str) -> str:
    """Hide the text of literals, quoted names and comments from the keyword rules.

    Words inside strings (e.g. 'WITH ... UNION') or comments are not SQL features, and
    parentheses or spaces inside quoted names (e.g. "Percent (%) Eligible") would upset
    the parenthesis rules. Strings become '' and comments a space. A quoted name (or a
    double-quoted string, which SQLite also accepts) becomes "Q_" plus its letters and
    digits, with other characters replaced by "_": the prefix stops a name such as
    "Union" from reading as a keyword, and the same name still reads the same for the
    self-join rule.
    """
    def replace(match: re.Match) -> str:
        text = match.group(0)
        if text.startswith("'"):
            return "''"
        if text.startswith(("--", "/*")):
            return " "
        return '"' + _QUOTED_NAME_PREFIX + re.sub(r"\W", "_", text[1:-1]) + '"'
    return _LITERALS_AND_COMMENTS.sub(replace, sql)


# "name AS (", "name AS MATERIALIZED (" or "name AS NOT MATERIALIZED (" opens a CTE body
_CTE_BODY_OPENING = r"\bAS(?:\s+(?:NOT\s+)?MATERIALIZED)?\s*\("


def _subquery_depths(sql_normalized: str) -> list[int]:
    """Return the nesting level of each parenthesised SELECT that is a subquery.

    The body of a CTE ("name AS (SELECT ...)") is a named query, not a subquery, so it
    does not count and does not add a level.
    """
    depths: list[int] = []
    open_parens: list[bool] = []  # one entry per open parenthesis: does it open a subquery?
    for match in re.finditer(r"[()]", sql_normalized):
        if match.group() == ")":
            if open_parens:
                open_parens.pop()
            continue
        opens_select = re.match(r"\s*SELECT\b", sql_normalized[match.end():]) is not None
        is_cte_body = re.search(_CTE_BODY_OPENING + r"$", sql_normalized[:match.end()]) is not None
        is_subquery = opens_select and not is_cte_body
        open_parens.append(is_subquery)
        if is_subquery:
            depths.append(sum(open_parens))
    return depths


def _remove_subqueries(sql_normalized: str) -> str:
    """Remove every parenthesised SELECT (subqueries and CTE bodies) with its contents, at any depth."""
    kept: list[str] = []
    i = 0
    while i < len(sql_normalized):
        if sql_normalized[i] == "(" and re.match(r"\(\s*SELECT\b", sql_normalized[i:]):
            depth = 0
            while i < len(sql_normalized):
                if sql_normalized[i] == "(":
                    depth += 1
                elif sql_normalized[i] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            i += 1
            continue
        kept.append(sql_normalized[i])
        i += 1
    return "".join(kept)


def classify_sql_difficulty(sql: str) -> QuestionDifficulty:
    """
    Classify the difficulty of a SQL query based on keyword/pattern analysis.
    
    The classification approximates the difficulty criteria of the generation prompt
    (utils/style_and_difficulty_utils.py) with keyword rules. A query belongs to a level when it
    shows one or more of that level's features, and the highest such level wins:
    - SIMPLE: Single table, basic WHERE/ORDER BY, basic aggregates without GROUP BY
    - MODERATE: JOINs, subqueries, GROUP BY + aggregates, complex WHERE (IN/BETWEEN/LIKE), HAVING
    - COMPLEX: Nested subqueries, self-joins, window functions, CTEs, complex grouping
    - HIGHLY_COMPLEX: Multiple/recursive CTEs, set operations (UNION, INTERSECT, EXCEPT),
      extensive window functions, PIVOT, lateral joins
    The rules differ from the criteria in three cases. Two join types give MODERATE, where the
    criteria say complex. Nested subqueries with joins give COMPLEX, where the criteria say
    highly complex. A CTE with a window function and a subquery gives HIGHLY_COMPLEX, which no
    criterion states. SQLite has no PIVOT, lateral join or array syntax.
    Literals, quoted names and comments are ignored.
    """
    if not sql:
        return QuestionDifficulty.SIMPLE

    sql_upper = _mask_literals_and_comments(sql).upper()
    # Normalize whitespace for pattern matching
    sql_normalized = re.sub(r'\s+', ' ', sql_upper).strip()

    # --- Detect SQL features ---

    # CTEs
    cte_matches = re.findall(r'\bWITH\b', sql_normalized)
    # Count CTE definitions (WITH ... AS (...), ... AS [NOT] MATERIALIZED (...))
    cte_definitions = len(re.findall(_CTE_BODY_OPENING, sql_normalized))
    # But only count if there's a WITH keyword before them
    has_cte = len(cte_matches) > 0 and cte_definitions > 0
    multiple_ctes = has_cte and cte_definitions >= 2
    has_recursive_cte = bool(re.search(r'\bWITH\s+RECURSIVE\b', sql_normalized))

    # JOINs
    join_pattern = r'\b(INNER\s+JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|FULL\s+JOIN|CROSS\s+JOIN|LEFT\s+OUTER\s+JOIN|RIGHT\s+OUTER\s+JOIN|FULL\s+OUTER\s+JOIN|NATURAL\s+JOIN|JOIN)\b'
    join_matches = re.findall(join_pattern, sql_normalized)
    join_count = len(join_matches)
    # Implicit joins ("FROM a, b") also read from more than one table
    has_implicit_join = bool(re.search(r'\bFROM\s+"?\w+"?(?:\s+(?:AS\s+)?"?\w+"?)?\s*,', sql_normalized))
    has_join = join_count > 0 or has_implicit_join

    # Self-join detection: same table appearing in multiple FROM/JOIN clauses
    # at the same query level. Strip subqueries first to avoid false positives
    # where the same table is used in outer query and subquery, at any depth.
    sql_no_subqueries = _remove_subqueries(sql_normalized)
    # A quoted reference ("Q_POSTS") and an unquoted one (POSTS) name the same table
    table_refs = [quoted or plain for quoted, plain in re.findall(
        rf'\b(?:FROM|JOIN)\s+(?:"{_QUOTED_NAME_PREFIX}(\w*)"|(\w+))', sql_no_subqueries)]
    has_self_join = len(table_refs) != len(set(table_refs))

    # Subqueries: SELECT within parentheses, not counting CTE bodies.
    # "Nested subqueries with multiple levels" (complex) means a subquery inside a subquery;
    # two subqueries side by side are subqueries in the WHERE or SELECT clause (moderate).
    subquery_depths = _subquery_depths(sql_normalized)
    has_subquery = len(subquery_depths) > 0
    has_nested_subquery = max(subquery_depths, default=0) >= 2

    # Window functions
    window_functions = [r'\bROW_NUMBER\s*\(', r'\bRANK\s*\(', r'\bDENSE_RANK\s*\(', 
                        r'\bLAG\s*\(', r'\bLEAD\s*\(', r'\bNTILE\s*\(', 
                        r'\bFIRST_VALUE\s*\(', r'\bLAST_VALUE\s*\(', r'\bNTH_VALUE\s*\(']
    window_function_count = sum(1 for wf in window_functions if re.search(wf, sql_normalized))
    has_window_function = window_function_count > 0 or bool(re.search(r'\bOVER\s*\(', sql_normalized))
    extensive_window_functions = window_function_count >= 2

    # Aggregate functions
    aggregate_functions = [r'\bCOUNT\s*\(', r'\bSUM\s*\(', r'\bAVG\s*\(', r'\bMIN\s*\(', r'\bMAX\s*\(']
    aggregate_count = sum(1 for af in aggregate_functions if re.search(af, sql_normalized))
    has_aggregate = aggregate_count > 0
    multiple_aggregates = aggregate_count >= 2

    # GROUP BY
    has_group_by = bool(re.search(r'\bGROUP\s+BY\b', sql_normalized))

    # HAVING
    has_having = bool(re.search(r'\bHAVING\b', sql_normalized))

    # Complex WHERE conditions
    has_in = bool(re.search(r'\bIN\s*\(', sql_normalized))
    has_between = bool(re.search(r'\bBETWEEN\b', sql_normalized))
    has_like = bool(re.search(r'\bLIKE\b', sql_normalized))
    has_complex_where = has_in or has_between or has_like

    # Multiple AND/OR conditions in WHERE
    where_match = re.search(r'\bWHERE\b(.+?)(?:\bGROUP\b|\bORDER\b|\bHAVING\b|\bLIMIT\b|\bUNION\b|\bINTERSECT\b|\bEXCEPT\b|$)', sql_normalized, re.DOTALL)
    where_logical_ops = 0
    if where_match:
        where_clause = where_match.group(1)
        # The AND of "BETWEEN x AND y" is not a logical operator
        where_logical_ops = (len(re.findall(r'\b(AND|OR)\b', where_clause))
                             - len(re.findall(r'\bBETWEEN\b', where_clause)))
    has_multiple_conditions = where_logical_ops >= 2

    # Set operations: UNION / UNION ALL, INTERSECT, EXCEPT
    has_set_operation = bool(re.search(r'\b(UNION|INTERSECT|EXCEPT)\b', sql_normalized))

    # Advanced features
    has_pivot = bool(re.search(r'\bPIVOT\b', sql_normalized))
    has_lateral = bool(re.search(r'\bLATERAL\b', sql_normalized))
    has_array_ops = bool(re.search(r'\bARRAY\b|UNNEST\s*\(', sql_normalized))

    # --- Classification Logic ---
    # Each level applies when one or more of its rules hold, as the generation
    # criteria say, so a set operation alone is highly complex. A CTE body is not a
    # subquery, so the criteria's own complex example (a CTE with a window function)
    # stays complex.

    # HIGHLY_COMPLEX: Multiple/recursive CTEs, set operations, extensive window functions,
    # PIVOT, lateral joins, array operations, or a CTE combined with a window function
    # and a subquery
    if (multiple_ctes or has_recursive_cte or has_set_operation or extensive_window_functions
            or has_pivot or has_lateral or has_array_ops
            or (has_cte and has_window_function and has_subquery)):
        return QuestionDifficulty.HIGHLY_COMPLEX

    # COMPLEX: Nested subqueries, self-joins, window functions, CTEs, complex grouping
    if (has_nested_subquery or has_self_join or has_window_function or has_cte
            or (multiple_aggregates and has_group_by and has_having)
            or (has_multiple_conditions and has_having)):
        return QuestionDifficulty.COMPLEX

    # MODERATE: JOINs, subqueries, GROUP BY + aggregates, complex WHERE, HAVING
    if (has_join or has_subquery or (has_aggregate and has_group_by) or has_complex_where or has_having
            or has_multiple_conditions or multiple_aggregates):
        return QuestionDifficulty.MODERATE

    # SIMPLE: Single table, basic WHERE/ORDER BY, basic aggregates without GROUP BY
    return QuestionDifficulty.SIMPLE
