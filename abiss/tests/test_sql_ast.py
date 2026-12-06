"""Tests of users/sql_ast.py: the reference SQL split into numbered clause nodes, one group per query part,
and the plain-language rendering of the nodes that the simulated user answers from."""
import logging

import pytest

from users.sql_ast import SQLNode, format_nodes_as_nl, format_nodes_for_prompt, kept_out_on_answerable, parse_sql_to_nodes


def _render_all(sql: str) -> list[str]:
    nodes = parse_sql_to_nodes(sql)
    return format_nodes_as_nl(nodes, {n.node_id for n in nodes})


def _clauses(sql: str) -> list[tuple[str | None, str, str]]:
    return [(n.scope, n.clause_type, n.sql_fragment) for n in parse_sql_to_nodes(sql)]


class TestParse:
    def test_every_clause_becomes_one_node_in_query_order(self):
        # The node IDs are what the label constraint offers and the label prompt lists.
        sql = """
        SELECT DISTINCT T1.department, COUNT(T1.student_id)
        FROM students T1
        INNER JOIN enrollments T2 ON T1.id = T2.student_id
        WHERE T1.grade > 10 AND T2.year = 2020
        GROUP BY T1.department
        HAVING COUNT(T1.student_id) > 5
        ORDER BY COUNT(T1.student_id) DESC
        LIMIT 10 OFFSET 20
        """
        nodes = parse_sql_to_nodes(sql)
        assert [n.node_id for n in nodes] == list(range(1, len(nodes) + 1))
        assert [(n.clause_type, n.sql_fragment) for n in nodes] == [
            ("DISTINCT", "DISTINCT"),
            ("SELECT", "T1.department"),
            ("SELECT", "COUNT(T1.student_id)"),
            ("FROM", "students AS T1"),
            ("JOIN", "INNER JOIN enrollments AS T2 ON T1.id = T2.student_id"),
            ("WHERE", "T1.grade > 10"),
            ("WHERE", "T2.year = 2020"),
            ("GROUP_BY", "T1.department"),
            ("HAVING", "COUNT(T1.student_id) > 5"),
            ("ORDER_BY", "COUNT(T1.student_id) DESC"),
            ("LIMIT", "10"),
            ("OFFSET", "20"),
        ]

    def test_unparseable_sql_returns_empty(self, caplog):
        with caplog.at_level(logging.WARNING, logger="users.sql_ast"):
            nodes = parse_sql_to_nodes("NOT VALID SQL AT ALL !!!")
        assert nodes == []
        # The failure is logged, so that a run can count the turns that get no SQL nodes
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    def test_where_keeps_implicit_join_conditions(self):
        """Join conditions written in WHERE are part of the query, so they stay."""
        sql = "SELECT name FROM students s, enrollments e WHERE s.id = e.student_id AND s.grade = 12"
        where_fragments = [n.sql_fragment for n in parse_sql_to_nodes(sql) if n.clause_type == "WHERE"]
        assert where_fragments == ["s.id = e.student_id", "s.grade = 12"]


@pytest.mark.parametrize("clause_type, fragment, expected", [
    ("FROM", "students AS s", True),
    ("JOIN", "JOIN classes AS c ON c.sid = s.id", True),
    ("SELECT", "t.team_long_name", True),
    ("SELECT", "m.*", True),
    ("SELECT", "home_player_1 AS player_id", True),
    ("SELECT", "CASE WHEN s.year > 2000 THEN 'new' ELSE 'old' END", True),
    ("SELECT", "SELECT FROM WHERE (", True),
    ("SELECT", "COUNT(*)", False),
    ("SELECT", "GROUP_CONCAT(name)", False),
    ("SELECT", "CAST(SUM(a) AS REAL) / COUNT(*)", False),
    ("WHERE", "s.year > 2000", True),
    ("HAVING", "COUNT(*) > 2", True),
    ("GROUP_BY", "s.year", False),
    ("ORDER_BY", "s.year DESC", False),
    ("LIMIT", "5", False),
])
def test_kept_out_on_answerable(clause_type: str, fragment: str, expected: bool):
    """Tables, plain columns and filters are hidden from an answerable question's Technical answer.
    Aggregates and the other clauses stay. A fragment that does not parse is hidden, so the rule
    errs on disclosing less."""
    assert kept_out_on_answerable(SQLNode(1, clause_type, fragment)) is expected


class TestLiteralsStayIntact:
    """No rewrite rule of the plain-language rendering may change a value or split a quoted name."""

    def test_decimal_is_not_split(self):
        rendered = _render_all("SELECT name FROM products WHERE price > 3.14")
        assert "Only include: price from products is greater than 3.14" in rendered

    def test_quoted_strings_and_dates_are_kept_verbatim(self):
        rendered = _render_all(
            "SELECT name FROM t WHERE city = 'New_York' AND owner = 'O''Brien' AND day = '2010-01-01'"
        )
        assert "Only include: city from t is New_York" in rendered
        assert "Only include: owner from t is O'Brien" in rendered
        assert "Only include: day from t is 2010-01-01" in rendered

    def test_value_with_sql_keywords_and_operators_is_not_rewritten(self):
        rendered = _render_all("SELECT a FROM t WHERE label = 'x > 1 DESC' AND ratio = 0.5")
        assert "Only include: label from t is x > 1 DESC" in rendered
        assert "Only include: ratio from t is 0.5" in rendered

    def test_quoted_column_name_with_spaces_stays_whole_after_alias_resolution(self):
        """An alias before a quoted name is resolved without splitting the name."""
        rendered = _render_all(
            'SELECT T1.CDSCode FROM frpm AS T1 WHERE T1."Free Meal Count (K-12)" > 3.14'
        )
        assert "Only include: Free Meal Count (K-12) from frpm is greater than 3.14" in rendered

    def test_like_and_strftime_rules_apply_around_protected_values(self):
        rendered = _render_all(
            "SELECT STRFTIME('%Y', p.created) FROM posts AS p WHERE p.title LIKE '%data_set%'"
        )
        assert "Use: the year of created from posts" in rendered
        assert 'Only include: title from posts contains "data_set"' in rendered


class TestScopes:
    def test_single_part_query_has_no_scope_labels(self):
        nodes = parse_sql_to_nodes("SELECT name FROM students WHERE grade = 12")
        assert all(n.scope is None for n in nodes)
        assert format_nodes_for_prompt(nodes).splitlines()[2] == "[3] WHERE: grade = 12"

    def test_union_keeps_both_branches(self):
        clauses = _clauses("SELECT a FROM t WHERE b = 1 UNION SELECT a FROM s WHERE c = 2 ORDER BY a LIMIT 3")
        assert ("main query", "SET_OPERATION", "UNION") in clauses
        assert ("part 1 of UNION", "WHERE", "b = 1") in clauses
        assert ("part 2 of UNION", "WHERE", "c = 2") in clauses
        # ORDER BY and LIMIT of the compound query apply to the combined rows
        assert ("main query", "ORDER_BY", "a") in clauses
        assert ("main query", "LIMIT", "3") in clauses

    def test_except_branch_condition_is_not_moved_to_the_outer_query(self):
        nodes = parse_sql_to_nodes("SELECT a FROM t EXCEPT SELECT a FROM s WHERE c = 2")
        where = [n for n in nodes if n.clause_type == "WHERE"]
        assert [(n.scope, n.sql_fragment) for n in where] == [("part 2 of EXCEPT, rows removed", "c = 2")]
        assert format_nodes_as_nl(nodes, {where[0].node_id}) == ["Only include (part 2 of EXCEPT, rows removed): c from s is 2"]
        # A subquery inside the removed branch keeps the branch's role
        clauses = _clauses("SELECT id FROM a EXCEPT SELECT id FROM b WHERE b.x IN (SELECT y FROM c WHERE c.z = 1)")
        assert ("part 2 of EXCEPT, rows removed, subquery 1", "WHERE", "c.z = 1") in clauses

    def test_parent_fragment_names_its_subquery_by_its_part(self):
        """A parent fragment refers to its subquery instead of repeating its SQL."""
        nodes = parse_sql_to_nodes(
            "SELECT name FROM Player WHERE player_api_id IN "
            "(SELECT player_api_id FROM Player_Attributes WHERE overall_rating > 80)"
        )
        parent = next(n for n in nodes if n.clause_type == "WHERE" and n.scope == "main query")
        [fragment] = format_nodes_as_nl(nodes, {parent.node_id})
        assert fragment == "Only include (main query): player api id from Player is one of the results of subquery 1"
        assert not any(keyword in fragment for keyword in ("SELECT", "FROM", "WHERE"))

    def test_subquery_order_and_limit_stay_in_the_subquery(self):
        clauses = _clauses("SELECT name FROM t WHERE x = (SELECT x FROM t ORDER BY y DESC LIMIT 1)")
        assert ("subquery 1", "ORDER_BY", "y DESC") in clauses
        assert ("subquery 1", "LIMIT", "1") in clauses
        assert not any(scope == "main query" and clause in ("ORDER_BY", "LIMIT") for scope, clause, _ in clauses)

    def test_window_ordering_is_not_a_query_ordering(self):
        clauses = _clauses("SELECT name, ROW_NUMBER() OVER (ORDER BY score DESC) AS r FROM t")
        assert not any(clause == "ORDER_BY" for _, clause, _ in clauses)

    def test_cte_clauses_are_labelled_with_the_cte_name(self):
        clauses = _clauses("WITH tall AS (SELECT id FROM player WHERE height > 180.5) SELECT COUNT(*) FROM tall")
        assert ("subquery tall", "WHERE", "height > 180.5") in clauses
        assert ("main query", "FROM", "tall") in clauses


class TestColumnKeepsItsTable:
    """In a part that reads exactly one table, a column without a qualifier renders with that table.

    A user who sees only "Use: date" can choose the card issue dates, while the reference reads the loans.
    """

    @staticmethod
    def _render(sql: str, clause_type: str, scope: str | None = None) -> list[str]:
        nodes = parse_sql_to_nodes(sql)
        return format_nodes_as_nl(nodes, {n.node_id for n in nodes if n.clause_type == clause_type and n.scope == scope})

    def test_unqualified_column_of_a_single_table_part_names_its_table(self):
        """The column of "SELECT date FROM loan" names the loan table."""
        assert self._render("SELECT date FROM loan", "SELECT") == ["Use: date from loan (specifically the date field)"]

    @pytest.mark.parametrize("sql", ["SELECT loan.date FROM loan", "SELECT T1.date FROM loan AS T1"])
    def test_qualified_column_names_its_table(self, sql: str):
        """A column qualified with its table or its alias names that table."""
        assert self._render(sql, "SELECT") == ["Use: date from loan (specifically the date field)"]

    def test_unqualified_column_of_a_join_gets_no_table(self):
        """With two tables the table of an unqualified column is not known, so the line names no table."""
        sql = "SELECT amount FROM loan JOIN account ON loan.account_id = account.account_id"
        assert self._render(sql, "SELECT") == ["Use: amount (specifically the amount field)"]

    def test_subquery_column_gets_the_subquery_table(self):
        """Each query part has its own table, so the subquery's column reads district, not client."""
        sql = "SELECT name FROM client WHERE district_id IN (SELECT district_id FROM district WHERE A11 > 9000)"
        assert self._render(sql, "WHERE", "subquery 1") == ["Only include (subquery 1): A11 from district is greater than 9000"]

    def test_output_alias_outside_the_select_list_stays_bare(self):
        """ORDER BY reads an output alias as that output column, so it gets no table; the select list does."""
        rendered = _render_all("SELECT COUNT(x) AS num FROM t ORDER BY num DESC")
        assert "Use: the count of x from t (specifically the x field)" in rendered
        assert "Order by: num from highest to lowest" in rendered

    def test_quoted_table_name_is_resolved(self):
        """The generators often quote table names; the qualifier is written plain, so the line names the table."""
        rendered = _render_all('SELECT name FROM "cards" WHERE "Examination Date" > 1')
        assert "Use: name from cards (specifically the name field)" in rendered
        assert "Only include: Examination Date from cards is greater than 1" in rendered

    def test_double_quoted_value_gets_no_table(self):
        """SQLite reads a double-quoted name that no column has as a string, so a quoted name after the first
        operand of a predicate stays as it is, while the column before it names its table."""
        rendered = _render_all('SELECT name FROM cards WHERE rarity = "rare" AND colorIdentity LIKE "%B%"')
        assert "Only include: rarity from cards is rare" in rendered
        assert "Only include: color identity from cards LIKE %B%" in rendered

    def test_derived_table_source_gets_no_table(self):
        """The rows of a derived table are a subquery's results, not a table, so its columns stay as they are."""
        sql = "SELECT x FROM (SELECT x FROM a WHERE y = 1) AS t WHERE x > 2"
        assert self._render(sql, "WHERE", "main query") == ["Only include (main query): x is greater than 2"]

    def test_cte_source_gets_no_table(self):
        """A CTE name is internal to the SQL and tells the user nothing about the database, so a part that
        reads a CTE names no table for its columns, while the CTE's own body names its table."""
        rendered = _render_all("WITH ranked AS (SELECT name, score FROM player) SELECT name FROM ranked WHERE score > 5")
        assert rendered == [
            "Use (subquery ranked): name from player (specifically the name field)",
            "Use (subquery ranked): score from player (specifically the score field)",
            "From (subquery ranked): player",
            "Use (main query): name (specifically the name field)",
            "From (main query): ranked",
            "Only include (main query): score is greater than 5",
        ]
        # A subquery sees the CTEs of its outer query, so it gets no table either
        nested = parse_sql_to_nodes(
            "WITH top AS (SELECT id FROM player) SELECT name FROM team WHERE captain IN (SELECT id FROM top)")
        assert format_nodes_as_nl(nested, {n.node_id for n in nested if n.scope == "subquery 1"}) == [
            "Use (subquery 1): id (specifically the id field)", "From (subquery 1): top"]

    def test_column_qualified_with_a_cte_name_names_the_cte(self):
        """A column that the SQL qualifies with a CTE name renders with that name."""
        rendered = _render_all(
            "WITH ranked AS (SELECT name, score FROM player) SELECT ranked.name FROM ranked WHERE ranked.score > 5")
        assert rendered[3:] == [
            "Use (main query): name from ranked (specifically the name field)",
            "From (main query): ranked",
            "Only include (main query): score from ranked is greater than 5",
        ]

    def test_label_prompt_lists_the_fragments_as_written(self):
        """The label prompt lists sql_fragment, which keeps the SQL as written."""
        assert format_nodes_for_prompt(parse_sql_to_nodes("SELECT date FROM loan WHERE amount > 5")) == (
            "[1] SELECT: date\n[2] FROM: loan\n[3] WHERE: amount > 5"
        )


def test_a_line_names_each_described_column_with_its_table():
    """A description reads "<column> from <table>: <description>", because a join line can name two
    columns of one name whose descriptions differ. An alias resolves to its table, as in the line. A column that
    the line names without a table, in a part that reads several tables, gets no description."""
    sql = "SELECT T1.amount FROM loan AS T1 JOIN account AS T2 ON T1.account_id = T2.account_id WHERE status = 'A'"
    descriptions = {"loan": {"amount": "approved amount", "account_id": "the id number identifying the account",
                             "status": "repayment status"},
                    "account": {"account_id": "the id of the account"}}
    nodes = parse_sql_to_nodes(sql)
    lines = format_nodes_as_nl(nodes, {node.node_id for node in nodes}, descriptions)
    assert lines == [
        "Use: amount from loan (specifically the amount field) (amount from loan: approved amount)",
        "From: loan",
        "Join with: account matched on account id from loan is account id from account (account id from loan: the id "
        "number identifying the account) (account id from account: the id of the account)",
        "Only include: status is A",
    ]
    assert format_nodes_as_nl(nodes, {node.node_id for node in nodes}, {}) == \
        format_nodes_as_nl(nodes, {node.node_id for node in nodes})


def test_reference_lines_of_outer_joins_derived_tables_and_windows_name_their_tables():
    """Every join kind, an alias in another case, the alias of a derived table and an
    ORDER BY inside a window render without raw SQL keywords or aliases."""
    from users.sql_ast import format_nodes_as_nl, parse_sql_to_nodes

    def lines(sql):
        nodes = parse_sql_to_nodes(sql)
        return format_nodes_as_nl(nodes, {node.node_id for node in nodes})

    joined = lines("SELECT T1.name FROM cards AS T1 LEFT OUTER JOIN sets AS t2 ON T1.setCode = T2.code WHERE T2.year > 2000")
    assert "Join with: sets matched on set code from cards is code from sets" in joined
    assert "Only include: year from sets is greater than 2000" in joined
    for kind in ("FULL JOIN", "RIGHT OUTER JOIN", "NATURAL JOIN", "CROSS JOIN"):
        assert not any(kind.split()[0] in line for line in lines(f"SELECT a.x FROM a AS a {kind} b AS b"))
    derived = lines("SELECT t.x FROM (SELECT a AS x FROM tab) AS t WHERE t.x > 1")
    assert "Only include (main query): x from the results of subquery 1 is greater than 1" in derived
    window = lines("SELECT name FROM players ORDER BY RANK() OVER (ORDER BY score DESC)")
    assert "Order by: RANK() OVER (ORDER BY score from players from highest to lowest)" in window
