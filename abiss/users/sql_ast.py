"""AST-based SQL fragment extraction for user simulator grounding.

Parses GT SQL into addressable clause-level nodes using sqlglot.
Following BIRD-Interact's (Li et al., 2025) AST-based retrieval approach.

Each query part (the main query, every branch of a UNION, INTERSECT or EXCEPT,
every subquery and every CTE) gets its own clause nodes, labelled with the part
they belong to. A clause is never moved from one part to another. In the
plain-language rendering, a clause that holds a subquery names it by its part,
for example "the results of subquery 1", instead of repeating its SQL. In a part
that reads exactly one table of the database, the rendering names that table for a column
that the SQL writes without one, as it does for a qualified column. A line
that names a column with its table also shows the dataset's description of that column,
when the dataset has one.
"""

import logging
import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType


logger = logging.getLogger(__name__)


@dataclass
class SQLNode:
    node_id: int
    clause_type: str
    sql_fragment: str
    # Query part that holds this clause, for example "subquery 1" or
    # "part 2 of UNION". None when the query has a single part.
    scope: str | None = None
    # The fragment that the plain-language rendering reads: each query nested in it is
    # replaced by a reference to its part, such as 'the results of subquery 1', and
    # in a part that reads one database table each unqualified column carries that table.
    # None when it equals sql_fragment. The classifier sees sql_fragment.
    fragment_for_rendering: str | None = None


MAIN_SCOPE = "main query"
# How a parent clause names a nested query in the plain-language rendering
PART_REFERENCE_PREFIX = "the results of subquery "
# The keywords before JOIN of every join kind that SQLite reads: LEFT, RIGHT and FULL, each with
# or without OUTER, INNER, CROSS, and NATURAL before any of them
_JOIN_PREFIX = re.compile(r'^(?:NATURAL\s+)?(?:(?:LEFT|RIGHT|FULL)(?:\s+OUTER)?\s+|INNER\s+|CROSS\s+)?JOIN\s+',
                          re.IGNORECASE)

# Intersect and Except are subclasses of Union in older sqlglot versions,
# so the most specific class must be checked first.
_SET_OPERATION_NAMES: list[tuple[type[exp.Expression], str]] = [
    (exp.Except, "EXCEPT"),
    (exp.Intersect, "INTERSECT"),
    (exp.Union, "UNION"),
]
_SET_OPERATIONS: tuple[type[exp.Expression], ...] = (exp.Union, exp.Intersect, exp.Except)


def parse_sql_to_nodes(sql: str | None) -> list[SQLNode]:
    """Parse GT SQL into clause-level AST nodes, one group of nodes per query part.

    Returns an empty list if sql is None or unparseable.
    """
    if sql is None:
        return []

    try:
        tree = sqlglot.parse_one(sql, dialect="sqlite")
    except Exception as error:
        # Logged on one line, so that these turns are easy to find: without nodes,
        # a Technical turn has no reference line and becomes Irrelevant.
        # The simulated user parses each pending turn's reference when a step's labelling
        # starts or resumes, so an unparseable reference logs one warning per such turn.
        message = str(error).splitlines()[0] if str(error) else type(error).__name__
        logger.warning(
            "Could not parse reference SQL; the simulator gets no SQL nodes: %s (%s)",
            " ".join(sql.split())[:200], message,
        )
        return []

    builder = _NodeBuilder()
    builder.add_query(tree, MAIN_SCOPE)
    nodes = builder.nodes
    # A query with a single part gets no scope label.
    if all(node.scope == MAIN_SCOPE for node in nodes):
        for node in nodes:
            node.scope = None
    return nodes


def _arg(expression: exp.Expression, name: str) -> exp.Expression | None:
    """Read an AST argument whose key gained a trailing underscore in newer sqlglot ("from_", "with_")."""
    value = expression.args.get(name)
    if value is None:
        value = expression.args.get(f"{name}_")
    return value


def _unwrap_parentheses(query: exp.Expression) -> exp.Expression:
    """Return the query inside any number of parentheses or subquery wrappers."""
    while isinstance(query, (exp.Subquery, exp.Paren)) and query.this is not None:
        query = query.this
    return query


def _set_operation_name(operation: exp.Expression) -> str:
    """Return the SQL name of a set operation, such as "UNION ALL" or "EXCEPT"."""
    for operation_class, name in _SET_OPERATION_NAMES:
        if isinstance(operation, operation_class):
            if name == "UNION" and operation.args.get("distinct") is False:
                return "UNION ALL"
            return name
    raise ValueError(f"Not a set operation: {type(operation).__name__}")


def _set_operation_branches(operation: exp.Expression) -> list[exp.Expression]:
    """Return the branches of a chain such as A UNION B UNION C, in order.

    sqlglot nests a chain to the left: (A UNION B) UNION C. A left operand of the
    same kind is flattened, unless it carries its own ORDER BY, LIMIT or CTEs.
    """
    left = _unwrap_parentheses(operation.this)
    same_kind = (
        type(left) is type(operation)
        and left.args.get("distinct") == operation.args.get("distinct")
        and not left.args.get("order")
        and not left.args.get("limit")
        and not left.args.get("offset")
        and _arg(left, "with") is None
    )
    branches = _set_operation_branches(left) if same_kind else [left]
    branches.append(operation.expression)
    return branches


def _child_scope(parent_scope: str, label: str) -> str:
    """Label of a part nested in another part.

    The parent's label comes first, so that a nested part keeps the role of its
    parent, for example "part 2 of EXCEPT, rows removed, subquery 1".
    The main query is not named.
    """
    if parent_scope == MAIN_SCOPE:
        return label
    return f"{parent_scope}, {label}"


def _branch_scope(parent_scope: str, operation_name: str, position: int) -> str:
    """Label of one branch of a set operation, with the role of the branch for EXCEPT."""
    label = f"part {position} of {operation_name}"
    if operation_name == "EXCEPT":
        label += ", rows kept" if position == 1 else ", rows removed"
    return _child_scope(parent_scope, label)


def _nested_queries(expression: exp.Expression) -> list[exp.Expression]:
    """Return the queries directly nested in an expression, without descending into them.

    CTE definitions are skipped because they are handled by name.
    """
    found: list[exp.Expression] = []
    for child in expression.iter_expressions():
        if isinstance(child, exp.With):
            continue
        if isinstance(child, (exp.Select,) + _SET_OPERATIONS):
            found.append(child)
        else:
            found.extend(_nested_queries(child))
    return found


def _from_sources(from_clause: exp.Expression) -> list[exp.Expression]:
    """Return the tables and derived tables of a FROM clause, in order."""
    sources = [from_clause.this] if from_clause.this is not None else []
    # Older sqlglot versions keep comma-separated sources in "expressions"
    sources.extend(from_clause.expressions or [])
    return sources


class _NodeBuilder:
    """Collects clause nodes part by part, numbering them from 1."""

    def __init__(self) -> None:
        self.nodes: list[SQLNode] = []
        self.subquery_count = 0

    def add(self, clause_type: str, fragment: str, scope: str) -> SQLNode | None:
        """Add one clause node with the next ID; an empty fragment adds nothing."""
        if not fragment:
            return None
        node = SQLNode(
            node_id=len(self.nodes) + 1,
            clause_type=clause_type,
            sql_fragment=fragment,
            scope=scope,
        )
        self.nodes.append(node)
        return node

    def add_query(self, query: exp.Expression, scope: str, cte_names: frozenset[str] = frozenset()) -> None:
        """Add the nodes of one query part, then the nodes of the parts nested in it.

        cte_names holds the lowercased names of the CTEs that are in scope for this part.
        """
        query = _unwrap_parentheses(query)
        if not isinstance(query, (exp.Select,) + _SET_OPERATIONS):
            return

        with_clause = _arg(query, "with")
        if with_clause is not None:
            cte_names = cte_names | {cte.alias_or_name.lower() for cte in with_clause.expressions}
            for cte in with_clause.expressions:
                self.add_query(cte.this, _child_scope(scope, f"subquery {cte.alias_or_name}"), cte_names)

        if isinstance(query, _SET_OPERATIONS):
            operation_name = _set_operation_name(query)
            self.add("SET_OPERATION", operation_name, scope)
            for position, branch in enumerate(_set_operation_branches(query), start=1):
                self.add_query(branch, _branch_scope(scope, operation_name, position), cte_names)
            # ORDER BY, LIMIT and OFFSET of a set operation apply to the combined rows
            for clause_type, fragment in _order_limit_offset_clauses(query):
                self.add(clause_type, fragment, scope)
            return

        clause_nodes = [self.add(clause_type, fragment, scope) for clause_type, fragment in _select_clauses(query)]
        nested_queries = _nested_queries(query)
        for nested in nested_queries:
            # Numbered across the whole query, so that every label stays unique
            self.subquery_count += 1
            number = self.subquery_count
            self.add_query(nested, _child_scope(scope, f"subquery {number}"), cte_names)
            # Its nodes are built, so the parent's clauses can now name it by its part
            nested.replace(exp.Literal.string(f"{PART_REFERENCE_PREFIX}{number}"))
        # The nested queries are references now, so only this part's own columns are qualified
        qualifier = _single_table_qualifier(query, cte_names)
        if qualifier is not None:
            _qualify_columns(query, qualifier)
        if nested_queries or qualifier is not None:
            # The clauses come in the same order as before, now as the rendering reads them
            for node, (_, fragment) in zip(clause_nodes, _select_clauses(query)):
                if node is not None and fragment != node.sql_fragment:
                    node.fragment_for_rendering = fragment


def _single_table_qualifier(select: exp.Select, cte_names: frozenset[str]) -> str | None:
    """Return the name that qualifies the columns of a SELECT that reads exactly one database table.

    The name is the table's alias, or its name when it has no alias, so that the rendering
    resolves it as it resolves a column that the SQL qualifies itself. A part with a join,
    with several sources, or with a derived table as its source returns None, because the
    table of an unqualified column is not known from the text. A part whose
    source is a CTE in scope (cte_names, lowercased) returns None too: a CTE name is internal
    to the SQL and tells the user nothing about the database. A name that is not a plain word
    also returns None, because the rendering resolves only a plain word before a column.
    """
    from_clause = _arg(select, "from")
    if from_clause is None or select.args.get("joins"):
        return None
    sources = _from_sources(from_clause)
    if len(sources) != 1 or not isinstance(sources[0], exp.Table) or sources[0].name.lower() in cte_names:
        return None
    name = sources[0].alias_or_name
    return name if re.fullmatch(r"\w+", name) else None


def _qualify_columns(select: exp.Select, qualifier: str) -> None:
    """Qualify, in place, each unqualified column of one SELECT with the name of its one table.

    The SELECT's nested queries must already be replaced by references, and a CTE keeps its
    own columns, so only columns of this part change. Outside the select list, a column with
    the name of an output alias stays as it is, because SQLite may read it as that output
    column, as ORDER BY does. A double-quoted name after the first operand of a
    comparison, LIKE, IN or BETWEEN stays as it is too, because it is most likely a value
    that SQLite reads as a string. The qualifier is written without quotes, as in
    ``cards.name``, also when the SQL quotes the table, so that the rendering resolves it.
    """
    output_aliases = {expression.alias.lower() for expression in select.expressions if isinstance(expression, exp.Alias)}
    select_list_columns = {id(column) for expression in select.expressions for column in expression.find_all(exp.Column)}
    for column in list(select.find_all(exp.Column)):
        if column.table or column.find_ancestor(exp.Select, *_SET_OPERATIONS) is not select:
            continue
        if id(column) not in select_list_columns and column.name.lower() in output_aliases:
            continue
        # SQLite reads a double-quoted name that no column has as a string, as in rarity = "rare"
        if column.this.args.get("quoted") and isinstance(column.parent, exp.Predicate) and column.arg_key != "this":
            continue
        column.set("table", exp.to_identifier(qualifier, quoted=False))


def _select_clauses(select: exp.Select) -> list[tuple[str, str]]:
    """Return the clause type and fragment of each clause of one SELECT, from DISTINCT to
    OFFSET."""
    clauses: list[tuple[str, str]] = []
    if select.args.get("distinct"):
        clauses.append(("DISTINCT", "DISTINCT"))

    for expression in select.expressions:
        clauses.append(("SELECT", expression.sql(dialect="sqlite")))

    from_clause = _arg(select, "from")
    if from_clause is not None:
        for source in _from_sources(from_clause):
            clauses.append(("FROM", source.sql(dialect="sqlite")))

    for join in select.args.get("joins") or []:
        clauses.append(("JOIN", join.sql(dialect="sqlite")))

    # Every condition stays, including join conditions written in WHERE
    where = select.args.get("where")
    if where is not None:
        for condition in _flatten_and(where.this):
            clauses.append(("WHERE", condition.sql(dialect="sqlite")))

    group = select.args.get("group")
    if group is not None:
        # The expressions alone: a keyword inside one of them, as in a window, stays
        clauses.append(("GROUP_BY", ", ".join(e.sql(dialect="sqlite") for e in group.expressions)))

    having = select.args.get("having")
    if having is not None:
        clauses.append(("HAVING", having.this.sql(dialect="sqlite")))

    clauses.extend(_order_limit_offset_clauses(select))
    return clauses


def _order_limit_offset_clauses(query: exp.Expression) -> list[tuple[str, str]]:
    """Return the ORDER BY, LIMIT and OFFSET clauses of a SELECT or of a set operation."""
    clauses: list[tuple[str, str]] = []
    order = query.args.get("order")
    if order is not None:
        clauses.append(("ORDER_BY", ", ".join(e.sql(dialect="sqlite") for e in order.expressions)))

    limit = query.args.get("limit")
    offset = query.args.get("offset")
    if limit is not None:
        # sqlglot stores the limit value in .expression (not .this)
        limit_expr = limit.expression or limit.this
        if limit_expr is not None:
            clauses.append(("LIMIT", limit_expr.sql(dialect="sqlite")))
        # Some sqlglot versions keep the offset of "LIMIT a, b" inside the limit
        if offset is None:
            offset = limit.args.get("offset")
    if offset is not None:
        if isinstance(offset, exp.Offset):
            offset_expr = offset.expression or offset.this
        else:
            offset_expr = offset
        if offset_expr is not None:
            clauses.append(("OFFSET", offset_expr.sql(dialect="sqlite")))
    return clauses


def kept_out_on_answerable(node: SQLNode) -> bool:
    """Whether a Technical answer on an answerable question may not describe the node.

    Kept out are the nodes that name a table to use (FROM, JOIN), a column to return (a
    SELECT without an aggregation) or a filter (WHERE, HAVING). So a Technical answer cannot
    recite the reference's columns or tables or its filters, which the
    question already states. An aggregation, the grouping, the ordering, the
    limits and the other clauses stay selectable. A SELECT fragment that does not parse
    counts as a column, so the rule errs on the side of disclosing less. On an ambiguous
    question every node stays selectable, so this rule does not apply there.
    """
    if node.clause_type in ("FROM", "JOIN", "WHERE", "HAVING"):
        return True
    if node.clause_type != "SELECT":
        return False
    try:
        return sqlglot.parse_one(node.sql_fragment, read="sqlite").find(exp.AggFunc) is None
    except sqlglot.errors.ParseError:
        return True


def format_nodes_for_prompt(nodes: list[SQLNode]) -> str:
    """Render nodes as a numbered list for the labelling prompt."""
    if not nodes:
        return ""
    return "\n".join(
        f"[{n.node_id}] {n.clause_type}: {n.sql_fragment}"
        if n.scope is None
        else f"[{n.node_id}] {n.clause_type} ({n.scope}): {n.sql_fragment}"
        for n in nodes
    )


def format_nodes_as_nl(all_nodes: list[SQLNode], selected_ids: set[int],
                       column_descriptions: dict[str, dict[str, str]] | None = None) -> list[str]:
    """Convert selected AST nodes to NL descriptions for the answering prompts.

    Uses all_nodes to build a table-alias map so that a fragment like
    ``pa.standing_tackle`` names its table, not its alias: it renders as
    ``Use: standing tackle from player attributes (specifically the standing tackle field)``
    instead of naming ``pa``. Aliases defined in a node's own
    query part take precedence, because subqueries often reuse names like T1.
    In a part that reads exactly one table, a column without a table renders with
    that table too: ``SELECT date FROM loan`` gives ``Use: date from loan``.

    column_descriptions holds the dataset's descriptions of the database's columns, by table
    and column name in lower case, as db_datasets.column_descriptions.load_column_descriptions
    reads them for the schema prompt. Each column that a line names with its table and that
    has a description adds it at the end of the line, as in ``Use: A11 from district
    (specifically the A11 field) (A11 from district: average salary)``.
    Without descriptions, as for Spider, every line stays as it was.
    """
    alias_map = _build_alias_map(all_nodes)
    scope_alias_maps = {
        scope: _build_alias_map([n for n in all_nodes if n.scope == scope])
        for scope in {n.scope for n in all_nodes}
    }
    lines: list[str] = []
    for n in all_nodes:
        if n.node_id not in selected_ids:
            continue
        node_alias_map = {**alias_map, **scope_alias_maps[n.scope]}
        line = _node_to_nl(n, node_alias_map)
        for text in _column_description_texts(n, node_alias_map, column_descriptions or {}):
            line += f" ({text})"
        lines.append(line)
    return lines


# How a clause's fragment is read back as a query, so that sqlglot finds its columns.
# FROM names only tables, and the other clauses hold no column.
_CLAUSE_AS_QUERY: dict[str, str] = {
    "SELECT": "SELECT ",
    "JOIN": "SELECT 1 FROM t ",
    "WHERE": "SELECT 1 WHERE ",
    "GROUP_BY": "SELECT 1 GROUP BY ",
    "HAVING": "SELECT 1 HAVING ",
    "ORDER_BY": "SELECT 1 ORDER BY ",
}


def _column_description_texts(node: SQLNode, alias_map: dict[str, str],
                              column_descriptions: dict[str, dict[str, str]]) -> list[str]:
    """The descriptions of the columns that a node's line names with their table, each once, in SQL order.

    Each text reads "<column> from <table>: <description>", with the column and the table
    written as the line writes them, because a join line can name two columns of one name
    whose descriptions differ. The table of a column is its qualifier, resolved through the
    alias map that the rendering uses, so a column that the line names without a table, in a
    part that reads several tables, gets no description. The line renders the fragment for
    rendering, so a nested query is a reference and adds no column of its own. A fragment
    on which sqlglot raises a ParseError gives no descriptions, and its line still renders.
    """
    prefix = _CLAUSE_AS_QUERY.get(node.clause_type)
    if prefix is None or not column_descriptions:
        return []
    try:
        query = sqlglot.parse_one(prefix + (node.fragment_for_rendering or node.sql_fragment), read="sqlite")
    except sqlglot.errors.ParseError:
        return []
    texts: list[str] = []
    for column in query.find_all(exp.Column, bfs=False):
        if not column.table:
            continue
        table = alias_map.get(column.table, column.table)
        description = column_descriptions.get(table.lower(), {}).get(column.name.lower())
        if description:
            text = f"{_humanize_text(f'{column.name} from {table}')}: {description}"
            if text not in texts:
                texts.append(text)
    return texts


# ---------------------------------------------------------------------------
# NL conversion helpers
# ---------------------------------------------------------------------------

_NL_LABELS: dict[str, str] = {
    "DISTINCT": "Use only unique results",
    "SELECT": "Use",
    "FROM": "From",
    "JOIN": "Join with",
    "WHERE": "Only include",
    "GROUP_BY": "Group by",
    "HAVING": "Keep groups where",
    "ORDER_BY": "Order by",
    "LIMIT": "Limit to",
    "OFFSET": "Skip the first",
    "SET_OPERATION": "Combine results with",
}

# Literal values are swapped for these markers while the rewrite rules below run,
# so that no rule can change a value. The markers use Unicode private-use
# characters, which the rules' identifier patterns do not match.
_LITERAL_OPEN = "\ue000"
_LITERAL_CLOSE = "\ue001"
_LITERAL_MARKER = rf"{_LITERAL_OPEN}(\d+){_LITERAL_CLOSE}"

# A double-quoted SQL name, such as "Free Meal Count (K-12)". Quoted names may hold
# spaces and brackets, so they get their own markers while the rewrite rules run.
_QUOTED_NAME = r'"(?:[^"]|"")+"'
_NAME_OPEN = "\ue002"
_NAME_CLOSE = "\ue003"
_NAME_MARKER = rf"{_NAME_OPEN}(\d+){_NAME_CLOSE}"


def _protect_literals(fragment: str) -> tuple[str, list[str]]:
    """Replace each string and number literal of a SQL fragment by a numbered marker.

    The sqlglot tokenizer tells literals apart from identifiers, so a decimal such as
    3.14 or a quoted value such as 'O''Brien' is never read as part of a name. Strings
    are stored without their quotes.
    """
    try:
        tokens = sqlglot.tokenize(fragment, read="sqlite")
    except Exception:
        logger.warning("Could not tokenize SQL fragment; rendering it without literal protection: %s", fragment)
        return fragment, []

    literals: list[str] = []
    pieces: list[str] = []
    position = 0
    for token in tokens:
        if token.token_type not in (TokenType.STRING, TokenType.NUMBER):
            continue
        pieces.append(fragment[position:token.start])
        pieces.append(f"{_LITERAL_OPEN}{len(literals)}{_LITERAL_CLOSE}")
        literals.append(token.text)
        position = token.end + 1
    pieces.append(fragment[position:])
    return "".join(pieces), literals


def _restore_literals(text: str, literals: list[str]) -> str:
    """Put the literal values back in place of their markers."""
    return re.sub(_LITERAL_MARKER, lambda m: literals[int(m.group(1))], text)


def _unquote(name: str) -> str:
    """Return a SQL name without its double quotes."""
    if len(name) >= 2 and name.startswith('"') and name.endswith('"'):
        return name[1:-1].replace('""', '"')
    return name


def _protect_quoted_names(text: str, alias_map: dict[str, str]) -> tuple[str, list[str]]:
    """Replace each quoted name by a numbered marker, so that no rule can split it.

    A table or alias before a quoted name is resolved here, while the quotes still mark
    where the name ends: T1."Free Meal Count (K-12)" becomes the marked name followed by
    "(from frpm)". The names are stored without their quotes.
    """
    names: list[str] = []

    def marker(name: str) -> str:
        names.append(_unquote(name))
        return f"{_NAME_OPEN}{len(names) - 1}{_NAME_CLOSE}"

    def qualified(match: re.Match[str]) -> str:
        table = _unquote(match.group(1))
        return f"{marker(match.group(2))} (from {alias_map.get(table, table)})"

    text = re.sub(rf"({_QUOTED_NAME}|\b\w+)\.({_QUOTED_NAME})", qualified, text)
    text = re.sub(_QUOTED_NAME, lambda m: marker(m.group(0)), text)
    return text, names


def _restore_quoted_names(text: str, names: list[str]) -> str:
    """Put the quoted names back, without quotes, in place of their markers."""
    return re.sub(_NAME_MARKER, lambda m: names[int(m.group(1))], text)


def _build_alias_map(nodes: list[SQLNode]) -> dict[str, str]:
    """Build alias -> full table name map from FROM and JOIN nodes.

    A quoted table name stays whole, also when it holds spaces. The alias of a derived
    table, (SELECT ...) AS t, maps to the reference of its part, such as "the results of
    subquery 1", which its rendering already holds.
    """
    alias_map: dict[str, str] = {}
    for node in nodes:
        if node.clause_type not in ("FROM", "JOIN"):
            continue
        rendering = _JOIN_PREFIX.sub('', node.fragment_for_rendering or '')
        derived = re.match(rf"\('({re.escape(PART_REFERENCE_PREFIX)}[^']+)'\)\s+AS\s+({_QUOTED_NAME}|\w+)$", rendering,
                           re.IGNORECASE)
        if derived:
            alias_map[_unquote(derived.group(2))] = derived.group(1)
            continue
        clean = _JOIN_PREFIX.sub('', node.sql_fragment)
        m = re.match(rf'({_QUOTED_NAME}|\w+)\s+AS\s+({_QUOTED_NAME}|\w+)', clean, re.IGNORECASE)
        if m:
            alias_map[_unquote(m.group(2))] = _unquote(m.group(1))
    return alias_map


def _resolve_aliases(text: str, alias_map: dict[str, str]) -> str:
    """Replace each alias.column by "column (from table)"; SQLite matches aliases without regard to case."""
    for alias, full_name in alias_map.items():
        text = re.sub(
            rf'\b{re.escape(alias)}\.(\w+)',
            lambda m: f'{m.group(1)} (from {full_name})',
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(rf'\(from {re.escape(alias)}\)', lambda m: f'(from {full_name})', text, flags=re.IGNORECASE)
    return text


def _extract_column_name(sql_fragment: str) -> str | None:
    """Extract the leaf column name from a SQL fragment for identity anchoring.

    Handles patterns like: ``t.column``, ``column``, ``AGG(t.column)``,
    ``AGG(DISTINCT t.column)``, ``table.column AS alias``.
    Returns the bare column name or None if not a simple column reference.
    """
    clean = sql_fragment.replace('"', '').strip()
    # Strip trailing AS alias
    clean = re.sub(r'\s+AS\s+\w+$', '', clean, flags=re.IGNORECASE)
    # Unwrap one layer of aggregate: AGG(...) or AGG(DISTINCT ...)
    m_agg = re.match(
        r'(?:AVG|COUNT|SUM|MAX|MIN|GROUP_CONCAT)\(\s*(?:DISTINCT\s+)?(.+)\)$',
        clean, re.IGNORECASE,
    )
    if m_agg:
        clean = m_agg.group(1).strip()
    # Match table.column or bare column
    m_col = re.match(r'(?:\w+\.)?(\w+)$', clean)
    if m_col:
        return m_col.group(1)
    return None


def _humanize_identifier(token: str) -> str:
    """Make SQL identifiers more natural without changing their identity."""
    token = token.strip()
    if not token:
        return token

    humanized = token.replace("_", " ")
    humanized = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", humanized)
    humanized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", humanized)
    humanized = re.sub(r"\s+", " ", humanized).strip()

    if humanized != token:
        return humanized.lower()
    return token


def _humanize_text(text: str) -> str:
    """Humanize SQL-like tokens while preserving grounded content."""

    def replace_identifier(match: re.Match[str]) -> str:
        return _humanize_identifier(match.group(0))

    # Keep standalone operators and values intact; only humanize identifier-like tokens.
    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", replace_identifier, text)


def _node_to_nl(node: SQLNode, alias_map: dict[str, str]) -> str:
    label = _NL_LABELS.get(node.clause_type, node.clause_type)
    if node.scope is not None:
        label += f" ({_humanize_text(node.scope)})"

    if node.clause_type == "DISTINCT":
        return label

    clause = node.clause_type

    # Extract the raw column name before any NL rewriting, so we can anchor
    # it in the output and prevent the downstream LLM from drifting to a
    # similarly-named but wrong column (e.g. "types" vs "supertypes").
    raw_col = _extract_column_name(node.sql_fragment) if clause in ("SELECT", "WHERE", "GROUP_BY", "HAVING", "ORDER_BY") else None

    # A clause that holds a subquery names it by its part, and its columns carry their table
    text, literals = _protect_literals(node.fragment_for_rendering or node.sql_fragment)
    text, quoted_names = _protect_quoted_names(text, alias_map)

    def new_literal(value: str) -> str:
        literals.append(value)
        return f"{_LITERAL_OPEN}{len(literals) - 1}{_LITERAL_CLOSE}"

    # Strip any SQL quotes left
    text = text.replace('"', '')

    # Remove AS aliases in SELECT / FROM / JOIN
    if clause in ("SELECT", "FROM", "JOIN"):
        text = re.sub(rf'\s+AS\s+(?:\w+|{_NAME_MARKER})', '', text, flags=re.IGNORECASE)

    # LIKE '%value%' -> contains "value". The rule does not read the name before LIKE,
    # so a quoted or alias-qualified name stays as it is.
    def like_to_contains(match: re.Match[str]) -> str:
        pattern = literals[int(match.group(1))]
        inner = re.fullmatch(r'%([^%]+)%', pattern)
        if inner is None:
            return match.group(0)
        return f' contains "{new_literal(inner.group(1))}"'

    text = re.sub(
        rf"\s+LIKE\s+{_LITERAL_MARKER}",
        like_to_contains, text, flags=re.IGNORECASE,
    )

    # IN (...) -> natural phrasing
    text = re.sub(r'\bNOT\s+IN\s*\(', 'is not one of (', text, flags=re.IGNORECASE)
    text = re.sub(r'(?<!not\s)\bIN\s*\(', 'is one of (', text, flags=re.IGNORECASE)

    # Resolve table aliases to full names
    text = _resolve_aliases(text, alias_map)

    # Common aggregates
    text = re.sub(r'AVG\(([^)]+)\)', r'the average of \1', text, flags=re.IGNORECASE)
    text = re.sub(r'COUNT\(\*\)', 'the count of all records', text, flags=re.IGNORECASE)
    text = re.sub(r'COUNT\(DISTINCT\s+([^)]+)\)', r'the count of distinct \1', text, flags=re.IGNORECASE)
    text = re.sub(r'COUNT\(([^)]+)\)', r'the count of \1', text, flags=re.IGNORECASE)
    text = re.sub(r'SUM\(([^)]+)\)', r'the sum of \1', text, flags=re.IGNORECASE)
    text = re.sub(r'MAX\(([^)]+)\)', r'the maximum \1', text, flags=re.IGNORECASE)
    text = re.sub(r'MIN\(([^)]+)\)', r'the minimum \1', text, flags=re.IGNORECASE)

    # STRFTIME with a year or month format
    def strftime_to_nl(match: re.Match[str]) -> str:
        date_format = literals[int(match.group(1))]
        if date_format == "%Y":
            return f"the year of {match.group(2)}"
        if date_format == "%m":
            return f"the month of {match.group(2)}"
        return match.group(0)

    text = re.sub(
        rf"STRFTIME\({_LITERAL_MARKER},\s*([^)]+)\)",
        strftime_to_nl, text, flags=re.IGNORECASE,
    )

    # Common SQL predicates
    text = re.sub(r'\bIS\s+NOT\s+NULL\b', 'is not empty', text, flags=re.IGNORECASE)
    text = re.sub(r'\bIS\s+NULL\b', 'is empty', text, flags=re.IGNORECASE)
    text = re.sub(r'<>|!=', ' is not ', text)
    text = re.sub(r'>=', ' is at least ', text)
    text = re.sub(r'<=', ' is at most ', text)
    text = re.sub(r'(?<![<>=!])>(?![=])', ' is greater than ', text)
    text = re.sub(r'(?<![<>=!])<(?![=])', ' is less than ', text)
    text = re.sub(r'(?<![<>=!])=(?![=])', ' is ', text)

    # ORDER direction
    text = re.sub(r'\bDESC\b', 'from highest to lowest', text)
    text = re.sub(r'\bASC\b', 'from lowest to highest', text)

    # sqlglot may serialize negation as "NOT column IN (...)" or "NOT column IS NULL".
    text = re.sub(r'\bNOT\s+(.+?)\s+is one of\b', r'\1 is not one of', text, flags=re.IGNORECASE)
    text = re.sub(r'\bNOT\s+(.+?)\s+is empty\b', r'\1 is not empty', text, flags=re.IGNORECASE)

    # Strip SQL quoting from literal values that were not protected (tokenizer failure).
    text = re.sub(r"'([^']*)'", r'\1', text)

    # Remaining unresolved alias.column
    text = re.sub(r'(\w+)\.(\w+)', r'\2 (from \1)', text)

    # Clean up JOIN: rewrite keyword prefix but keep the join condition.
    if clause == "JOIN":
        text = _JOIN_PREFIX.sub('', text)
        text = re.sub(r'\s+ON\s+', ' matched on ', text, flags=re.IGNORECASE)

    text = _restore_quoted_names(text, quoted_names)
    text = re.sub(r'\s*\(from ([^)]+)\)', r' from \1', text)
    text = _humanize_text(text)

    # A part reference reads "is one of the results of subquery 1", without brackets
    def drop_brackets(match: re.Match[str]) -> str:
        if literals[int(match.group(1))].startswith(PART_REFERENCE_PREFIX):
            return f" {_LITERAL_OPEN}{match.group(1)}{_LITERAL_CLOSE} "
        return match.group(0)

    text = re.sub(rf"\(\s*{_LITERAL_MARKER}\s*\)", drop_brackets, text)
    text = re.sub(r'\s+', ' ', text).strip()
    # Values go back only now, so that no rewrite above can touch them
    text = _restore_literals(text, literals)

    nl = f"{label}: {text}"

    # Append the column anchor to a SELECT, WHERE, GROUP_BY, HAVING or ORDER_BY line whose
    # fragment is one column, alone or in one aggregate, also when the line already names the
    # column, so the downstream LLM cannot drift to a similarly-named column,
    # e.g. "Use: types from cards (specifically the types field)"
    if raw_col:
        nl += f" (specifically the {_humanize_identifier(raw_col)} field)"

    return nl


def _flatten_and(expr: exp.Expression) -> list[exp.Expression]:
    """Flatten nested AND expressions into a list of individual conditions."""
    if isinstance(expr, exp.And):
        return _flatten_and(expr.left) + _flatten_and(expr.right)
    return [expr]
