"""The simulated user's labelling: label a clarification question and locate the SQL AST nodes it relates to.

The council member sees raw SQL fragments in the AST node list to enable
semantic matching. The NL-only constraint is applied in the answering (user_answer_prompt.py).
"""

from dataset_dataclasses.benchmark import Conversation, RelevancyLabel
from dataset_dataclasses.question import QuestionUnanswerable
from functools import lru_cache
from pydantic import BaseModel, Field, create_model
from typing import Annotated, Any, Literal
from utils.prompt_utils import model_field_descriptions, get_conversation_history_prompt, json_closing_line
from users.sql_ast import SQLNode, format_nodes_for_prompt


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class UserClassifySolvable(BaseModel):
    """For solvable (ambiguous) questions -- all three relevancy labels valid."""
    # Relevant needs a point that the hidden knowledge settles, and it asks what the user
    # means or knows
    relevancy: Annotated[
        Literal["Relevant", "Technical", "Irrelevant"],
        Field(description=(
            "Classification of the clarification question: "
            "'Relevant' if it asks what the user means or knows, on a point that the hidden knowledge settles, "
            "also when it asks which columns or tables "
            "to use and that choice resolves the ambiguity, "
            "'Technical' if it asks about SQL implementation details, including which columns or tables to use "
            "when that choice does not resolve the ambiguity, "
            "or 'Irrelevant' if it doesn't help or tries to extract SQL. "
            "Put only 'Relevant', 'Technical', or 'Irrelevant'."
        )),
    ]
    node_ids: Annotated[
        list[int],
        Field(description=(
            "If Technical, list ALL SQL node IDs that the clarification question relates to, "
            "using only the IDs listed in the SQL Reference Nodes. Leave the list empty if none fits. "
            "If Relevant or Irrelevant, leave the list empty."
        )),
    ]


class UserClassifyAnswerable(BaseModel):
    """For answerable questions -- only Technical or Irrelevant."""
    # On an answerable question, a Technical answer never gives the
    # reference's columns or tables, so a question only about them is Irrelevant. Nor does it
    # give its filters, so the WHERE and HAVING nodes are left out too. The constraint of
    # users/simulated_user.py enforces the node rule (kept_out_on_answerable).
    relevancy: Annotated[
        Literal["Technical", "Irrelevant"],
        Field(description=(
            "Classification of the clarification question: "
            "'Technical' if it asks about SQL implementation details such as ordering, limits, grouping, "
            "or aggregation, but not which columns, tables, or fields to use or to return, "
            "or 'Irrelevant' if it doesn't help, tries to extract SQL, "
            "or asks only which columns, tables, or fields to use or to return. "
            "Put only 'Technical' or 'Irrelevant'."
        )),
    ]
    node_ids: Annotated[
        list[int],
        Field(description=(
            "If Technical, list ALL SQL node IDs that the clarification question relates to, "
            "using only the IDs listed in the SQL Reference Nodes. "
            "Leave out the FROM, JOIN, WHERE and HAVING nodes and every SELECT node without an aggregation. "
            "Leave the list empty if none fits. "
            "If Irrelevant, leave the list empty."
        )),
    ]


@lru_cache(maxsize=256)
def node_restricted_constraint(
    base: type[UserClassifySolvable] | type[UserClassifyAnswerable],
    node_ids: tuple[int, ...],
) -> type[BaseModel]:
    """Build the constraint of one label request: base, with node_ids limited to the request's node IDs.

    The copy into the format can then name only nodes of the request's reference SQL, so an
    invalid ID cannot be produced. An empty list stays allowed, so the copy never has to
    name a node that the model did not mean. The list holds at most one item per node,
    so a copy cannot repeat an ID until its length limit. A request without any node, for
    example after a reference SQL that does not parse, allows only the empty list,
    because a Literal type cannot be empty.

    The prompt keeps showing the base class's fields, so only the engine's schema changes.
    The returned class is a subclass of base, so base's result extractor reads its answers.

    Args:
        base: UserClassifySolvable or UserClassifyAnswerable.
        node_ids: The IDs of the request's SQL nodes, in prompt order.
    """
    description = base.model_fields["node_ids"].description
    node_ids_type: Any
    if node_ids:
        node_ids_type = list[Literal[node_ids]]  # type: ignore[valid-type]
        # At most one item per node: a copy that cannot write the ID it means (an ID outside the
        # request's nodes) must close the list instead of repeating an allowed ID until its
        # length limit.
        # xgrammar enforces maxItems on an array without changing how it writes strings.
        field_info = Field(description=description, max_length=len(node_ids))
    else:
        node_ids_type = list[int]
        field_info = Field(description=description, max_length=0)
    return create_model(f"{base.__name__}Request", __base__=base, node_ids=(node_ids_type, field_info))


# ---------------------------------------------------------------------------
# Result extraction
# ---------------------------------------------------------------------------

def label_result(label_format: type[UserClassifySolvable] | type[UserClassifyAnswerable],
                 response: BaseModel) -> tuple[RelevancyLabel, list[int]]:
    """The label and the SQL node IDs of a label answer, validated against its variant's format.

    The format's Literal allows only the labels of its variant, so the label needs no other check.
    """
    validated = label_format.model_validate(response)
    return RelevancyLabel(validated.relevancy), validated.node_ids


# ---------------------------------------------------------------------------
# Static sections
# ---------------------------------------------------------------------------
# Every section up to the response format is the same for all requests of one variant,
# so the engine can reuse their cached prefix. The request's own content (question, SQL
# nodes, conversation) comes last.

# The role says that the system cannot see the hidden knowledge, so that "a point
# that the hidden knowledge settles" does not read as a point that is already resolved
SOLVABLE_ROLE = (
    "You are a classification engine for a text-to-SQL user simulator. "
    "A text-to-SQL system has asked a clarification question. "
    "The system cannot see the hidden knowledge: only the user knows it. "
    "Classify the question and identify which SQL nodes it relates to.\n\n"
)

ANSWERABLE_ROLE = (
    "You are a classification engine for a text-to-SQL user simulator. "
    "A text-to-SQL system has asked a clarification question about an already-clear query. "
    "Classify it and identify which SQL nodes it relates to.\n\n"
)

_IRRELEVANT_BULLETS = (
    "- Doesn't address the ambiguity or provide useful technical details\n"
    "- Tries to extract the SQL solution directly\n"
    "- Completely off-topic or tangential to the query\n\n"
)

# A question about columns or tables counts as Relevant when that choice resolves the
# ambiguity, because two ambiguity types are exactly about columns.
# A question only about points that the hidden knowledge does not settle is not Relevant,
# because the user then has nothing true to answer. A question that also
# asks about a settled point stays Relevant, and the unsettled point gets "no preference".
# A question is about a settled point also when a reply that states the hidden
# knowledge would correct an option or an assumption in it. Relevant asks what
# the user means or knows, which covers both a vague meaning and missing user knowledge.
SOLVABLE_DEFINITIONS = (
    "## Relevancy Definitions\n"
    "**1. RELEVANT** (Asks what the user means or knows):\n"
    "- Directly addresses what is unclear or missing in the question, using hidden knowledge\n"
    "- Asks about a point that the hidden knowledge settles: a reply that states the hidden knowledge would "
    "answer the question, or would correct an option or an assumption in it. A question only about points "
    "that the hidden knowledge does not settle is NOT Relevant, even when those points are unclear in the query\n"
    "- Helps clarify which interpretation the user intends\n"
    "- Focuses on natural language disambiguation (not SQL implementation)\n"
    "- Includes questions about which columns or tables to use when that choice resolves the ambiguity "
    "-- what counts is WHICH MEANING is intended\n\n"
    "**2. TECHNICAL** (Asks about SQL implementation details):\n"
    "- Focuses on output preferences and implementation: ordering, limits, grouping, aggregation\n"
    "- Asks about which columns, tables, or fields to use, when that choice does not resolve the ambiguity\n"
    "- Can be answered using the SQL reference nodes listed below\n"
    "- NOT about semantic meaning -- about HOW to implement or present results\n\n"
    "**3. IRRELEVANT** (Doesn't help resolve the query):\n"
    + _IRRELEVANT_BULLETS
)

# An answerable question has no ambiguity, and it already says what it asks for. A
# question about which columns or tables to use is Irrelevant, so that a Technical
# answer never recites the reference's columns.
ANSWERABLE_DEFINITIONS = (
    "## Relevancy Definitions\n"
    "**1. TECHNICAL** (Asks about SQL implementation details):\n"
    "- Focuses on output preferences and implementation: ordering, limits, grouping, aggregation\n"
    "- Can be answered using the SQL reference nodes listed below\n"
    "- NOT about semantic meaning -- about HOW to implement or present results\n"
    "- NOT about which columns, tables, or fields to use or to return\n\n"
    "**2. IRRELEVANT** (Doesn't help resolve the query):\n"
    "- Asks only which columns, tables, or fields to use or to return: the question already says what it asks for\n"
    + _IRRELEVANT_BULLETS
)

# The TECHNICAL summary names the same column exception as the definitions. Node IDs come only
# from the listed nodes, and an empty list is allowed when none fits.
SOLVABLE_RULES = (
    "## Classification Rules\n"
    "- RELEVANT = asks what the user means or knows, on a point that the hidden knowledge settles\n"
    "- A question is still RELEVANT when the hidden knowledge contradicts an option or an assumption in it: "
    "the user's reply then corrects it\n"
    "- TECHNICAL = asks implementation details (ordering, limits, grouping, aggregation, "
    "or columns and tables when that choice does not resolve the ambiguity)\n"
    "- IRRELEVANT = doesn't help or tries to extract SQL\n"
    "- Questions asking about columns/tables to use are RELEVANT if the choice resolves the ambiguity, "
    "and TECHNICAL otherwise\n"
    "- A question only about points that the hidden knowledge does not settle is never RELEVANT: "
    "classify it as TECHNICAL or IRRELEVANT by the definitions above\n"
    "- If TECHNICAL, list ALL node IDs the question relates to, using only the IDs listed in the "
    "SQL Reference Nodes. If none fits, leave node_ids as []\n"
    "- If RELEVANT or IRRELEVANT, leave node_ids as []\n\n"
)

ANSWERABLE_RULES = (
    "## Classification Rules\n"
    "- TECHNICAL = asks implementation details (ordering, limits, grouping, aggregation)\n"
    "- IRRELEVANT = doesn't help or tries to extract SQL\n"
    "- Questions about what the user means are IRRELEVANT (question is already clear)\n"
    "- Questions asking which columns/tables/fields to use or to return are IRRELEVANT "
    "(the question already says what it asks for). If such a question also asks about ordering, limits, "
    "grouping, or aggregation, classify it as TECHNICAL and list only the nodes of that part\n"
    "- If TECHNICAL, list ALL node IDs the question relates to, using only the IDs listed in the "
    "SQL Reference Nodes. Leave out the FROM, JOIN, WHERE and HAVING nodes and every SELECT node without "
    "an aggregation. If none fits, leave node_ids as []\n"
    "- If IRRELEVANT, leave node_ids as []\n\n"
)

# The scope labels of the query parts (users/sql_ast.py, format_nodes_for_prompt). The rows of an
# EXCEPT's second part are rows that the user does not want, which the label alone does not say.
NODE_GUIDE = (
    "## How to Read the SQL Reference Nodes\n"
    "The SQL reference nodes split the reference SQL query of the question into numbered clauses, "
    "one per line: [ID] CLAUSE: SQL fragment. "
    "If the query has several parts, the clause type is followed by its part in parentheses: "
    "\"main query\", \"part k of UNION\" (also UNION ALL, INTERSECT or EXCEPT), \"subquery N\", "
    "or \"subquery <name>\" for a named subquery. "
    "A part inside another part names the outer part first, separated by a comma. "
    "In an EXCEPT, \"rows kept\" marks the part whose rows the result keeps, and \"rows removed\" marks "
    "the part whose rows the result removes: these are rows that the user does not want.\n\n"
)

SOLVABLE_QUESTION_TYPE = "Solvable -- has ambiguity that can be resolved through clarification"
# The answerable type names no "semantic ambiguity", a term that the label definitions do not use
ANSWERABLE_QUESTION_TYPE = "Answerable -- question is already clear, nothing is unclear or missing"

# The common closing form, with brief reasoning because the Response Format caps it
CLOSING = json_closing_line("Response Format", reasoning="give brief reasoning",
                            task="Classify the clarification question") + "\n"


def _response_format(response_model: type[BaseModel]) -> str:
    return (
        "## Response Format\n"
        "Provide brief reasoning (approximately 128 characters), then a JSON object with:\n"
        + model_field_descriptions(response_model) + "\n\n"
    )


# ---------------------------------------------------------------------------
# Request sections
# ---------------------------------------------------------------------------

def _context_section(conversation: Conversation, question_type: str, show_hidden_knowledge: bool) -> str:
    """The question, as every conversation about it shares it."""
    question = conversation.question
    text = "## Context\n"
    text += f"**Question Type:** {question_type}\n"
    text += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        text += f"**Evidence:** {question.evidence}\n"
    if show_hidden_knowledge and isinstance(question, QuestionUnanswerable) and question.hidden_knowledge:
        text += f"**Hidden Knowledge (Disambiguating Information):** {question.hidden_knowledge}\n"
    return text + "\n"


def _nodes_section(nodes: list[SQLNode]) -> str:
    nodes_text = format_nodes_for_prompt(nodes)
    return "## SQL Reference Nodes\n" + (nodes_text or "No SQL nodes available.") + "\n\n"


def _conversation_section(conversation: Conversation) -> str:
    """The completed turns and the clarification question to classify."""
    clarification = conversation.interactions[-1].system_response.system_question
    if clarification is None:
        raise ValueError("The label prompt needs a clarification question in the conversation's last turn, "
                         "but the system's last response asks none.")
    return (
        "## Conversation\n"
        + get_conversation_history_prompt(conversation)
        + f"**Clarification Question:** {clarification}\n\n"
    )


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def get_user_label_prompt_solvable(conversation: Conversation, nodes: list[SQLNode]) -> str:
    """Labelling prompt for solvable (ambiguous) questions."""
    return (
        SOLVABLE_ROLE
        + SOLVABLE_DEFINITIONS
        + SOLVABLE_RULES
        + NODE_GUIDE
        + _response_format(UserClassifySolvable)
        + _context_section(conversation, SOLVABLE_QUESTION_TYPE, show_hidden_knowledge=True)
        + _nodes_section(nodes)
        + _conversation_section(conversation)
        + CLOSING
    )


def get_user_label_prompt_answerable(conversation: Conversation, nodes: list[SQLNode]) -> str:
    """Labelling prompt for answerable questions."""
    return (
        ANSWERABLE_ROLE
        + ANSWERABLE_DEFINITIONS
        + ANSWERABLE_RULES
        + NODE_GUIDE
        + _response_format(UserClassifyAnswerable)
        + _context_section(conversation, ANSWERABLE_QUESTION_TYPE, show_hidden_knowledge=False)
        + _nodes_section(nodes)
        + _conversation_section(conversation)
        + CLOSING
    )
