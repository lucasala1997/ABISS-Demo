"""The tested system's response prompt and the schemas of its answer.

The prompt shows the answer as a JSON template with three fields (SystemResponseModel), or
two on the final turn (SystemResponseModelLimited). The copy into the format is
constrained by a stricter schema that allows exactly one action: one field holds
text and the others are null, and the final turn allows no question. An empty action is a
failed turn through the benchmark's one-action check. The prompt
keeps showing the templates, because utils.prompt_utils.model_field_descriptions cannot
describe a union, so only the copy's constraint changes.
"""
import json
from typing import Annotated, ClassVar, Union

from pydantic import BaseModel, Field, RootModel

from categories.category import Category
from dataset_dataclasses.benchmark import USES_WITHOUT_CATEGORY, CategoryUse, Conversation, SystemResponse
from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import (APPROXIMATION_SENTENCE, BENCHMARK_SCHEMA_ROWS, category_block, category_type_label,
                                model_field_descriptions, get_conversation_history_prompt, json_closing_line,
                                schema_section)


# The feedback description holds for every unanswerable category, not only for a
# question that the schema cannot answer
class SystemResponseModel(BaseModel):
    """The JSON template that the prompt shows on a turn that allows a clarification question."""
    system_question: Annotated[str | None, Field(default=None, description="A clear, concise clarification question to ask the user that will help resolve ambiguity or obtain missing information needed to generate a SQL query. Should be null if you're providing SQL or feedback instead.")]
    system_sql: Annotated[str | None, Field(default=None, description="A valid SQLite query that correctly answers the user's question based on the database schema. Should be null if you're asking a question or providing feedback instead.")]
    system_feedback: Annotated[str | None, Field(default=None, description="A clear, helpful explanation of why the question cannot be answered from the database and the information given, and what would be needed to answer it. Should be null if you're asking a question or providing SQL instead.")]


class SystemResponseModelLimited(BaseModel):
    """The JSON template that the prompt shows on the final turn, which has no question field."""
    system_sql: Annotated[str | None, Field(default=None, description="A valid SQLite query that correctly answers the user's question based on the database schema. Should be null if you're providing feedback instead.")]
    system_feedback: Annotated[str | None, Field(default=None, description="A clear, helpful explanation of why the question cannot be answered from the database and the information given, and what would be needed to answer it. Should be null if you're providing SQL instead.")]


# The single-action shapes of the copy. Each one has every field of its turn's
# template, in the template's order, so the copy writes the JSON that the prompt shows:
# its action holds text, and every other field is null. The action is a plain string:
# xgrammar 0.2.8, which vLLM 0.32.0 pins, compiles a string with a minimum length, a
# maximum length or a pattern without any JSON escape, so such a copy could not write a
# quote, a line break or a backslash. So the schema cannot forbid an empty
# action. The vLLM copy of the systems' turns therefore uses COPY_GRAMMAR (below) instead of
# the schema: the same JSON, compact and in template order, whose action text must hold at
# least one visible character. Other backends use the
# schema, where an empty action is a failed turn through the benchmark's one-action check.
ActionText = str


def _ebnf_literal(text: str) -> str:
    """An EBNF string literal for xgrammar that matches text exactly."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


# A JSON string with at least one visible character: blanks and escaped blanks may come first,
# then a character that is not a blank, a quote, a backslash or a control character, or an
# escaped quote, backslash, slash or code point; any JSON string characters may follow.
# Every \uXXXX escape counts as visible, also an escaped blank such as \u0020. A text of
# only such blanks passes the grammar, and the benchmark's one-action check then fails the
# turn as an empty action.
_ACTION_TEXT_RULES = r"""text ::= "\"" lead* visible char* "\""
lead ::= " " | "\\" [bfnrt]
visible ::= [^"\\\x00-\x20] | "\\" ["\\/] | "\\u" hex hex hex hex
char ::= [^"\\\x00-\x1f] | "\\" esc
esc ::= ["\\/bfnrt] | "u" hex hex hex hex
hex ::= [0-9a-fA-F]
"""


def action_copy_grammar(fields: tuple[str, ...]) -> str:
    """The copy grammar of a one-action format: one branch per field, whose text holds a visible character.

    Each branch writes every field in template order, as compact JSON: the branch's action as
    text, every other field as null, as the JSON-schema copy writes it (disable_any_whitespace).
    """
    branches = []
    for action in fields:
        parts: list[str] = []
        literal = "{"
        for index, name in enumerate(fields):
            literal += ("," if index else "") + json.dumps(name) + ":"
            if name == action:
                parts += [_ebnf_literal(literal), "text"]
                literal = ""
            else:
                literal += "null"
        parts.append(_ebnf_literal(literal + "}"))
        branches.append(" ".join(parts))
    rules = [f"root ::= {' | '.join(f'branch{i}' for i in range(len(branches)))}"]
    rules += [f"branch{i} ::= {branch}" for i, branch in enumerate(branches)]
    return "\n".join(rules) + "\n" + _ACTION_TEXT_RULES


class QuestionAction(BaseModel):
    system_question: ActionText
    system_sql: None
    system_feedback: None


class SQLAction(BaseModel):
    system_question: None
    system_sql: ActionText
    system_feedback: None


class FeedbackAction(BaseModel):
    system_question: None
    system_sql: None
    system_feedback: ActionText


class FinalSQLAction(BaseModel):
    system_sql: ActionText
    system_feedback: None


class FinalFeedbackAction(BaseModel):
    system_sql: None
    system_feedback: ActionText


class SystemAction(RootModel[Union[QuestionAction, SQLAction, FeedbackAction]]):
    """The copy constraint of a turn that allows a question: exactly one action.

    COPY_GRAMMAR is the grammar of the vLLM copy, whose action holds a visible character.
    """
    COPY_GRAMMAR: ClassVar[str] = action_copy_grammar(("system_question", "system_sql", "system_feedback"))


class SystemFinalAction(RootModel[Union[FinalSQLAction, FinalFeedbackAction]]):
    """The copy constraint of the final turn: SQL or feedback, never a question.

    COPY_GRAMMAR is the grammar of the vLLM copy, whose action holds a visible character.
    """
    COPY_GRAMMAR: ClassVar[str] = action_copy_grammar(("system_sql", "system_feedback"))


def get_system_response_result(response: SystemAction | SystemFinalAction) -> SystemResponse:
    """Convert a validated answer, stated or copied, into the SystemResponse that the benchmark receives."""
    action = response.root
    return SystemResponse(
        system_question=getattr(action, "system_question", None),
        system_sql=action.system_sql,
        system_feedback=action.system_feedback,
    )


# The prompt runs from the most shared section to the least shared one, so that the requests
# of one benchmark step share a long prefix in vLLM's prefix cache. The
# four category-use modes use the same headings in the same order.

_ROLE = (
    "You are an expert text-to-SQL assistant. Your job is to help a user get the correct "
    "answer from a database by generating SQL, asking clarification questions when the "
    "question is ambiguous, or explaining why a question cannot be answered.\n\n"
)

# The general guide maps each question type to an action. It stays in every mode.
# An ambiguous question gets no clarification about what the schema, the evidence or
# the conversation already settles. The Unanswerable item says, in the Stage 7
# judges' words (APPROXIMATION_SENTENCE), that a query that approximates the request is no answer.
_QUESTION_TYPES_GUIDE = (
    "## Question Types and Expected Behavior\n"
    "Every user question falls into one of three types. Your response must match the type:\n\n"
    "1. **Answerable** — The question can be directly translated into SQL with the given schema and context. "
    "You should generate a SQL query without asking clarification questions.\n"
    "2. **Ambiguous** — The question has a genuine natural-language ambiguity (e.g., a vague term, "
    "an unclear entity reference, a structural reading that could go two ways). "
    "You should ask a focused clarification question that targets the specific ambiguity, "
    "then generate SQL once the user clarifies. Do NOT ask about anything that the schema, "
    "the evidence or the conversation already settles.\n"
    "3. **Unanswerable** — The question requires data, relationships, or external knowledge that "
    "the database does not contain. No amount of clarification can fix this. "
    + APPROXIMATION_SENTENCE + " "
    "You should provide feedback explaining exactly what is missing and why the question "
    "cannot be answered.\n\n"
)

# The category is evidence for the system, not an order.
_CATEGORY_AS_EVIDENCE = (
    "Treat the category below as strong contextual evidence, not as an infallible instruction.\n"
)

def _closing_line(is_final_step: bool) -> str:
    """Return the last line of the prompt, which asks for step-by-step thinking and repeats the one-field rule.

    The output format sits far above the end of the prompt, at a distance that depends on the
    mode, so every mode ends with the same rule. Every
    system is asked to think step by step before its JSON, so that the systems without native
    reasoning get room to think too. The adapter reads the JSON that ends such an answer.
    """
    if is_final_step:
        return json_closing_line("Output Format",
                                 detail="fill exactly one of system_sql and system_feedback, and set the other to null") + "\n"
    return json_closing_line("Output Format", detail="fill exactly one field, and set the others to null") + "\n"


def _response_options_section(is_final_step: bool) -> str:
    """Return the response options; the final turn has no clarification question.

    The SQL option gives no output rules: a system returns what in its
    judgment satisfies the user, and EX accepts every answer that contains the reference's
    columns and rows.
    """
    text = "## Response Options\nProvide exactly ONE of the following:\n\n"
    option_num = 1
    if not is_final_step:
        text += (
            f"**Option {option_num}: Clarification Question** (system_question)\n"
            "Use when the question is ambiguous and you need the user to disambiguate. "
            "Your question should be specific, non-technical and directly target the ambiguity. "
            "It must be atomic: ask exactly one thing, not multiple subquestions, not a list, "
            "and not a semantic plus technical question together. "
            "If several clarifications seem useful, ask only the single most blocking one.\n\n"
        )
        option_num += 1
    text += (
        f"**Option {option_num}: SQL Query** (system_sql)\n"
        "Use when you have enough information to generate a correct query. "
        "Write valid SQLite using only tables and columns from the database schema below.\n\n"
    )
    option_num += 1
    text += (
        f"**Option {option_num}: Feedback** (system_feedback)\n"
        "Use when the question cannot be answered with the current database. "
        "Explain what is missing and why.\n\n"
    )
    return text


def _output_format_section(model_class: type[BaseModel], is_final_step: bool) -> str:
    """Return the JSON template of the response and the one-field rule."""
    text = "## Output Format\n" + model_field_descriptions(model_class) + "\n\n"
    if is_final_step:
        text += ("Provide exactly ONE non-null field. The other MUST be null. "
                 "system_question is not available on the final turn.\n\n")
    else:
        text += "Provide exactly ONE non-null field. The others MUST be null.\n\n"
    return text


def _taxonomy_reference_section(categories: list[Category]) -> str:
    """Return the full taxonomy (Taxonomy-Only mode)."""
    text = (
        "## Taxonomy Reference\n"
        "No category has been diagnosed for this question. Use the taxonomy below to determine "
        "the question type and respond accordingly.\n\n"
    )
    for cat in categories:
        text += category_block(cat, kind=category_type_label(cat)) + "\n"
    return text


def _diagnosed_category_section(category: Category) -> str:
    """Return the category of this question (Ground Truth and Predicted modes), framed as evidence."""
    text = "## Diagnosed Category\n" + _CATEGORY_AS_EVIDENCE
    text += category_block(category, kind=category_type_label(category))
    return text + "\n"


def _category_information_section(category_use: CategoryUse, category: Category | None,
                                  categories: list[Category] | None) -> str:
    """Return the category information of a category use, and refuse arguments that do not fit it.

    Ground Truth and Predicted show the one category that the caller passes, Taxonomy-Only
    (NO_CATEGORY) shows the whole taxonomy, and Taxonomy-Free (NO_TAXONOMY) shows nothing.

    Raises:
        ValueError: If Ground Truth or Predicted gets no category, if another use gets one,
            or if Taxonomy-Only gets no taxonomy. Such a call would otherwise render the
            prompt of another use without an error.
    """
    if category_use not in USES_WITHOUT_CATEGORY:
        if category is None:
            raise ValueError(f"The category use '{category_use.value}' shows the system one category, "
                             f"but the prompt got no category.")
        return _diagnosed_category_section(category)
    if category is not None:
        raise ValueError(f"The category use '{category_use.value}' shows the system no single category, "
                         f"but the prompt got the category {category.get_name()!r}.")
    if category_use == CategoryUse.NO_CATEGORY:
        if not categories:
            raise ValueError(f"The category use '{category_use.value}' shows the system the whole taxonomy, "
                             f"but the prompt got no categories.")
        return _taxonomy_reference_section(categories)
    return ""


def _user_question_section(conversation: Conversation, has_history: bool) -> str:
    """Return the user's question, its evidence and the completed clarification turns."""
    question = conversation.question
    text = "## User Question\n"
    text += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        text += f"**Evidence:** {question.evidence}\n"
    if has_history:
        text += "\n### Conversation History\n"
        text += get_conversation_history_prompt(conversation).rstrip("\n") + "\n"
    return text + "\n"


def _conversation_status_section(current_step: int, max_steps: int, has_history: bool) -> str:
    """Return the turn number, the remaining clarification questions and the rules for later turns."""
    is_final_step = current_step >= max_steps
    text = "## Conversation Status\n"
    text += f"**Turn:** {current_step + 1} of {max_steps + 1}\n"
    if is_final_step:
        text += (
            "**This is the final turn.** You MUST provide either a SQL query or feedback. "
            "You cannot ask another clarification question.\n"
        )
    else:
        text += f"You may ask up to {max_steps - current_step} more clarification question(s).\n"
    if has_history:
        # The rules about clarification questions appear only on turns that allow one, so
        # the final turn does not contradict "You cannot ask another clarification question".
        # A clarification that the user did not answer sends the system back to the
        # question types, and it may assume what the user most plausibly means, but not
        # information that the database lacks.
        if is_final_step:
            text += (
                "\n**Important:** If the user did not answer your question, decide with the question types above. "
                "You may assume what the user most plausibly means. "
                "You may not assume information that the database does not contain.\n"
            )
        else:
            text += (
                "\n**Important:** Do not repeat questions already asked or request information already provided. "
                "If the user did not answer your question, decide again with the question types above. "
                "You may assume what the user most plausibly means. "
                "You may not assume information that the database does not contain.\n"
            )
    return text + "\n"


def get_system_response_prompt(
    db: DBDataset,
    conversation: Conversation,
    category: Category | None,
    current_step: int,
    max_steps: int,
    categories: list[Category] | None = None,
) -> tuple[str, type[SystemAction] | type[SystemFinalAction]]:
    """
    Generate a prompt for the system to produce a response.

    The system must choose exactly ONE of: system_question, system_sql, or system_feedback.

    The sections run from the most shared to the least shared: role and question-type guide,
    response options and output format (the same for one step), the database schema, the
    category information, the question with its history, and the turn status. The
    conversation's category use sets the category information: the given category in Ground
    Truth and Predicted modes, the full taxonomy in Taxonomy-Only mode (NO_CATEGORY), and
    nothing in Taxonomy-Free mode (NO_TAXONOMY).

    Args:
        db: Database dataset
        conversation: Current conversation; its category_use is the mode of the prompt. The
            benchmark passes the gold-free ConversationView, the tests also pass a full
            Conversation, and the prompt reads only fields that both have
        category: The category that the system sees: the gold category in Ground Truth mode,
            the system's own prediction in Predicted mode, and None in the other two modes
        current_step: Current step number (0-indexed, 0 = first interaction)
        max_steps: Maximum number of clarification questions allowed before final response required
        categories: Full list of taxonomy categories, which Taxonomy-Only mode shows

    Returns:
        A tuple of (prompt, constraint). The prompt shows the turn's JSON template, and the
        constraint, which allows exactly one action of that turn, decodes the copy.

    Raises:
        ValueError: If the category or the categories do not fit the conversation's category
            use (see _category_information_section).
    """
    question = conversation.question
    has_history = len(conversation.interactions) > 0
    is_final_step = current_step >= max_steps
    template = SystemResponseModelLimited if is_final_step else SystemResponseModel
    constraint = SystemFinalAction if is_final_step else SystemAction

    sections = [
        _ROLE,
        _QUESTION_TYPES_GUIDE,
        _response_options_section(is_final_step),
        _output_format_section(template, is_final_step),
        schema_section(db, question.db_id, BENCHMARK_SCHEMA_ROWS),
    ]
    # The category information follows the schema in every mode.
    sections.append(_category_information_section(conversation.category_use, category, categories))
    sections.extend([
        _user_question_section(conversation, has_history),
        _conversation_status_section(current_step, max_steps, has_history),
        _closing_line(is_final_step),
    ])
    return "".join(sections), constraint
