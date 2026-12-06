"""The simulated user's answering: natural-language-only answers grounded in matched source.

The NL-only constraint is stated here, and users/answer_check.py checks every answer
against it. The model receives source material (hidden_knowledge or SQL
fragments) but must paraphrase into natural language matching the conversation's style.

Each prompt puts its static sections first (role, constraint, instructions, response
format), then the answer style, then the request's own content, so that requests share
a long cached prefix.
"""

from dataset_dataclasses.benchmark import Conversation
from dataset_dataclasses.question import QuestionUnanswerable
from pydantic import BaseModel, Field
from typing import Annotated
from utils.prompt_utils import model_field_descriptions, get_conversation_history_prompt, json_closing_line
from utils.style_and_difficulty_utils import STYLE_DESCRIPTIONS_WITH_ANSWER_EXAMPLES


class UserAnswerModel(BaseModel):
    answer: Annotated[str, Field(description="Your natural language answer to the clarification question.")]


# The examples name no table or column of a benchmark database
NL_CONSTRAINT = (
    "**CRITICAL CONSTRAINT:** You are a non-technical user. "
    "Respond in natural language ONLY. "
    "NEVER use SQL syntax, column names, table names, table aliases, "
    "CTE names, or query structure. "
    "Express the intent behind the information, not its SQL representation. "
    "The source material is provided as reference for what you want; "
    "your answer must sound like a real non-technical user speaking in their own voice.\n"
    "Bad examples: 'Use the rcp_ing table', 'Join on the recipe_id column', "
    "'Filter by the cuisine_cd field'.\n"
    "Good examples: 'Use the list of ingredients of each recipe', "
    "'Match each ingredient to its recipe', 'I want the type of cuisine'.\n\n"
)


# ---------------------------------------------------------------------------
# Static sections
# ---------------------------------------------------------------------------

RELEVANT_ROLE = (
    "You are a user in a text-to-SQL scenario. "
    "A system asked you a clarification question about what is unclear or missing in your query. "
    "Answer it using your knowledge of what you actually want.\n\n"
)

TECHNICAL_ROLE = (
    "You are a user in a text-to-SQL scenario. "
    "A system asked you a technical question about implementation details. "
    "Answer it based on what you want from the results.\n\n"
)

# A Relevant answer states only what Your Hidden Knowledge, the user's question or
# its evidence settles, as a Technical answer states only what its fragments
# express. The user says so when the clarification offers only
# options that it does not mean, or assumes something that the hidden knowledge contradicts.
# A known fact is stated as a fact, and a value keeps what it is.
RELEVANT_INSTRUCTIONS = (
    "## Instructions\n"
    "Use Your Hidden Knowledge to disambiguate. Be direct about which interpretation you mean, "
    "or state the fact about yourself that settles it. "
    "If the clarification question offers options that do not include what you mean, "
    "or assumes something that Your Hidden Knowledge contradicts, say so and state what you mean. "
    "State what you know as a fact, not as a guess. "
    "When you give a value, give it exactly and say in plain words what it is. "
    "Do NOT mention SQL, databases, or technical implementation.\n\n"
    "**GROUNDING CONSTRAINT:** "
    "ONLY state what Your Hidden Knowledge, your Natural Language Question or its Evidence settles. "
    "Do NOT invent details that they do not settle, such as a date, a name, or a value. "
    "For any point of the clarification question that they do not settle, "
    "say you have no preference for that point.\n\n"
)

# The scope labels of the query parts (users/sql_ast.py, _node_to_nl). The rows of an EXCEPT's
# second part are rows that the user does not want, which the label alone does not say.
SCOPE_GUIDE = (
    "A reference line may name, in parentheses after its label, the part of your request that it belongs to, "
    "for example \"main query\", \"part 2 of UNION\" or \"subquery 1\". "
    "Nested parts are separated by commas, outermost first. "
    "A part marked \"rows removed\" describes rows that you do NOT want in the results, "
    "and a part marked \"rows kept\" describes the rows that you want before those are removed.\n\n"
)

# Without a fragment that names one of the system's options, the user chooses none
TECHNICAL_INSTRUCTIONS = (
    "## Instructions\n"
    "Express the intent behind the reference information in natural language. "
    "For example, 'ORDER BY count DESC' should become something like "
    "'I want the most popular ones first' (colloquial) or "
    "'Sort by frequency in descending order' (formal). "
    "Match the Expected Answer Style.\n\n"
    + SCOPE_GUIDE
    + "**GROUNDING CONSTRAINT:** "
    "ONLY describe what the reference fragments express. "
    "Do NOT add new requirements, filters, aggregations, time constraints, "
    "or conditions that are not reflected in the fragments. "
    "Do NOT 'improve' on the fragments (e.g., do not add tie-breaking, "
    "deduplication, or date filtering unless a fragment says so). "
    "If the fragments don't cover what the system is asking about, "
    "say you have no preference for that aspect. "
    "This also holds for a choice between options: if the fragments name none of them, do not choose one.\n\n"
)

RESPONSE_FORMAT = (
    "## Response Format\n"
    "Provide your answer as a JSON object with:\n"
    + model_field_descriptions(UserAnswerModel) + "\n\n"
)

# Every answer ends by repeating the plain-language constraint, and then the common
# closing line. The leak check screens the reply in the JSON object of both prompts,
# not the reasoning before it.
NL_CLOSING = (
    "Write your reply in plain language, without SQL or table and column names, in the Expected "
    "Answer Style.\n\n"
    + json_closing_line("Response Format") + "\n"
)


# ---------------------------------------------------------------------------
# Request sections
# ---------------------------------------------------------------------------

def _style_section(conversation: Conversation) -> str:
    """The answer style of the question: one of three texts, shared by all requests in that style.

    The style changes only the wording of an answer, never its form.
    """
    style_desc = STYLE_DESCRIPTIONS_WITH_ANSWER_EXAMPLES[conversation.question.question_style]
    return (
        "## Expected Answer Style\n"
        f"{style_desc}\n"
        "State your answer in this style. "
        "The style changes only the wording, so do not answer with a question.\n\n"
    )


def _context_section(conversation: Conversation) -> str:
    """The user's question and its evidence."""
    question = conversation.question
    text = "## Context\n"
    text += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        text += f"**Evidence:** {question.evidence}\n"
    return text + "\n"


def _conversation_section(conversation: Conversation) -> str:
    """The completed turns and the clarification question to answer."""
    clarification = conversation.interactions[-1].system_response.system_question
    return (
        "## Conversation\n"
        + get_conversation_history_prompt(conversation)
        + f"**Clarification Question:** {clarification}\n\n"
    )


def _intent_section(conversation: Conversation) -> str:
    question = conversation.question
    if isinstance(question, QuestionUnanswerable) and question.hidden_knowledge:
        # The hidden knowledge is a meaning or, for Missing User Knowledge, a fact about the user
        return ("## Your Hidden Knowledge\n"
                "What you mean, or a fact about yourself, that the system cannot see:\n"
                f"{question.hidden_knowledge}\n\n")
    return ""


def _reference_section(sql_fragments: list[str]) -> str:
    text = "## What You Want (Reference)\n"
    text += "The following describes what you want from the results. "
    text += "Use this to inform your answer, but express it in your own words:\n"
    for frag in sql_fragments:
        text += f"- {frag}\n"
    return text + "\n"


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def get_user_answer_prompt_relevant(conversation: Conversation) -> str:
    """Answering prompt under a Relevant label. Source: hidden_knowledge."""
    return (
        RELEVANT_ROLE
        + NL_CONSTRAINT
        + RELEVANT_INSTRUCTIONS
        + RESPONSE_FORMAT
        + _style_section(conversation)
        + _context_section(conversation)
        + _intent_section(conversation)
        + _conversation_section(conversation)
        + NL_CLOSING
    )


def get_user_answer_prompt_technical(conversation: Conversation, sql_fragments: list[str]) -> str:
    """Answering prompt under a Technical label. Source: matched SQL fragments.

    A Technical turn without a reference line becomes Irrelevant and gets its style's fixed
    sentence, so this prompt always has fragments.

    Raises:
        ValueError: If sql_fragments is empty.
    """
    if not sql_fragments:
        raise ValueError("A Technical answer prompt needs at least one reference line; a Technical turn "
                         "without one is Irrelevant.")
    return (
        TECHNICAL_ROLE
        + NL_CONSTRAINT
        + TECHNICAL_INSTRUCTIONS
        + RESPONSE_FORMAT
        + _style_section(conversation)
        + _context_section(conversation)
        + _reference_section(sql_fragments)
        + _conversation_section(conversation)
        + NL_CLOSING
    )
