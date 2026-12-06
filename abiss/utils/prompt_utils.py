from pydantic import BaseModel

from typing import TYPE_CHECKING, Any, get_origin
if TYPE_CHECKING:
    from categories.category import Category
    from dataset_dataclasses.benchmark import Conversation
    from db_datasets.db_dataset import DBDataset


# The output rules of the generation's SQL writers: the reference is the smallest answer.
# The reference writers, the challengers and Stage 6 get these lines in the generation's SQL prompt
# (generators/prompts/sql_prompt.py). The text is the one that generated the released dataset.
# The rules are one-sided: a reference holds only
# what the user asks, so that every answer that contains it passes EX, which accepts extra columns.
# The tested systems get no output rules: they return what in their judgment satisfies the user.
SQL_OUTPUT_RULES: str = (
    "- Return only the values that the question explicitly asks for. Do not add identifier, key, "
    "name or grouping columns, or intermediate values, unless the question asks for them.\n"
    "- For a result per group or per entity, return only the requested values. For example, for "
    "\"What is the average salary in each department?\" return the average salary, one row per "
    "department, without the department column.\n"
    "- When the question asks for entities without naming an attribute, as in \"List the schools "
    "that ...\", return their name column if the table has one, otherwise their primary key.\n"
)

# A query that approximates what the database lacks is no answer. The Stage 7 judges read this
# sentence at the start of APPROXIMATION_RULE (validators/prompts/sql_judge_prompt.py), and
# the tested systems read it in the Unanswerable item of their question-type guide.
APPROXIMATION_SENTENCE: str = (
    "When the database does not hold what the question asks for, a query that approximates the request, "
    "for example through a related stored value, an assumed threshold or definition, or a simplified formula, "
    "does not answer it."
)


# Example rows per table in the schema that the tested systems see, when they classify and when
# they answer. The feedback graders see the same schema, so that they can tell a feedback whose
# claim about the database is false.
BENCHMARK_SCHEMA_ROWS: int = 5

# Sample rows per table in every generation prompt that shows the schema: the writers', the
# challengers' and the judges'. The paper's runs used 5; do_question_generation.py --schema_rows
# sets another number for a run.
SCHEMA_ROWS: int = 5


def schema_section(db: "DBDataset", db_id: str, rows: int | None) -> str:
    """Return the Database Schema section of a prompt: the schema of db_id with rows example rows per table."""
    return "## Database Schema\n" + db.get_schema_prompt(db_id, rows=rows) + "\n\n"


def get_conversation_history_prompt(conversation: "Conversation") -> str:
    """Return the completed clarification turns of a conversation as text.

    The question and its evidence are not repeated here, because every prompt shows them
    in its own section. Returns an empty string before the first answer.
    """
    # Only include completed interactions (both system and user responses present).
    # The current/in-progress interaction is excluded since its user_response is None.
    completed = [t for t in conversation.interactions if t.user_response is not None]
    if not completed:
        return ""
    prompt = "The conversation so far, after the question above:\n"
    for turn in completed:
        prompt += f"System: {turn.system_response}\n"
        prompt += f"User: {turn.user_response}\n"
    prompt += "\n"
    return prompt

def _field_placeholder(annotation: Any, description: str) -> str:
    """Show a field's value in the JSON template in the shape that the answer must have.

    A list is shown in brackets and a number without quotes, so that the template does not
    suggest a string where the parser expects a list or a number. Everything else is text.
    """
    if get_origin(annotation) is list:
        return f"[<{description}>]"
    if annotation in (int, float):
        return f"<{description}>"
    return f'"<{description}>"'


def category_type_label(category: "Category") -> str:
    """The type of a category as the tested systems and the classifier show it: Answerable, Ambiguous or Unanswerable.

    The systems' category sections and the classifier's list read the label from this one
    function, so that both prompts name a category's type alike.
    """
    if category.is_answerable():
        return "Answerable"
    if category.is_solvable():
        return "Ambiguous"
    return "Unanswerable"


def category_block(category: "Category", examples: bool = True, kind: str | None = None) -> str:
    """The lines that show one category in a prompt: its label, its kind (optional), its definition and,
    if asked, its examples.

    Every prompt that shows a category uses this layout and reads the category's own texts, so a
    change of the taxonomy reaches every prompt.
    """
    text = f"**Category:** {category.get_label()}\n"
    if kind:
        text += f"**Type:** {kind}\n"
    text += f"**Definition:** {category.get_definition()}\n"
    category_examples = category.get_examples() if examples else None
    if category_examples:
        text += "**Examples:**\n" + "".join(f"- {example}\n" for example in category_examples)
    return text


def json_closing_line(section: str, reasoning: str = "think step by step", task: str | None = None,
                      detail: str | None = None) -> str:
    """The last line of a prompt whose model reasons and then ends its answer with a JSON object.

    Every such prompt ends with one form: "[Task]: [reasoning], then end your answer
    with the JSON object described in the [section] section[: detail]." Without a task, the
    reasoning starts the sentence. A prompt that caps its reasoning passes its own wording,
    such as "give brief reasoning".
    """
    clause = f"{reasoning}, then end your answer with the JSON object described in the {section} section"
    sentence = f"{task}: {clause}" if task else clause[0].upper() + clause[1:]
    return sentence + (f": {detail}" if detail else "") + "."


def model_field_descriptions(model: type[BaseModel]) -> str:
    """Return the JSON template of a response model: one line per field with its description.

    The lines are separated by commas, without a comma after the last field, as in JSON.
    """
    field_lines: list[str] = []
    for name, field in model.model_fields.items():
        assert field.description is not None, f"Field {name} is missing description."
        field_lines.append(f'    "{name}": {_field_placeholder(field.annotation, field.description)}')
    return "{\n" + ",\n".join(field_lines) + "\n}"
