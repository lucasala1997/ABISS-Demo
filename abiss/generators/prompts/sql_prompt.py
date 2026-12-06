from pydantic import BaseModel, Field
from typing import Annotated
from utils.prompt_utils import SCHEMA_ROWS, SQL_OUTPUT_RULES, json_closing_line, model_field_descriptions, schema_section
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from db_datasets.db_dataset import DBDataset


class SQLGenerationResponse(BaseModel):
    sql: Annotated[str, Field(description="The SQL query that answers the given question based on the database schema.")]


def get_sql_result(response: BaseModel) -> str:
    response = SQLGenerationResponse.model_validate(response)
    return response.sql


def get_sql_generation_prompt(
    db: "DBDataset",
    db_id: str,
    question: str,
    evidence: str | None = None,
    hidden_knowledge: str | None = None,
    schema_rows: int = SCHEMA_ROWS,
) -> str:
    """Generate a DIN-SQL-inspired prompt for SQL generation with chain-of-thought reasoning.

    Generation's Phase 2 passes the hidden knowledge, to write each reference. The
    challengers of Stages 5 and 7 pass none, and Stage 6 passes the same
    information as Phase 2. The prompt holds no difficulty level: the question
    decides the SQL, so the writer, the challengers and Stage 6 get one prompt. The sections run from the most shared to the least
    shared, so that requests reuse vLLM's prefix cache: the role, the schema of the
    database, the instructions and output format, and last the question with its evidence
    and hidden knowledge.
    """
    prompt = "You are an expert SQL developer specializing in text-to-SQL systems.\n\n"

    # Database schema
    prompt += schema_section(db, db_id, schema_rows)

    # Chain-of-thought instructions. No sub-question decomposition step, because such a step
    # would depend on a difficulty level, and the council models reason before they answer.
    # Every SQL writer is asked to think step by step. The request sits in the
    # closing line, in the same form as every other prompt that reasons before its JSON.
    prompt += "## Chain-of-Thought Instructions\n"
    prompt += "Follow these steps to generate the SQL query:\n\n"

    prompt += "**Step 1 - Schema Linking:**\n"
    prompt += ("Identify the relevant tables, columns, and foreign key relationships "
               "for the question below. List them explicitly.\n\n")

    prompt += "**Step 2 - SQL Generation:**\n"
    prompt += "Write the final SQL query following these rules:\n"
    prompt += "- Use valid SQLite syntax\n"
    prompt += "- Use double quotes for identifiers with spaces or special characters\n"
    prompt += "- Use explicit aliases for aggregated or calculated columns (e.g., `SELECT COUNT(*) AS count ...`)\n"
    prompt += "- The query must be executable and return the correct results\n"
    # The reference is the smallest answer. EX passes an answer with extra columns
    # but fails one with fewer, so every column beyond the requested values is one that
    # each system must guess. The challengers get the same rule, so their SQL and the
    # references follow one convention.
    prompt += SQL_OUTPUT_RULES
    if hidden_knowledge:
        prompt += "- The SQL must faithfully represent the interpretation described in the hidden knowledge\n"
    prompt += "\n"

    # Output format
    prompt += "## Output Format\n"
    prompt += "Provide your SQL query as a JSON object with:\n"
    prompt += model_field_descriptions(SQLGenerationResponse) + "\n\n"

    # Question and context: the only part specific to the request, so it comes last.
    # No difficulty hint, which no challenger and no tested system gets.
    prompt += "## Question\n"
    prompt += f"**Natural Language Question:** {question}\n"
    if evidence:
        prompt += f"\n**Evidence:** {evidence}\n"
    if hidden_knowledge:
        prompt += f"\n**Hidden Knowledge:** {hidden_knowledge}\n"
    prompt += "\n"

    prompt += json_closing_line("Output Format", task="Generate the SQL query now")
    return prompt
