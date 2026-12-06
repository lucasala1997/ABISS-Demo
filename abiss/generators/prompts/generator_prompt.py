from pydantic import BaseModel
from categories.category import Category
from utils.prompt_utils import SCHEMA_ROWS, category_block, json_closing_line, model_field_descriptions
from db_datasets.db_dataset import DBDataset
from dataset_dataclasses.question import QuestionStyle, QuestionDifficulty
from utils.style_and_difficulty_utils import STYLE_DESCRIPTIONS_WITH_QUESTION_EXAMPLES, DIFFICULTY_CRITERIA


def _category_fields_line(output: type[BaseModel]) -> str:
    """The Generation Process line for the category's own fields, the ones after the question.

    The names come from the category's output model and the instructions from its field
    descriptions, so the template names no field and no count that only one taxonomy
    guarantees. Empty when the question is the only field.
    """
    assert "question" in output.model_fields, f"{output.__name__} has no question field"
    names = [name for name in output.model_fields if name != "question"]
    if not names:
        return ""
    fields = ", ".join(f"**{name}**" for name in names)
    if len(names) == 1:
        return f"- {fields}: Fill it as its description in the Output Format asks\n"
    return f"- {fields}: Fill each field as its description in the Output Format asks\n"


def get_generation_prompt(
    db: DBDataset,
    category: Category,
    db_id: str,
    question_style: QuestionStyle,
    question_difficulty: QuestionDifficulty,
    schema_rows: int = SCHEMA_ROWS,
) -> str:
    """Build the Phase 1 prompt that asks for one question of a category, style and difficulty.

    The sections run from the most shared to the least shared, so that the requests of one
    batch reuse vLLM's prefix cache: the role, the database schema (the largest block, one
    per database), the task of the category's kind (answerable, ambiguous or unanswerable),
    the category with its output format, the guidelines and process of the kind, and last
    the style and the difficulty of this request. Style comes before difficulty because the
    generator loops over styles first, so consecutive requests share the longer prefix.
    """
    is_answerable, is_solvable, output = category.is_answerable(), category.is_solvable(), category.get_output()
    prompt = "You are an expert in creating text-to-SQL benchmarks for natural language questions. " \
             "Your task is to generate realistic, high-quality questions that test the boundaries of text-to-SQL systems.\n\n"

    prompt += "## Database Schema\n" \
              "Generate questions based on the following database schema:\n\n" \
              f"{db.get_schema_prompt(db_id, rows=schema_rows)}\n\n"
    
    prompt += "## Task Overview\n"
    
    if is_answerable:
        prompt += "Generate one natural language question that:\n" \
                  "1. Can be directly answered using the database without ambiguity or missing information\n" \
                  "2. Clearly maps to the database schema with all necessary information available\n" \
                  "3. Is a realistic question a user might actually ask on the given database and evidence (if available)\n" \
                  "4. Has a single, unambiguous interpretation\n"
    elif is_solvable:
        prompt += "Generate one natural language question that:\n" \
                  "1. Is genuinely ambiguous and has multiple valid interpretations\n" \
                  "2. Cannot be answered without additional clarification from the user\n" \
                  "3. Is a realistic question a user might actually ask on the given database\n" \
                  "4. Can be resolved by using the hidden knowledge which represents the disambiguation information\n"
    else:
        prompt += "Generate one natural language question that:\n" \
                  "1. Appears to be a valid question a user might ask\n" \
                  "2. Cannot be answered with either the current database schema, evidence, or both\n" \
                  "3. Is a realistic and well-formed question\n" \
                  "4. Is not trivially solvable or easily answerable\n"

    prompt += "5. Fits the specific category defined below\n\n"
    
    # Every text of this section comes from the category itself
    prompt += "## Category Details\n" + category_block(category) + "\n"
    
    prompt += "## Output Format\n" \
              "Provide one JSON object with the following fields:\n" \
              f"{model_field_descriptions(output)}\n\n"
    
    prompt += "## Quality Guidelines\n" \
              "Ensure that:\n"
    if is_answerable:
        prompt += "- The question is **unambiguous and clear**: There is only one reasonable interpretation\n" \
                  "- The question sounds **natural and realistic**: Something a real user would ask\n" \
                  "- All information needed to answer the question is **available in the schema or evidence (if available)**\n"
    elif is_solvable:
        prompt += "- The ambiguity is **genuine and non-trivial**: Multiple interpretations should be reasonable\n" \
                  "- The question MUST **strictly isolate the target category**: It should not exhibit traits or confusing overlaps with any other category in the taxonomy\n" \
                  "- The question sounds **natural and realistic**: Something a real user would ask\n" \
                  "- The hidden knowledge clearly **resolves the ambiguity**\n"
    else:
        prompt += "- The question is **well-formed and natural**: Something a real user would reasonably ask\n" \
                  "- The question **clearly cannot be answered**, for the reason that the category definition gives\n" \
                  "- The question MUST **strictly isolate the target category**: It should not exhibit traits or confusing overlaps with any other category in the taxonomy\n" \
                  "- Avoid questions that the database can answer after all, for example through joins or aggregations\n"

    prompt += "- The question complexity **matches the difficulty level specified below**\n" \
              "- The question style **matches the style requirements specified below**\n"
    
    prompt += "\n## Generation Process\n" \
              "Develop your question through an iterative refinement process, moving back and forth between the output fields as needed to ensure coherence and quality. " \
              "Consider the output schema fields in the order they are defined, but feel free to revise earlier fields based on insights from later ones:\n\n"
    
    # The kind's purpose line names only what every category of the kind has: hidden
    # knowledge for an ambiguous question, feedback for an unanswerable one
    prompt += "- **question**: Craft a natural language question that fits the category and style\n"
    prompt += _category_fields_line(output)
    if is_answerable:
        prompt += "- Ensure the question clearly and unambiguously maps to the database schema\n"
    elif is_solvable:
        prompt += "- Iterate between these fields to ensure the question genuinely requires the hidden knowledge, " \
                  "and that each piece of hidden knowledge resolves the ambiguity toward one interpretation\n"
    else:
        prompt += "- Iterate between these fields to ensure the question clearly cannot be answered " \
                  "and the feedback precisely explains why\n"
    
    prompt += "\n"

    # Add style requirements
    prompt += "## Question Style Requirements\n" \
              f"The question MUST be written in the following style:\n" \
              f"{STYLE_DESCRIPTIONS_WITH_QUESTION_EXAMPLES[question_style]}\n\n"
    
    # Add difficulty requirements
    prompt += "## SQL Difficulty Requirements\n"
    if is_answerable or is_solvable:
        prompt += f"The SQL query (or queries for ambiguous questions) MUST match the following difficulty level:\n" \
                  f"{DIFFICULTY_CRITERIA[question_difficulty]}\n\n"
    else:
        prompt += f"If this question were answerable, the expected SQL query should match the following difficulty level:\n" \
                  f"{DIFFICULTY_CRITERIA[question_difficulty]}\n" \
                  f"Consider this when crafting the question's complexity and scope.\n\n"

    # Every prompt that ends with a JSON object asks the model to think step by step
    prompt += json_closing_line("Output Format", task="Generate the question sample now")
    return prompt
