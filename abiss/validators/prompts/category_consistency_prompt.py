from utils.prompt_utils import model_field_descriptions, schema_section
from utils.prompt_utils import SCHEMA_ROWS
from categories.category import Category
from dataset_dataclasses.question import Question
from db_datasets.db_dataset import DBDataset
from validators.prompts import JUDGE_CLOSING_LINE
from validators.prompts.category_conformance_prompt import category_section, question_section
from pydantic import BaseModel
from typing import Annotated
from pydantic import Field
from typing import Literal


class CategoryConsistencyResponse(BaseModel):
    answer: Annotated[Literal["A", "B"], Field(description="Final selection: 'A' if the question better fits Category A, 'B' if it better fits Category B. Put only 'A' or 'B'.")]

def get_category_consistency_result(response: BaseModel) -> int:
    """Parses the model response and returns 0 if Category A is better, 1 if Category B is better."""
    answer = CategoryConsistencyResponse.model_validate(response).answer.strip().upper()
    if "A" in answer:
        return 0
    elif "B" in answer:
        return 1
    raise ValueError("Invalid answer in CategoryConsistencyResponse: must contain 'A' or 'B'.")


# Role, task, criteria and response format: the same text for every comparison of the batch.
# Criterion 4 names both kinds of hidden knowledge, so that it does not depend on the question type.
# An ambiguous question is compared with both of its meanings.
CATEGORY_CONSISTENCY_INSTRUCTIONS = (
    "You are an expert in text-to-SQL ambiguity and unanswerability classification. "
    "Your task is to perform a comparative analysis between two categories and determine which one "
    "a question more closely aligns with based on their definitions, characteristics, and examples.\n\n"

    "## Comparative Evaluation Task\n"
    "You must select which category the question fits BETTER. This is a forced choice between Category A and Category B. "
    "Even if the question partially fits both or neither perfectly, you must determine which category's "
    "core characteristics and defining features the question more strongly exhibits.\n\n"

    "**Evaluation Criteria (in order of importance):**\n"
    "1. **Core Definition Alignment**: Which category's fundamental definition the question best exemplifies. Pay close attention to subtle distinctions.\n"
    "2. **Distinctive Characteristics**: Which category's unique/specific features are present in the question\n"
    "3. **Problem Type Match**: Whether the underlying issue matches one category's problem type better\n"
    "4. **Disambiguation or Feedback Alignment**: If the question has two interpretations, each with its disambiguation "
    "information, which category's type of ambiguity better describes the difference between the two readings (i.e., the "
    "difference should match the nature of the ambiguity described by the category). If the question has unsolvability "
    "feedback, which category's unsolvability cause the feedback better describes (i.e., the feedback should match the "
    "specific limitation described by the category)\n"
    "5. **Example Similarity**: Which category's examples are most similar to the question\n\n"

    "**Select 'A' if:** Category A is the better fit based on the criteria above.\n"
    "**Select 'B' if:** Category B is the better fit based on the criteria above.\n\n"

    "## Response Format\n"
    "Provide a structured comparative analysis with the following sections:\n"
    "1. **Question Analysis**: Briefly identify the key characteristics of the question\n"
    "2. **Category A Match**: Evaluate how well the question aligns with Category A (consider definition, characteristics, examples)\n"
    "3. **Category B Match**: Evaluate how well the question aligns with Category B (consider definition, characteristics, examples)\n"
    "4. **Final Determination**: Clearly state which category is the better fit and why\n\n"
    "Keep your reasoning concise but thorough (approximately 200-400 words total). "
    "Be decisive and objective in your comparison.\n\n"
    "Then provide your final selection as a JSON object with:\n"
    + model_field_descriptions(CategoryConsistencyResponse) + "\n\n"
)


def get_category_consistency_prompt(db: DBDataset, category_a: Category, category_b: Category,
                                    unit: list[Question], schema_rows: int = SCHEMA_ROWS) -> str:
    """Stage 9: does the question fit Category A or Category B better?

    unit is one question, or the two meanings of an ambiguous question, which the
    judge sees together (question_section). The sections run from the text that every
    request of the batch shares to the request's own content, for prefix caching:
    instructions, database schema, the question (shared by all comparisons of one question),
    Category A, Category B, and the closing lines.
    """
    prompt = CATEGORY_CONSISTENCY_INSTRUCTIONS
    prompt += schema_section(db, unit[0].db_id, schema_rows)
    prompt += question_section(db, unit)
    prompt += category_section("Category A", category_a)
    prompt += category_section("Category B", category_b)
    prompt += "Important: Choose the category that most closely matches the question's primary characteristics. " \
              "If the question exhibits features of both categories, select the one with the STRONGEST alignment.\n\n"
    prompt += JUDGE_CLOSING_LINE
    return prompt
