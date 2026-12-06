from utils.prompt_utils import category_block, model_field_descriptions, schema_section
from utils.prompt_utils import SCHEMA_ROWS
from categories.category import Category
from dataset_dataclasses.question import Question, QuestionUnanswerable
from db_datasets.db_dataset import DBDataset
from validators.prompts import JUDGE_CLOSING_LINE
from validators.prompts.result_preview import result_preview
from pydantic import BaseModel, Field
from typing import Annotated, Literal


class CategoryConformanceResponse(BaseModel):
    belongs_to_category: Annotated[Literal["Yes", "No"], Field(description="'Yes' if the question genuinely belongs to the specified category, 'No' otherwise. Put only 'Yes' or 'No'.")]


def get_category_conformance_result(response: BaseModel) -> bool:
    """Returns True if the question belongs to the category, False otherwise."""
    validated = CategoryConformanceResponse.model_validate(response)
    return "yes" in validated.belongs_to_category.strip().lower()


# Role, task, criteria and response format: the same text for every question of the batch.
# Criterion 4 names both kinds of hidden knowledge, so that it does not depend on the question type.
# An ambiguous question is judged with both of its meanings, so that
# the judge can check that the two readings form the category's ambiguity.
CATEGORY_CONFORMANCE_INSTRUCTIONS = (
    "You are an expert in text-to-SQL ambiguity and unanswerability classification. "
    "Your task is to determine whether a question genuinely belongs to a specific category "
    "based on the category's definition, characteristics, and examples.\n\n"

    "## Classification Task\n"
    "Determine whether the question genuinely belongs to the specified category. "
    "A question belongs to a category if it clearly exhibits the core characteristics "
    "described in the category's definition.\n\n"

    "**Evaluation Criteria (in order of importance):**\n"
    "1. **Core Definition Alignment**: Does the question exhibit the fundamental characteristics described in the category's definition?\n"
    "2. **Distinctive Features**: Does the question display the specific, distinguishing features of this category?\n"
    "3. **Problem Type Match**: Does the underlying issue in the question match the type of problem this category describes?\n"
    "4. **Disambiguation or Feedback Alignment**: If the question has two interpretations, each with its disambiguation "
    "information, do both follow naturally from the question as written, and does the difference between them match the "
    "nature of the ambiguity described by the category? If the question has unsolvability feedback, does the feedback match "
    "the specific limitation described by the category? Skip this criterion if the question has neither.\n"
    "5. **Example Similarity**: Is the question similar to the category's examples?\n\n"

    "**Answer 'Yes' if:** The question clearly and genuinely belongs to this category based on the criteria above.\n"
    "**Answer 'No' if:** The question does not fit this category, or fits it only superficially without exhibiting its core characteristics.\n\n"

    "## Response Format\n"
    "Provide a brief analysis addressing:\n"
    "1. **Question Analysis**: Identify the key characteristics of the question\n"
    "2. **Category Alignment**: How well does the question match the category's definition and examples?\n"
    "3. **Verdict**: Does it belong to this category?\n\n"
    "Keep your reasoning concise (approximately 100-200 words). Be decisive and objective.\n\n"
    "Then provide your final verdict as a JSON object with:\n"
    + model_field_descriptions(CategoryConformanceResponse) + "\n\n"
)


def category_section(heading: str, category: Category) -> str:
    """The category's name, definition and examples under a heading (shared with Stage 9)."""
    return f"## {heading}\n" + category_block(category) + "\n"


def question_section(db: DBDataset, unit: list[Question]) -> str:
    """The question under analysis (shared with Stage 9).

    A unit is one question, or the two meanings of an ambiguous question, which share
    their text and evidence (validators.ambiguity_groups.judgment_units). The section shows
    the text and the evidence once. A single question then shows its hidden knowledge and its
    SQL query with the preview of its result (result_preview). A pair shows them
    for each meaning under its own heading, so that the judge sees both readings.
    """
    question = unit[0]
    prompt = "## Question Under Analysis\n"
    prompt += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    if len(unit) == 1:
        return prompt + meaning_details(db, question) + "\n"
    prompt += (f"The question has {len(unit)} interpretations. Each comes with the disambiguation information that "
               f"selects it and its ground truth SQL query.\n")
    for number, member in enumerate(unit, start=1):
        prompt += f"### Interpretation {number}\n" + meaning_details(db, member)
    return prompt + "\n"


def meaning_details(db: DBDataset, question: Question) -> str:
    """One question's hidden knowledge, and its SQL query with the preview of its result (result_preview)."""
    prompt = ""
    if isinstance(question, QuestionUnanswerable) and question.hidden_knowledge:
        if question.category.is_solvable():
            prompt += f"**Disambiguation Information** (clarifies the user's intended interpretation among the possible ones):\n{question.hidden_knowledge}\n"
        else:
            prompt += f"**Unsolvability Feedback** (explains why the question cannot be answered with the current schema/knowledge):\n{question.hidden_knowledge}\n"
    if question.sql:
        prompt += f"**Ground Truth SQL Query:** {question.sql}\n"
        preview = result_preview(db, question.db_id, question.sql)
        if preview is not None:
            prompt += preview
    return prompt


def get_category_conformance_prompt(db: DBDataset, unit: list[Question], schema_rows: int = SCHEMA_ROWS) -> str:
    """Stage 3: does the question belong to its category?

    unit is one question, or the two meanings of an ambiguous question, which the
    judge sees together (question_section). The sections run from the text that every
    request of the batch shares to the request's own content, for prefix caching:
    instructions, database schema, the category, the question, and the closing line.
    """
    question = unit[0]
    prompt = CATEGORY_CONFORMANCE_INSTRUCTIONS
    prompt += schema_section(db, question.db_id, schema_rows)
    prompt += category_section("Category", question.category)
    prompt += question_section(db, unit)
    prompt += JUDGE_CLOSING_LINE
    return prompt
