from utils.prompt_utils import model_field_descriptions, schema_section
from utils.prompt_utils import SCHEMA_ROWS
from dataset_dataclasses.question import Question
from db_datasets.db_dataset import DBDataset
from validators.prompts import JUDGE_CLOSING_LINE
from pydantic import BaseModel, Field
from typing import Annotated, Literal
from utils.style_and_difficulty_utils import STYLE_DESCRIPTIONS


class StyleConformanceResponse(BaseModel):
    style_matches: Annotated[Literal["Yes", "No"], Field(description="'Yes' if the question's style matches the specified style requirements, 'No' otherwise. Put only 'Yes' or 'No'.")]


def get_style_conformance_result(response: BaseModel) -> bool:
    """Returns True if the style matches, False otherwise."""
    validated = StyleConformanceResponse.model_validate(response)
    style_valid = "yes" in validated.style_matches.strip().lower()
    return style_valid


# Role, task and response format: the same text for every question of the batch
STYLE_CONFORMANCE_INSTRUCTIONS = (
    "You are an expert in evaluating natural language question styles. "
    "Your task is to verify whether a generated question's style matches its specified requirements.\n\n"

    "## Validation Task\n"
    "Verify that the natural language question matches the specified style:\n"
    "- Check the vocabulary, tone, and sentence structure\n"
    "- Compare against the style description in the Style Requirement section\n"
    "- Ensure the question exhibits the key characteristics of the specified style\n\n"

    "**Answer 'Yes' for style_matches if:** The question clearly follows the specified style requirements.\n"
    "**Answer 'No' for style_matches if:** The question uses a different style or doesn't match the requirements.\n\n"

    "## Response Format\n"
    "Provide a detailed analysis addressing:\n"
    "**Style Analysis:** How well does the question match the specified style? What characteristics support or contradict this?\n\n"
    "Then provide your final verdict as a JSON object with:\n"
    + model_field_descriptions(StyleConformanceResponse) + "\n\n"
)


def get_style_conformance_prompt(db: DBDataset, question: Question, schema_rows: int = SCHEMA_ROWS) -> str:
    """Stage 10: is the question written in its required style?

    The sections run from the text that every request of the batch shares to the request's
    own content, for prefix caching: instructions, database schema, the required style
    (shared by the questions of one style), the question, and the closing line.
    """
    prompt = STYLE_CONFORMANCE_INSTRUCTIONS

    prompt += schema_section(db, question.db_id, schema_rows)

    prompt += "## Style Requirement\n"
    prompt += f"**Required Style:** {question.question_style.value}\n"
    prompt += f"{STYLE_DESCRIPTIONS[question.question_style]}\n\n"

    prompt += "## Question Information\n"
    prompt += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    prompt += "\n"

    prompt += JUDGE_CLOSING_LINE
    return prompt
