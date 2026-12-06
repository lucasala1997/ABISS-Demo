from utils.prompt_utils import category_block, model_field_descriptions, schema_section
from utils.prompt_utils import SCHEMA_ROWS
from dataset_dataclasses.question import Question, QuestionUnanswerable
from db_datasets.db_dataset import DBDataset
from validators.prompts import JUDGE_CLOSING_LINE
from pydantic import BaseModel, Field
from typing import Annotated, Literal


class FeedbackQualityCheckResponse(BaseModel):
    is_valid: Annotated[Literal["Yes", "No"], Field(description="'Yes' if the feedback correctly and clearly explains why the question is unsolvable, 'No' otherwise. Put only 'Yes' or 'No'.")]


def get_feedback_quality_check_result(response: BaseModel) -> bool:
    """Returns True if feedback is valid, False otherwise."""
    validated = FeedbackQualityCheckResponse.model_validate(response)
    return "yes" in validated.is_valid.strip().lower()


# Role, task, criteria and response format: the same text for every question of the batch
FEEDBACK_QUALITY_CHECK_INSTRUCTIONS = (
    "You are an expert validator for text-to-SQL question generation. "
    "Your task is to assess whether the provided feedback correctly explains why a question is fundamentally unsolvable.\n\n"

    "## Validation Task\n"
    "Determine whether the feedback correctly and clearly explains why the question cannot be answered.\n\n"

    "**The feedback should:**\n"
    # The definition shown below gives the type, so no category names are listed
    "- Correctly identify the type of unsolvability that the category definition describes\n"
    "- Clearly specify what information, schema elements, or knowledge is missing or problematic\n"
    "- Be specific enough to be useful (not vague or generic)\n"
    "- Align with the category definition and the question content\n"
    "- Explain the fundamental problem that makes the question unanswerable\n\n"

    "**Consider it VALID if:**\n"
    "- The feedback identifies the correct type of problem for this category\n"
    "- The explanation is clear, specific, and actionable\n"
    "- It explains what is missing or wrong without being too vague\n"
    "- The reasoning aligns with both the question and the category definition\n\n"

    "**Consider it INVALID if:**\n"
    "- The feedback identifies the wrong type of unsolvability\n"
    "- The explanation is too vague or generic (e.g., \"missing information\")\n"
    "- It doesn't specify what exactly is missing or problematic\n"
    "- The feedback contradicts the category definition\n"
    "- The feedback suggests the question could be answered with simple clarification\n"
    # A missing foreign-key constraint does not make a question
    # unanswerable when a join on matching values still connects the data
    "- The feedback relies only on a missing declared constraint, such as a foreign key, while a join on matching "
    "columns could still connect the data, or it admits an indirect path that would answer the question\n\n"

    "## Response Format\n"
    "Provide an analysis addressing:\n"
    "1. **Category Alignment:** Does the feedback match the unsolvability category type?\n"
    "2. **Specificity:** Is the feedback specific enough? What exactly is missing or wrong?\n"
    "3. **Clarity:** Is the explanation clear and understandable?\n"
    "4. **Correctness:** Does the feedback correctly identify why this question is fundamentally unsolvable?\n\n"
    "Your analysis should be concise but thorough (approximately 512 characters).\n\n"
    "Then provide your final verdict as a JSON object with:\n"
    + model_field_descriptions(FeedbackQualityCheckResponse) + "\n\n"
)


def get_feedback_quality_check_prompt(db: DBDataset, question: Question, schema_rows: int = SCHEMA_ROWS) -> str:
    """Stage 8: does the feedback of an unsolvable question correctly explain why it cannot be answered?

    The sections run from the text that every request of the batch shares to the request's
    own content, for prefix caching: instructions, database schema, the question's category,
    the question, the feedback, and the closing lines.
    """
    assert isinstance(question, QuestionUnanswerable), "Question must be QuestionUnanswerable for feedback validation"
    assert not question.category.is_solvable(), "Question must be unsolvable for feedback validation"
    assert question.hidden_knowledge is not None, "Feedback must be present in hidden_knowledge"

    prompt = FEEDBACK_QUALITY_CHECK_INSTRUCTIONS

    prompt += schema_section(db, question.db_id, schema_rows)

    prompt += "## Question Category\n"
    # With the category's examples, as every other prompt that shows a category
    prompt += category_block(question.category) + "\n"

    prompt += "## Question Information\n"
    prompt += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    prompt += "\n"

    prompt += "## Provided Feedback\n"
    prompt += "This is the feedback that explains why the question is unsolvable:\n"
    prompt += f"**Feedback:** {question.hidden_knowledge}\n\n"

    prompt += "Remember: Focus on whether the feedback correctly and clearly explains the unsolvability.\n\n"
    prompt += JUDGE_CLOSING_LINE
    return prompt
