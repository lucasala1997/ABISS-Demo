from dataset_dataclasses.benchmark import Conversation
from dataset_dataclasses.question import QuestionUnanswerable
from db_datasets.db_dataset import DBDataset
from pydantic import BaseModel, Field
from typing import Annotated, Literal
from utils.prompt_utils import BENCHMARK_SCHEMA_ROWS, json_closing_line, model_field_descriptions, schema_section


class FeedbackEvaluationResponse(BaseModel):
    matches: Annotated[Literal["Yes", "No"], Field(description="'Yes' if the system's feedback names a problem that the expected feedback gives and that by itself makes the question unanswerable, and no criterion above fails it, 'No' otherwise. Put only 'Yes' or 'No'.")]


def get_feedback_evaluation_result(response: BaseModel) -> bool:
    """Returns True if feedback matches, False otherwise."""
    validated = FeedbackEvaluationResponse.model_validate(response)
    return validated.matches == "Yes"


def get_feedback_evaluation_prompt(db: DBDataset, conversation: Conversation) -> str:
    """
    Generate a prompt to evaluate whether the system's feedback correctly identifies
    why an unsolvable question cannot be answered.

    The static sections (role, criteria, response format) come first, then the database
    schema, and the request's own content last: question, expected feedback, then the
    system's feedback. So every grading request shares the static prefix, and the requests
    on one database share it up to the end of the schema, in vLLM's prefix cache.

    The grader sees the schema that the tested systems see (db.get_schema_prompt with five
    rows), so that it can tell a feedback whose claim about the database is false, for
    example that a column does not exist when it does. The grader does not see the
    question's category or its definition, so a feedback that names the right type cannot
    pass on the type alone. It judges the feedback against the expected feedback and the
    schema, and no criterion asks for the type.
    """
    question = conversation.question
    assert isinstance(question, QuestionUnanswerable), "Question must be QuestionUnanswerable for feedback evaluation"
    assert not question.category.is_solvable(), "Question must be unsolvable for feedback evaluation"
    assert question.hidden_knowledge is not None, "Expected feedback must be present in hidden_knowledge"

    system_feedback = conversation.predicted_feedback
    assert system_feedback is not None, "System must have provided feedback"

    prompt = "You are an expert evaluator for text-to-SQL systems. " \
             "Your task is to assess whether the system correctly identified why a question is fundamentally unsolvable.\n\n"

    prompt += "## Evaluation Task\n"
    prompt += "Determine whether the system's feedback correctly identifies why the question is unsolvable.\n\n"

    # The expected feedback lists every problem, as the reference SQL holds
    # what the user asks. A system's feedback passes when it names one of those problems that by
    # itself makes the question unanswerable; it need not name all of them, and reasons that it adds do not
    # fail it unless a criterion below does.
    prompt += "**The feedback should:**\n"
    prompt += "- Explain what specific information, schema elements, or knowledge is missing or problematic\n"
    prompt += ("- Name at least one problem that the expected feedback gives and that by itself makes the question "
               "unanswerable (exact wording doesn't need to match)\n\n")

    prompt += "**Consider it a match if:**\n"
    prompt += ("- The system identifies the same fundamental problem as the expected feedback, or one of the problems "
               "that the expected feedback gives when that problem by itself makes the question unanswerable\n")
    prompt += ("- The system does not need to name every problem of the expected feedback, and other reasons that "
               "it adds do not make the feedback wrong unless a criterion below fails them\n\n")

    prompt += "**Consider it NOT a match if:**\n"
    prompt += ("- None of the problems that the system names is a problem of the expected feedback that by itself "
               "makes the question unanswerable\n")
    prompt += "- The feedback is too vague or generic to be useful\n"
    prompt += "- The system's explanation contradicts the expected feedback\n"
    # A false claim about the database fails, whatever the expected feedback says
    prompt += ("- The system's feedback states something about the database that the schema below shows to be "
               "false, for example that a column does not exist when it does\n\n")

    prompt += "## Response Format\n"
    prompt += "Provide an analysis addressing:\n"
    prompt += "1. **Expected Feedback Analysis:** What specific problem does the expected feedback identify?\n"
    prompt += "2. **System Feedback Analysis:** What does the system's feedback claim is the problem?\n"
    prompt += ("3. **Comparison:** Does the system name a problem of the expected feedback that by itself makes the "
               "question unanswerable? Does anything in the system's feedback contradict the expected feedback or "
               "the schema?\n\n")

    prompt += "Your analysis should be concise but thorough (approximately 512 characters).\n\n"

    prompt += "Then provide your final verdict as a JSON object with:\n"
    prompt += model_field_descriptions(FeedbackEvaluationResponse) + "\n\n"

    # The schema that the tested systems see, after the static sections, so that the
    # gradings on one database share the prefix up to its end
    prompt += schema_section(db, question.db_id, BENCHMARK_SCHEMA_ROWS)

    prompt += "## Context\n"
    prompt += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    prompt += "\n"

    prompt += "## Expected Feedback\n"
    prompt += "This is the expected explanation of why the question is unsolvable:\n"
    prompt += f"**Expected:** {question.hidden_knowledge}\n\n"

    prompt += "## System's Feedback\n"
    prompt += "This is what the system provided as feedback:\n"
    prompt += f"**System's Response:** {system_feedback}\n\n"

    prompt += "Remember: Focus on semantic equivalence, not exact wording. The system should identify the same fundamental problem.\n\n"
    prompt += json_closing_line("Response Format")

    return prompt
