from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from validators.validator import Validator
from dataset_dataclasses.council_tracking import StageResult
from validators.council import yes_no_stage
from dataset_dataclasses.question import Question
from models.model import Model
from validators.prompts.feedback_quality_check_prompt import (
    get_feedback_quality_check_prompt,
    FeedbackQualityCheckResponse,
    get_feedback_quality_check_result
)


class FeedbackQualityCheck(Validator):
    """
    Stage 8: checks that the feedback of an unsolvable question correctly explains
    why it cannot be answered.

    Uses the majority rule over the council's counted votes: Yes must outnumber No
    (every model votes, because a model without a valid answer after MAX_TRIES tries stops the
    run). The writer's vote is recorded but not counted while another member votes (see
    yes_no_stage).
    """

    stage_name = "feedback_quality_check"
    # Each question is judged on its own prompt(s) (see Validator.independent_questions)
    independent_questions = True
    def __init__(self, db: DBDataset, models: list[Model], schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        prompts = [get_feedback_quality_check_prompt(self.db, question, self.schema_rows) for question in questions]
        return yes_no_stage(
            stage_name=self.stage_name,
            models=self.models,
            questions=questions,
            prompts=prompts,
            constraint=FeedbackQualityCheckResponse,
            parse=get_feedback_quality_check_result,
        )
