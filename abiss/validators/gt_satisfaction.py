from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from validators.validator import Validator
from dataset_dataclasses.council_tracking import StageResult
from validators.council import yes_no_stage
from dataset_dataclasses.question import Question
from models.model import Model
from validators.prompts.sql_judge_prompt import (
    get_gt_satisfaction_prompt, GTSatisfactionResponse, get_gt_satisfaction_result,
)


class GTSatisfaction(Validator):
    """Stage 4: the council judges whether each reference SQL answers its question.

    Over-long prompts are not filtered here: the model adapter stops the run before it
    sends a request that does not fit the context.
    """

    stage_name = "gt_satisfaction"
    # Each question is judged on its own prompt(s) (see Validator.independent_questions)
    independent_questions = True

    def __init__(self, db: DBDataset, models: list[Model], schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        prompts = [get_gt_satisfaction_prompt(self.db, question, self.schema_rows) for question in questions]
        return yes_no_stage(
            stage_name=self.stage_name,
            models=self.models,
            questions=questions,
            prompts=prompts,
            constraint=GTSatisfactionResponse,
            parse=get_gt_satisfaction_result,
        )
