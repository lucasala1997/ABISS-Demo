from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from validators.validator import Validator
from dataset_dataclasses.council_tracking import StageResult
from validators.council import yes_no_stage_per_unit
from dataset_dataclasses.question import Question
from models.model import Model
from validators.prompts.category_conformance_prompt import (
    get_category_conformance_prompt,
    CategoryConformanceResponse,
    get_category_conformance_result
)


class CategoryConformance(Validator):
    """Stage 3: the council judges whether each question belongs to its category.

    The council judges the two meanings of an ambiguous question together, in one
    prompt that shows both readings with their disambiguation information and references.
    Category fit belongs to the question, and a judge who sees both readings can check that
    they form the category's ambiguity. Both meanings keep
    or lose the question together. Over-long prompts are not filtered here: the model
    adapter stops the run before it sends a request that does not fit the context.
    """

    stage_name = "category_conformance"
    # Each question is judged on its own prompt(s) (see Validator.independent_questions)
    independent_questions = True

    def __init__(self, db: DBDataset, models: list[Model], schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        return yes_no_stage_per_unit(
            stage_name=self.stage_name,
            models=self.models,
            questions=questions,
            unit_prompt=lambda unit: get_category_conformance_prompt(self.db, unit, self.schema_rows),
            constraint=CategoryConformanceResponse,
            parse=get_category_conformance_result,
        )
