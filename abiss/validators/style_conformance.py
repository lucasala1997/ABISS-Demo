from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from validators.validator import Validator
from dataset_dataclasses.council_tracking import StageResult
from validators.council import yes_no_stage_per_unit
from dataset_dataclasses.question import Question
from models.model import Model
from validators.prompts.style_conformance_prompt import (
    get_style_conformance_prompt,
    StyleConformanceResponse,
    get_style_conformance_result
)


def _shared_text_prompt(db: DBDataset, unit: list[Question], schema_rows: int) -> str:
    """The style prompt of one unit. The prompt shows only the question text and its evidence,
    which the meanings of an ambiguous question share, so the unit has one prompt."""
    if len({(question.question, question.evidence, question.question_style) for question in unit}) != 1:
        raise ValueError(f"The meanings of one question differ in text, evidence or style: "
                         f"{[question.question for question in unit]}")
    return get_style_conformance_prompt(db, unit[0], schema_rows)


class StyleConformance(Validator):
    """Stage 10: the council judges whether each question is written in its required style.

    The two meanings of an ambiguous question share their text, so the council
    judges the pair once. Otherwise both meanings would send the same prompt, and a
    split verdict on two identical prompts would remove the pair.
    """

    stage_name = "style_conformance"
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
            unit_prompt=lambda unit: _shared_text_prompt(self.db, unit, self.schema_rows),
            constraint=StyleConformanceResponse,
            parse=get_style_conformance_result,
        )
