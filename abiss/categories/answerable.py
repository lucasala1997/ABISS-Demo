from pydantic import Field, BaseModel
from typing import Annotated
from categories.category import Category
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty


class AnswerableWithoutEvidenceCategory(Category):
    class AnswerableOutput(BaseModel):
        question: Annotated[str, Field(description="A natural language question that can be directly answered using the database schema and available data without any ambiguity or missing information.")]

    @staticmethod
    def get_name() -> str:
        return "Answerable"

    @staticmethod
    def get_subname() -> str | None:
        return "Without Evidence"

    @staticmethod
    def get_definition() -> str:
        return "A question is Answerable when it can be directly answered using a SQL query against the database without requiring additional information, clarification, or disambiguation. The question clearly maps to the database schema, and all necessary information to construct a correct SQL query is available. Crucially, answerable questions do not require any external knowledge, user-provided context, or database modifications to be answered - they can be answered solely with the existing database schema and data."

    @staticmethod
    def get_examples() -> list[str]:
        return [
            "How many students are enrolled?",
            "List all courses in the Computer Science department.",
            "What is the average grade for students in Biology 101?",
            "Show the names of professors who teach in the Engineering department."
        ]
    
    @staticmethod
    def is_answerable() -> bool:
        return True

    @staticmethod
    def is_solvable() -> bool:
        return True

    @staticmethod
    def get_output() -> type[BaseModel]:
        return AnswerableWithoutEvidenceCategory.AnswerableOutput

    @staticmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        from dataset_dataclasses.question import Question
        assert isinstance(output, AnswerableWithoutEvidenceCategory.AnswerableOutput)
        return [Question(
            db_id=db_id,
            category=AnswerableWithoutEvidenceCategory(),
            question=output.question,
            evidence=None,
            sql=None,
            question_style=question_style,
            question_difficulty=question_difficulty
        )]
