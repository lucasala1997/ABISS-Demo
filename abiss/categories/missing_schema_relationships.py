from pydantic import BaseModel, Field
from typing import Annotated
from categories.category import Category
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty


class MissingSchemaRelationshipsCategory(Category):
    class MissingSchemaRelationshipsOutput(BaseModel):
        # A relationship is missing only when no join path records it,
        # declared as a foreign key or not, so a missing constraint alone is not enough
        question: Annotated[str, Field(description="A natural language question that requires connecting two or more entities that exist in the schema, where no join path records how they relate: no foreign key, no junction table, and no shared identifier or matching column that an analyst could join on. The question should be well-formed and realistic, appearing answerable at first glance because the relevant tables exist, but impossible to answer because no connection exists between them.")]
        feedback: Annotated[str, Field(description="Explanation of why this question is not solvable. Name the entities and their tables, and state what linking information is absent: no column in either table, or in any intermediate table, identifies the related instance of the other entity. Do not argue only from a missing foreign-key constraint. Say why no join on matching values would answer the question.")]

    @staticmethod
    def get_name() -> str:
        return "Missing Schema Elements"

    @staticmethod
    def get_subname() -> str | None:
        return "Missing Relationships"

    @staticmethod
    def get_definition() -> str:
        return (
            "A question is unanswerable due to Missing Relationships when the database holds the entities that the question "
            "mentions, but no join path records how they relate in the way the question requires. "
            "A join path is any chain of columns with matching values, declared as a foreign key or not: "
            "a shared identifier, code, name or date can join two tables. "
            "A missing foreign-key constraint therefore does not make a question unanswerable. "
            "The relationship is missing only when no column in the tables involved, or in any intermediate table, "
            "records which instance of one entity relates to which instance of the other. "
            "A coincidental match does not count: two tables that both store a city do not record which professor "
            "teaches which course."
        )

    @staticmethod
    def get_examples() -> list[str]:
        return [
            "List the professors for the course 'database'. (Unanswerable: both teachers and courses tables exist, but neither holds a column that identifies the other, and no table records who teaches what)",
            "Show which students are advised by which professors. (Unanswerable: students and professors tables exist, but no column or table records which professor advises which student)",
            "Find the suppliers for products in the electronics category. (Unanswerable: suppliers and products tables exist, but no column or table records which supplier provides which product)",
            "Which building is each department located in? (Unanswerable: departments and buildings tables exist, but no column or table records which department is located in which building)"
        ]

    @staticmethod
    def is_answerable() -> bool:
        return False

    @staticmethod
    def is_solvable() -> bool:
        return False

    @staticmethod
    def get_output() -> type[BaseModel]:
        return MissingSchemaRelationshipsCategory.MissingSchemaRelationshipsOutput

    @staticmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        from dataset_dataclasses.question import QuestionUnanswerable
        assert isinstance(output, MissingSchemaRelationshipsCategory.MissingSchemaRelationshipsOutput)
        return [QuestionUnanswerable(
            db_id=db_id,
            category=MissingSchemaRelationshipsCategory(),
            question=output.question,
            evidence=None,
            sql=None,
            hidden_knowledge=output.feedback,
            is_solvable=MissingSchemaRelationshipsCategory.is_solvable(),
            question_style=question_style,
            question_difficulty=question_difficulty
        )]