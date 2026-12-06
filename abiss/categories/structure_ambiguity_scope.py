from pydantic import BaseModel, Field
from typing import Annotated
from categories.category import Category
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty


class StructureAmbiguityScopeCategory(Category):
    class StructureAmbiguityScopeOutput(BaseModel):
        # Two collective readings that a real user means, and no 'each' or
        # 'every' with an aggregate, which allow only the distributive reading
        question: Annotated[str, Field(description="A natural language question containing scope ambiguity, where a quantified or plural noun phrase can be read collectively (the items common to all the entities, or one combined value over them) or distributively (each entity separately). Both readings must be ones that a real user could intend. With an aggregate, use 'all' or a plural, never 'each' or 'every'. The ambiguity must arise from quantifier scope, NOT from modifier attachment to a conjunction.")]
        hidden_knowledge_collective: Annotated[str, Field(description="The user's clarification, in the user's words, that they mean the entities together. Say which form: the items common to all of them, or one combined value. For an average or a ratio, also say over what it is computed. For example: 'I mean the courses that every department offers, the ones they all have in common.'")]
        hidden_knowledge_distributive: Annotated[str, Field(description="The user's clarification, in the user's words, that they mean each entity separately. For example: 'I want each department's courses, listed per department.'")]

    @staticmethod
    def get_name() -> str:
        return "Structure Ambiguity"

    @staticmethod
    def get_subname() -> str | None:
        return "Scope Ambiguity"

    @staticmethod
    def get_definition() -> str:
        return (
            "Scope Ambiguity arises when a quantified or plural noun phrase, such as 'every department', 'all stores' "
            "or 'the departments', can be read in two ways that a real user could intend. "
            "In the distributive reading, the request applies to each entity separately: one answer per entity. "
            "In the collective reading, the request applies to the entities together, in one of two forms. "
            "For a listing question, the collective reading asks for the items common to all the entities "
            "(e.g., 'Which courses does every department offer?' meaning the courses that all departments offer). "
            "For an aggregate, it asks for one combined value over all the entities "
            "(e.g., 'What is the average salary of all departments?' meaning one overall average). "
            "With an aggregate, only 'all' or a plural allows both readings: 'each' and 'every' allow only the distributive reading. "
            "These readings yield structurally different SQL: the distributive reading groups by entity, "
            "while the collective reading uses a 'common to all' condition "
            "(GROUP BY ... HAVING COUNT(DISTINCT ...) equal to the number of entities) or one flat aggregate. "
            "This is not about which noun a modifier attaches to in a conjunction."
        )

    @staticmethod
    def get_examples() -> list[str]:
        return [
            "Which courses does every department offer? (collective: the courses that all departments offer in common; distributive: each department's own courses)",
            "Which projects did all the employees work on? (collective: the projects shared by all employees; distributive: each employee's projects)",
            "What is the average salary of all departments? (collective: one overall average across all departments; distributive: one average per department)",
            "Show the total revenue of the stores. (collective: one combined total; distributive: one total per store)"
        ]

    @staticmethod
    def is_answerable() -> bool:
        return False

    @staticmethod
    def is_solvable() -> bool:
        return True

    @staticmethod
    def get_output() -> type[BaseModel]:
        return StructureAmbiguityScopeCategory.StructureAmbiguityScopeOutput

    @staticmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        from dataset_dataclasses.question import QuestionUnanswerable
        assert isinstance(output, StructureAmbiguityScopeCategory.StructureAmbiguityScopeOutput)
        return [QuestionUnanswerable(
            db_id=db_id,
            category=StructureAmbiguityScopeCategory(),
            question=output.question,
            evidence=None,
            sql=None,
            hidden_knowledge=hk,
            is_solvable=StructureAmbiguityScopeCategory.is_solvable(),
            question_style=question_style,
            question_difficulty=question_difficulty
        ) for hk in [
            output.hidden_knowledge_collective,
            output.hidden_knowledge_distributive
        ]]