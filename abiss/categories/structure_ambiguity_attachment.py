from pydantic import BaseModel, Field
from typing import Annotated
from categories.category import Category
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty


class StructureAmbiguityAttachmentCategory(Category):
    class StructureAmbiguityAttachmentOutput(BaseModel):
        question: Annotated[str, Field(description="A natural language question in which a modifier follows a conjunction of two separate nouns ('A and B [modifier]'), belongs to their noun phrase and fits both nouns, so that it can attach to the nearest noun only (low attachment) or to both (high attachment). The ambiguity must arise purely from sentence structure.")]
        hidden_knowledge_last_only: Annotated[str, Field(description="A statement clarifying that the modifier attaches only to the nearest element (low attachment). It should clearly identify which element(s) the modifier applies to and which it does not. For example: 'The condition in engineering applies only to students, not to professors.'")]
        hidden_knowledge_all_elements: Annotated[str, Field(description="A statement clarifying that the modifier attaches to the entire conjunction (high attachment). It should clearly state that all elements are affected by the modifier. For example: 'The condition in engineering applies to both professors and students.'")]

    @staticmethod
    def get_name() -> str:
        return "Structure Ambiguity"

    @staticmethod
    def get_subname() -> str | None:
        return "Attachment Ambiguity"

    @staticmethod
    def get_definition() -> str:
        return (
            "Attachment Ambiguity occurs when a modifier follows a conjunction of two nouns and can attach either to "
            "the nearest noun only (low attachment) or to both (high attachment): in 'professors and students in "
            "engineering', either only the students or both groups must be in engineering. The modifier is part of the "
            "noun phrase, such as a prepositional phrase, a relative clause ('suppliers and manufacturers who are "
            "certified') or a participle ('managers and employees hired after 2020'). The two nouns must name separate "
            "sets of entities, and the modifier must fit both. Two words that describe one noun ('male and female "
            "clients', 'home and away teams') and a condition that is the predicate of the sentence ('which clients and "
            "accounts are located in Prague') do not create this ambiguity. The two readings produce SQL queries with "
            "different filtering scopes. This is not about whether a quantified or plural noun phrase, such as 'every "
            "department' or 'all stores', applies to the entities together or to each one separately."
        )

    @staticmethod
    def get_examples() -> list[str]:
        return [
            "List the professors and students in engineering. (Attachment ambiguity: does 'in engineering' modify only 'students' or both 'professors and students'?)",
            "Find the suppliers and manufacturers who are certified organic. (Attachment ambiguity: does the relative clause 'who are certified organic' apply only to 'manufacturers' or to both 'suppliers and manufacturers'?)",
            "Display the managers and employees hired after 2020. (Attachment ambiguity: does the participial phrase 'hired after 2020' filter only 'employees' or both 'managers and employees'?)",
            "Show the songs and albums released in 2023. (Attachment ambiguity: does 'released in 2023' apply only to 'albums' or to both 'songs and albums'?)"
        ]

    @staticmethod
    def is_answerable() -> bool:
        return False

    @staticmethod
    def is_solvable() -> bool:
        return True

    @staticmethod
    def get_output() -> type[BaseModel]:
        return StructureAmbiguityAttachmentCategory.StructureAmbiguityAttachmentOutput

    @staticmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        from dataset_dataclasses.question import QuestionUnanswerable
        assert isinstance(output, StructureAmbiguityAttachmentCategory.StructureAmbiguityAttachmentOutput)
        return [QuestionUnanswerable(
            db_id=db_id,
            category=StructureAmbiguityAttachmentCategory(),
            question=output.question,
            evidence=None,
            sql=None,
            hidden_knowledge=hk,
            is_solvable=StructureAmbiguityAttachmentCategory.is_solvable(),
            question_style=question_style,
            question_difficulty=question_difficulty
        ) for hk in [
            output.hidden_knowledge_last_only,
            output.hidden_knowledge_all_elements
        ]]