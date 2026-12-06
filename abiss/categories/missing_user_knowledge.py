from pydantic import BaseModel, Field
from typing import Annotated
from categories.category import Category
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty


class MissingUserKnowledgeCategory(Category):
    class MissingUserKnowledgeOutput(BaseModel):
        question: Annotated[str, Field(description="A natural language question containing user-specific references (e.g., 'my department', 'our projects', 'my courses', 'I am enrolled in') whose interpretation depends on knowing WHO is asking. The question MUST contain explicit user-referencing pronouns or possessives ('my', 'our', 'I', 'me', 'we'). The ambiguity is about user identity.")]
        # Two user contexts, so that the question has two meanings like the other
        # ambiguous categories. The facts must name things that exist in this database,
        # or the pair returns empty results. The descriptions name no example value, so that a
        # model takes the values from the schema instead of copying an example.
        hidden_knowledge_first_user: Annotated[str, Field(description="The objective user-specific fact that resolves the ambiguity for a first user. It should state a concrete fact about the user's identity or affiliation, for example who the user is, or which department or team the user belongs to. The fact itself is not in the database, but what it names, such as the person, department or team, must exist in this database.")]
        hidden_knowledge_second_user: Annotated[str, Field(description="The objective user-specific fact that resolves the ambiguity for a second, different user. It should state a fact of the same kind that names something else in this database.")]

    @staticmethod
    def get_name() -> str:
        return "Missing User Knowledge"

    @staticmethod
    def get_subname() -> str | None:
        return None

    @staticmethod
    def get_definition() -> str:
        return (
            "A question is ambiguous due to Missing User Knowledge when its interpretation depends on objective but user-specific facts "
            "absent from the database or knowledge base. "
            "These questions contain explicit references to user context — pronouns or possessives like 'my', 'our', 'I', 'me', 'we' — "
            "that require knowing who is asking the question and their specific attributes or affiliations. "
            "Without this user-specific information, the question cannot be resolved into a concrete SQL query. "
            "The distinguishing marker is the presence of user-referencing language that ties the query to a specific person's identity."
        )

    @staticmethod
    def get_examples() -> list[str]:
        return [
            "List the students in my department. (Missing user knowledge: requires knowing which department the user belongs to, to resolve 'my')",
            "Show all projects I'm working on. (Missing user knowledge: requires knowing the user's employee ID to resolve 'I')",
            "Display our team's sales figures. (Missing user knowledge: requires knowing which team the user belongs to, to resolve 'our')",
            "How many tasks are assigned to me this week? (Missing user knowledge: requires knowing the user's identity to resolve 'me')"
        ]

    @staticmethod
    def is_answerable() -> bool:
        return False

    @staticmethod
    def is_solvable() -> bool:
        return True

    @staticmethod
    def get_output() -> type[BaseModel]:
        return MissingUserKnowledgeCategory.MissingUserKnowledgeOutput

    @staticmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        from dataset_dataclasses.question import QuestionUnanswerable
        assert isinstance(output, MissingUserKnowledgeCategory.MissingUserKnowledgeOutput)
        return [QuestionUnanswerable(
            db_id=db_id,
            category=MissingUserKnowledgeCategory(),
            question=output.question,
            evidence=None,
            sql=None,
            hidden_knowledge=hk,
            is_solvable=MissingUserKnowledgeCategory.is_solvable(),
            question_style=question_style,
            question_difficulty=question_difficulty
        ) for hk in [
            output.hidden_knowledge_first_user,
            output.hidden_knowledge_second_user
        ]]
