"""The interface of a category of the taxonomy (docs/guides/ADD_CATEGORY.md)."""
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty
from pydantic import BaseModel


class Category(ABC):
    """One category of the taxonomy: its texts, its kind and how a writer's answer becomes questions.

    The question writers, the category judges of Stages 3 and 9, the tested systems' classification
    step and the benchmark's category uses read these texts. The registry, get_all_categories()
    in categories/__init__.py, lists one instance of each category. Two categories are equal when
    their name and subname are equal.
    """

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        """Return the category's name, the first part of its label."""
        pass

    @staticmethod
    @abstractmethod
    def get_subname() -> str | None:
        """Return the category's subname, or None for a category without one."""
        pass

    @staticmethod
    @abstractmethod
    def get_definition() -> str:
        """Return the definition that the prompts show. It describes only this category."""
        pass

    def get_label(self) -> str:
        """The category's one label: "Name (Subname)", or "Name" without a subname.

        Every prompt shows the category under this label, and the classifier answers with
        it, so a change of a name or subname reaches every prompt.
        """
        subname = self.get_subname()
        return f"{self.get_name()} ({subname})" if subname else self.get_name()

    @staticmethod
    @abstractmethod
    def get_examples() -> list[str]:
        """Return at least one example question of the category. The prompts show the examples next to the definition."""
        pass

    @staticmethod
    @abstractmethod
    def is_answerable() -> bool:
        """Return whether a question of the category is answerable as asked. With is_solvable, it gives the kind."""
        pass

    @staticmethod
    @abstractmethod
    def is_solvable() -> bool:
        """Return whether each question of the category has a reference SQL: true for answerable and ambiguous."""
        pass

    @staticmethod
    def is_database_independent() -> bool:
        """Return whether the category's questions do not depend on their database.

        Such a question, for example a greeting or a general-knowledge question, reads the
        same on every database, so Stage 1 treats the same text on two databases of one run
        as a duplicate. Most categories depend on their database and keep
        this default.
        """
        return False

    @staticmethod
    @abstractmethod
    def get_output() -> type[BaseModel]:
        """Return the pydantic model of the writer's answer, with a question field and a description on every field."""
        pass

    @staticmethod
    @abstractmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        """Turn the writer's answer into question objects.

        An answerable category returns one Question, an unanswerable category one
        QuestionUnanswerable with its feedback in hidden_knowledge, and an ambiguous category
        exactly two QuestionUnanswerable objects, one per meaning (EXPECTED_GROUP_SIZE).
        """
        pass

    def to_dict(self) -> dict:
        return {
            "name": self.get_name(),
            "subname": self.get_subname(),
            "answerable": self.is_answerable(),
            "solvable": self.is_solvable()
        }
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Category):
            return NotImplemented
        return self.get_name() == other.get_name() and self.get_subname() == other.get_subname()

    def __hash__(self) -> int:
        # Defining __eq__ alone makes a class unhashable, so Question.__hash__ would raise.
        # The hash uses the same fields as __eq__, so equal categories hash equally.
        return hash((self.get_name(), self.get_subname()))