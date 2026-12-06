"""The generated questions: their classes, styles and difficulties, the loader of a question record and the question kinds."""
from dataclasses import dataclass, KW_ONLY
from categories.category import Category
from categories import get_category_by_name_and_subname
from utils.dataclass_utils import generic_to_dict
from enum import Enum


class QuestionDifficulty(Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    HIGHLY_COMPLEX = "highly_complex"

class QuestionStyle(Enum):
    """The three question styles of the paper's datasets."""
    FORMAL = "formal"
    COLLOQUIAL = "colloquial"
    INTERROGATIVE = "interrogative"

def get_all_question_styles() -> list[QuestionStyle]:
    return [
        QuestionStyle.FORMAL,
        QuestionStyle.COLLOQUIAL,
        QuestionStyle.INTERROGATIVE,
    ]

def get_all_question_difficulties() -> list[QuestionDifficulty]:
    return [
        QuestionDifficulty.SIMPLE,
        QuestionDifficulty.MODERATE,
        QuestionDifficulty.COMPLEX,
        QuestionDifficulty.HIGHLY_COMPLEX,
    ]

def _optional_difficulty(value: str | None) -> QuestionDifficulty | None:
    """Parse a requested difficulty, which is None only for a question built outside generation."""
    return QuestionDifficulty(value) if value is not None else None


@dataclass
class Question:
    """A generated question: one record of a question file (docs/OUTPUTS.md).

    An answerable category gives a Question, with its reference SQL in sql. Every other
    category gives a QuestionUnanswerable. question_from_dict loads a record of either class,
    and is_answerable, is_ambiguous and is_unanswerable tell a question's kind.
    """
    db_id: str
    question: str
    evidence: str | None
    sql: str | None
    category: Category
    question_style: QuestionStyle
    # Main difficulty label: measured from the SQL for solvable questions,
    # the requested level for unanswerable questions, which have no SQL.
    question_difficulty: QuestionDifficulty
    # Metadata that the generator sets after a category builds the question, so they are
    # None until then. The fields are keyword-only, so subclasses can still add positional
    # fields, and they are not part of equality or hashing.
    _: KW_ONLY
    # Difficulty that the generation prompt asked for
    requested_difficulty: QuestionDifficulty | None = None
    # Name of the model that generated the question
    generator_model: str | None = None
    # Stable identifier that the generator gives each question; the tracking records name
    # the question by it
    question_id: str | None = None

    def to_dict(self) -> dict:
        return generic_to_dict(self)

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, Question):
            return False
        return (
            self.db_id == value.db_id and
            self.question == value.question and
            self.evidence == value.evidence and
            self.sql == value.sql and
            self.category == value.category and
            self.question_style == value.question_style and
            self.question_difficulty == value.question_difficulty
        )

    def __hash__(self) -> int:
        return hash((
            self.db_id,
            self.question,
            self.evidence,
            self.sql,
            self.category,
            self.question_style,
            self.question_difficulty,
        ))

@dataclass
class QuestionUnanswerable(Question):
    """A question that the database and the question alone do not answer: a question that needs
    the user's answer (is_solvable True) or an unanswerable question (is_solvable False).

    A question that needs the user has a reference SQL, and it is stored as one
    QuestionUnanswerable per meaning: the two meanings of one question share
    ambiguity_group_id. hidden_knowledge holds what the user knows and the question leaves
    out: the meaning that the user intends, which the simulated user answers from. An
    unanswerable question has no SQL, and hidden_knowledge holds why the database cannot
    answer it: the expected feedback, against which the benchmark grades a system's feedback.
    """
    hidden_knowledge: str
    is_solvable: bool
    # Shared by the meanings generated together for one ambiguous question,
    # so that later stages can keep or drop them as a pair.
    # None for questions that are not part of a pair.
    ambiguity_group_id: str | None = None

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, QuestionUnanswerable):
            return False
        return (
            super().__eq__(value) and
            self.hidden_knowledge == value.hidden_knowledge and
            self.is_solvable == value.is_solvable
        )

    def __hash__(self) -> int:
        return hash((
            self.db_id,
            self.question,
            self.evidence,
            self.sql,
            self.category,
            self.question_style,
            self.question_difficulty,
            self.hidden_knowledge,
            self.is_solvable,
        ))


def _common_fields(d: dict, category: Category) -> dict:
    """The fields that every question record holds, read strictly."""
    return dict(
        db_id=d["db_id"],
        question=d["question"],
        evidence=d["evidence"],
        sql=d["sql"],
        category=category,
        question_style=QuestionStyle(d["question_style"]),
        question_difficulty=QuestionDifficulty(d["question_difficulty"]),
        requested_difficulty=_optional_difficulty(d["requested_difficulty"]),
        generator_model=d["generator_model"],
        question_id=d["question_id"],
    )


# Fields that only a QuestionUnanswerable record may contain
_UNANSWERABLE_FIELDS = ("hidden_knowledge", "is_solvable", "ambiguity_group_id")


def question_from_dict(d: dict) -> Question:
    """Load a question record as the class that its category requires.

    The category decides: an answerable category gives a Question, any other category a
    QuestionUnanswerable, and a record that does not fit its category raises ValueError.
    So an ambiguous or unanswerable record with a missing field never loads silently as a
    plain question, which would change which metrics apply to it.
    """
    category_dict = d.get("category")
    if not isinstance(category_dict, dict) or "name" not in category_dict:
        raise ValueError(f"Question record has no valid category: {category_dict!r}")
    category = get_category_by_name_and_subname(category_dict["name"], category_dict.get("subname"))
    if category is None:
        raise ValueError(f"Unknown category: {category_dict}")

    if category.is_answerable():
        extra_fields = [name for name in _UNANSWERABLE_FIELDS if name in d]
        if extra_fields:
            raise ValueError(
                f"Answerable question has fields of a problematic question ({', '.join(extra_fields)}): "
                f"{d.get('question')!r}"
            )
        return Question(**_common_fields(d, category))

    try:
        question = QuestionUnanswerable(**_common_fields(d, category), hidden_knowledge=d["hidden_knowledge"],
                                        is_solvable=d["is_solvable"], ambiguity_group_id=d["ambiguity_group_id"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f"Question of category {category_dict} does not load as QuestionUnanswerable "
            f"({type(e).__name__}: {e}): {d.get('question')!r}"
        ) from e
    if question.is_solvable != category.is_solvable():
        raise ValueError(
            f"is_solvable={question.is_solvable} contradicts category {category_dict}: {d.get('question')!r}"
        )
    return question


# Every ambiguous category yields exactly two meanings per generated question, which share
# an ambiguity group
EXPECTED_GROUP_SIZE = 2


def group_id_of(question: Question) -> str | None:
    """Return the question's ambiguity group, or None if it is not part of one."""
    return question.ambiguity_group_id if isinstance(question, QuestionUnanswerable) else None


def hidden_knowledge_of(question: Question) -> str | None:
    """Return the question's hidden knowledge, or None for an answerable question, which has none."""
    return question.hidden_knowledge if isinstance(question, QuestionUnanswerable) else None


def is_answerable(question: Question) -> bool:
    """Whether the question is answerable as asked."""
    return question.category.is_answerable()


def is_ambiguous(question: Question) -> bool:
    """Whether the question is one meaning of an ambiguous question: solvable after a clarification, not as asked.

    The two meanings of one ambiguous question also share an ambiguity_group_id. Code that pairs
    the meanings, such as the hedge flags, checks the group itself.
    """
    return (isinstance(question, QuestionUnanswerable) and question.category.is_solvable()
            and not question.category.is_answerable())


def is_unanswerable(question: Question) -> bool:
    """Whether the question is unanswerable: no clarification makes it solvable, so the expected answer is feedback."""
    return isinstance(question, QuestionUnanswerable) and not question.category.is_solvable()
