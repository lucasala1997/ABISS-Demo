"""A scripted member of the simulated-user council, its scripted labels and answers, and conversations and a council to test it on."""
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.improper_question import ImproperQuestionCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from dataset_dataclasses.benchmark import CategoryUse, Conversation, Interaction, SystemResponse
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from models.model import ConstrainedAnswer
from tests.helpers.models import FakeModel
from users.answer_check import EMPTY_SCHEMA
from users.prompts.user_answer_prompt import UserAnswerModel
from users.prompts.user_label_prompt import UserClassifyAnswerable, UserClassifySolvable
from users.simulated_user import SimulatedUser


SQL = "SELECT name FROM students ORDER BY enrollment_date DESC LIMIT 10"  # nodes 1 to 4
# Nodes: 1 SELECT name, 2 FROM students, 3 ORDER_BY, 4 LIMIT. On an answerable question only 3 and 4 are selectable.
ANSWERABLE_SQL = "SELECT name FROM students ORDER BY name ASC LIMIT 20"
HIDDEN_KNOWLEDGE = "Recent means enrolled in the last 6 months"


class FakeCouncilModel(FakeModel):
    """Scripted council member.

    Each script entry gives the copied response of one kind of request: a value, None for
    a copy that failed, or a function (prompt, constraint) -> value. A list gives one
    entry per try, indexed by the retry index. The retries come from the base class
    (Model.generate_batch_with_retries). The member counts its loads and closes.
    """

    def __init__(self, name, label=None, answer=None, traced=False):
        super().__init__(model_name=name)
        self.script = {"label": label, "answer": answer}
        # A traced member gives answer k the trace id "<name>-call<k>", as if a trace log were set
        self.traced = traced
        self.calls: list[tuple[str | None, str, int, object, type]] = []  # (stage, kind, retry index, prompt, constraint)
        self.loads: int = 0
        self.closes: int = 0

    def _do_init(self):
        self.loads += 1

    def _do_close(self):
        self.closes += 1

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        answers = []
        for prompt, constraint in zip(prompts, constraints):
            if issubclass(constraint, (UserClassifySolvable, UserClassifyAnswerable)):
                kind = "label"
            elif constraint is UserAnswerModel:
                kind = "answer"
            else:
                raise AssertionError(f"The simulated user makes no {constraint.__name__} request.")
            self.calls.append((self._log_tag, kind, retry_index, prompt, constraint))
            value = self.script[kind]
            if isinstance(value, list):
                value = value[retry_index]
            response = value(prompt, constraint) if callable(value) else value
            answers.append(ConstrainedAnswer(response=response,
                                             status="copied" if response is not None else "copy_failed",
                                             free_answer=f"free {kind} of {self.model_name}",
                                             forced_closure=False,
                                             trace_id=f"{self.model_name}-call{len(self.calls)}" if self.traced else None))
        return answers

    def retry_indices(self, kind):
        """The retry index of each call of this kind, in call order."""
        return [retry_index for _, k, retry_index, _, _ in self.calls if k == kind]


# The label scripts build the request's own constraint, so they fail like the engine would
# if they named a node that the request does not offer
def relevant(prompt=None, constraint=UserClassifySolvable):
    return constraint(relevancy="Relevant", node_ids=[])


def irrelevant(prompt=None, constraint=UserClassifySolvable):
    return constraint(relevancy="Irrelevant", node_ids=[])


def technical(*node_ids):
    return lambda prompt, constraint: constraint(relevancy="Technical", node_ids=list(node_ids))


def says(text):
    return lambda prompt, constraint: UserAnswerModel(answer=text)


def user_turn(system_question="What do you mean by recent?", style=QuestionStyle.COLLOQUIAL, solvable=True, sql=SQL,
          question="Show me recent students", hidden_knowledge=HIDDEN_KNOWLEDGE):
    """A turn on an ambiguous question (solvable) or on an unanswerable one, in database "school"."""
    category = LexicalVaguenessCategory() if solvable else ImproperQuestionCategory()
    unanswerable = QuestionUnanswerable(
        db_id="school", question=question, evidence="Recent refers to enrollment.",
        sql=sql if solvable else None, category=category, question_style=style,
        question_difficulty=QuestionDifficulty.SIMPLE,
        hidden_knowledge=hidden_knowledge, is_solvable=solvable,
    )
    return Conversation(
        question=unanswerable,
        interactions=[Interaction(system_response=SystemResponse(system_question=system_question))],
        category_use=CategoryUse.GROUND_TRUTH,
    )


def answerable_user_turn(system_question="How should I sort them?", sql=ANSWERABLE_SQL, question="List all students"):
    """A turn on an answerable question, in database "school"."""
    answerable = Question(
        db_id="school", question=question, evidence=None, sql=sql,
        category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
        question_difficulty=QuestionDifficulty.SIMPLE,
    )
    return Conversation(
        question=answerable,
        interactions=[Interaction(system_response=SystemResponse(system_question=system_question))],
        category_use=CategoryUse.GROUND_TRUTH,
    )


def make_user(models, schema=EMPTY_SCHEMA, column_descriptions=None):
    """A council over a dataset without files: the schema names and the column descriptions of "school" are seeded.

    Without column_descriptions the database has none, as a Spider database.
    """
    user = SimulatedUser(None, models, "council")  # type: ignore[arg-type]
    user._schema_cache["school"] = schema
    user._column_descriptions_cache["school"] = column_descriptions or {}
    return user


def answer_prompts(member: FakeCouncilModel) -> list[str]:
    """The answer prompts that a council member received, in order."""
    return [prompt for _, kind, _, prompt, _ in member.calls if kind == "answer"]
