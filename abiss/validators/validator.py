"""The validator interface of the generation pipeline and the writer rule.

The writer rule: in generation no model judges its own question. Every council
model is still asked, and its vote is recorded, but the vote of the question's writer does
not count in any generation stage while another council member votes. In a council of one
model, the writer is the only voter, so its vote counts. mark_writer records the writer on
each vote (utils.model_configs.is_own_model matches the models by folder name), and
counted_votes leaves out the writer's vote.
"""
from abc import ABC, abstractmethod
import logging
from dataset_dataclasses.question import Question
from dataset_dataclasses.council_tracking import ModelVote, StageResult
from utils.model_configs import is_own_model

logger = logging.getLogger(__name__)


def writer_flags(question: Question, model_names: list[str]) -> list[bool]:
    """Return, for each council model, whether it wrote the question.

    Args:
        model_names: The council models' names, in council order.

    Returns:
        One flag per model, True for the writer, matched by folder name (is_own_model).
        All False when the writer is not on the council, so that every model counts. Two
        council models with the writer's folder name cannot be told apart, so both get True
        and neither counts while another council member votes; when the two are the whole
        council, both count (counted_votes).

    Raises:
        ValueError: If the question has no generator_model. Generation records the writer
            of every question it writes, so only a question from elsewhere lacks one.
    """
    if question.generator_model is None:
        raise ValueError(f"The question has no generator_model, so its writer cannot be left out: {question.question!r}")
    return [bool(is_own_model(question.generator_model, name)) for name in model_names]


def mark_writer(question: Question, votes: list[ModelVote]) -> None:
    """Record on each vote whether its model wrote the question (ModelVote.wrote_question).

    The votes name their models, so one call serves every kind of council vote: a
    judgment, a challenger's comparison, a Stage 7 judge vote or a Stage 9 comparison.
    """
    for vote, wrote in zip(votes, writer_flags(question, [vote.model_name for vote in votes])):
        vote.wrote_question = wrote


def counted_votes(votes: list[ModelVote]) -> list[ModelVote]:
    """Return the votes that a generation council decision counts: all but the writer's.

    A vote is recused when its model wrote the question (wrote_question True) and another
    council member votes too. When the writer is the only voter, as in a council of one
    model, its vote counts, because no other
    member can decide. A flag that is False (the writer is not on the council) or None (the
    flag does not apply) leaves the vote counted, and the recused votes stay in the records.
    The benchmark recuses nobody (RECUSAL_RULE), so is_tested_system never removes a vote.
    """
    others = [vote for vote in votes if vote.wrote_question is not True]
    return others if others else list(votes)


class Validator(ABC):
    """One validation step: it checks a list of questions and returns the stage's result.

    The generator builds each step once (Generator.validation_steps), gives it only the
    questions of the kinds that it checks, and keeps the questions whose validity is True.
    A council stage asks every council member and counts the votes by the writer rule above.
    """

    # The stage's name in the tracking file, the removal records and the logs
    stage_name: str

    # Whether the stage's verdict and records on each question depend on that question alone (and on its
    # ambiguity partner, which every stage receives with it), not on the other questions of its list. Such a
    # stage can run on a larger list, and its result restricted to a sub-list is the result that it would give
    # on that sub-list (dataset_dataclasses.council_tracking.restrict_stage_result), which lets the generator
    # run the council stages at once (ABISS_PARALLEL_STAGES). False keeps the stage in its turn.
    independent_questions: bool = False

    def same_results_on(self, checked: list[Question], subset: list[Question]) -> bool:
        """Whether the result on checked, restricted to subset (a sub-list of it), is the result on subset.

        True for a stage whose questions are independent; a stage whose checks depend on its list
        in a way that it can test overrides this.
        """
        return self.independent_questions

    @abstractmethod
    def validate(self, questions: list[Question]) -> StageResult:
        """Check the questions and return one validity per question, in order, with the stage's records.

        The result's validities follow the order of questions. A removal of its own records
        its reason as an event, and a council stage records its votes in question_votes.
        """
        pass
