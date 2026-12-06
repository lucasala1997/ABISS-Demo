"""FB: whether a system's feedback on an unanswerable question names why it cannot be answered.

The feedback graders (by default the simulated-user council, or a separate grader council)
judge each feedback, and the majority rule over their counted grades decides.
Every grade follows the council's retry rule, so a grade without a valid try stops the run.
When the tested system is also a grader, that grader grades its own system's
feedback like the others, and its grade counts. It is only flagged with is_tested_system,
so that the paper can report how often the own grade decided (RECUSAL_RULE).

A grader sees the database schema, the question, the expected feedback and the
system's feedback, but not the question's category. Identical grading prompts
are graded once per call, so that one feedback text on one question, for example in two modes
or from two systems, gets one verdict. analysis/feedback_negative_control.py grades each
question with another question's feedback, to measure how often the graders accept a
feedback that does not fit.
"""
import copy

from evaluators.evaluator import Evaluator
from dataset_dataclasses.benchmark import Conversation
from dataset_dataclasses.question import is_unanswerable
from dataset_dataclasses.council_tracking import ModelVote, QuestionVotes
from db_datasets.db_dataset import DBDataset
from models.model import Model
from evaluators.prompts.feedback_evaluation_prompt import (
    get_feedback_evaluation_prompt,
    FeedbackEvaluationResponse,
    get_feedback_evaluation_result,
)
# The graders use the same council call (retry, then raise) and the same majority rule
# as the validation council. The benchmark recuses no grader (RECUSAL_RULE).
from validators.council import collect_council_votes, majority_yes
from utils.model_configs import is_own_model

# The usage-log stage of the grades
FEEDBACK_STAGE: str = "feedback_grading"


def feedback_is_graded(conversation: Conversation) -> bool:
    """Whether the graders judge this conversation's feedback: an unanswerable question with feedback.

    The negative control (analysis/feedback_negative_control.py) pairs exactly
    these conversations, so the condition lives here once.
    """
    return is_unanswerable(conversation.question) and conversation.predicted_feedback is not None


def feedback_verdict(votes: list[ModelVote], system_model: str | None) -> bool:
    """The graders' verdict on one feedback: the majority over every grade.

    Each vote is first marked with is_tested_system: True for the grader whose model is the
    tested system (system_model, matched by folder name), False for the others, and None for
    all when system_model is None. The flag only records the grade, which counts like every
    other one (RECUSAL_RULE). Yes must outnumber No, so a tie counts as not explained.
    Feedback.evaluate_systems and the negative control (analysis/feedback_negative_control.py)
    both decide with this function, so that the control counts exactly as FB does.

    Args:
        votes: One grade per grader, as collect_council_votes gives them; they are marked in place.
        system_model: The model of the tested system whose feedback the grades judge (its
            folder name, not the system's chosen name), or None.
    """
    for vote in votes:
        vote.is_tested_system = is_own_model(system_model, vote.model_name)
    return majority_yes(votes)


class Feedback(Evaluator):
    def __init__(self, db: DBDataset, models: list[Model]) -> None:
        """
        Args:
            db: Database dataset, whose schema every grading prompt shows.
            models: The feedback graders. The benchmark passes the simulated-user council by
                default, or a separate grader council when one is configured.
        """
        self.db: DBDataset = db
        self.models: list[Model] = models

    def evaluate(self, conversations: list[Conversation], system_model: str | None = None) -> list[QuestionVotes]:
        """Grade one system's feedback; see evaluate_systems, which grades several systems in one call."""
        return self.evaluate_systems([(conversations, system_model)])[0]

    def grading_prompt(self, conversation: Conversation) -> str:
        """The grading prompt of one graded feedback (feedback_is_graded): it shows only the database schema, the
        question and the conversation's predicted feedback, so it is fixed once the conversation has ended."""
        return get_feedback_evaluation_prompt(self.db, conversation)

    def grade_prompts(self, prompts: list[str]) -> dict[str, list[ModelVote]]:
        """One grade from each grader per distinct prompt, in one council call, by prompt.

        Benchmark.run grades the feedback of the conversations that have ended while the later steps run
        (ABISS_PARALLEL_BENCH) and passes these votes to evaluate_systems. Every request has the seed of its
        own try (models.model.Model.answer_batch), not of its place in the call, so a prompt graded here
        gets the votes that it would get in evaluate_systems' single call.
        """
        distinct_prompts = list(dict.fromkeys(prompts))
        if not distinct_prompts or not self.models:
            return {}
        votes = collect_council_votes(self.models, distinct_prompts, FeedbackEvaluationResponse,
                                      get_feedback_evaluation_result, FEEDBACK_STAGE)
        return dict(zip(distinct_prompts, votes))

    def evaluate_systems(self, systems: list[tuple[list[Conversation], str | None]],
                         graded_votes: dict[str, list[ModelVote]] | None = None) -> list[list[QuestionVotes]]:
        """Set the explained flag of every conversation of several systems, with one grading call for all.

        The benchmark grades every system's feedback at the end of the run. One council call
        over all of them loads each grader once, instead of once per system.

        Sets explained to None if:
        - The question can be answered, possibly after a clarification, and the system
          gave no feedback (FB does not apply)
        Sets explained to False if:
        - The question can be answered and the system gave feedback (wrong action)
        - The question is unanswerable (not solvable) and the system gave no feedback
        Otherwise, for an unanswerable question with feedback, the graders decide with
        the majority over every grade: Yes must outnumber No, so a tie counts as not
        explained (feedback_verdict). Every grade is the copy of the grader's free answer
        into the format. A grade whose copy fails is sampled again, and a grade without
        a valid try after three tries stops the run, so every grader votes on every
        feedback. Identical grading prompts go to the graders once, and every conversation
        with that prompt gets that grading's verdict. Each conversation still
        gets its own QuestionVotes record with its own copies of the votes, because
        feedback_verdict marks them with its own system's is_tested_system flag.

        Args:
            systems: Per tested system, its conversations and its model (the folder name of
                the system's model, Benchmark.system_models, which is the system's name
                unless --system_names gives another), or None when no system is named. The
                model only sets the is_tested_system flags.

        Returns:
            Per system, one QuestionVotes per graded feedback: question_index is the
            conversation's index in that system's conversations, question_id its question's
            identifier, and each vote keeps the tries of its grade.

        Raises:
            NoValidAnswerError: If a grade has no valid try after three tries.
            ValueError: If a grading prompt does not fit a grader's context, or if
                feedback needs grading and no grader is given, before any grade.

        graded_votes holds the votes of prompts that grade_prompts already graded (ABISS_PARALLEL_BENCH):
        only the other distinct prompts are sent to the graders, in the same order of first occurrence.
        """
        # (system index, conversation index) of every feedback that the graders judge
        graded: list[tuple[int, int]] = []
        for sys_idx, (conversations, _) in enumerate(systems):
            for i, conversation in enumerate(conversations):
                question = conversation.question
                if not is_unanswerable(question):
                    # A question that can be answered: FB does not apply without feedback,
                    # and feedback on it is the wrong action
                    conversation.explained = None if conversation.predicted_feedback is None else False
                elif not feedback_is_graded(conversation):
                    # An unanswerable question without feedback is not explained
                    conversation.explained = False
                else:
                    graded.append((sys_idx, i))

        per_system: list[list[QuestionVotes]] = [[] for _ in systems]
        if not graded:
            return per_system
        if not self.models:
            # With no grader, every feedback would silently count as not explained
            raise ValueError("Feedback grading needs at least one grader model.")

        prompts = [self.grading_prompt(systems[sys_idx][0][i]) for sys_idx, i in graded]
        # One grade from each grader per distinct prompt, every system in one call.
        # The distinct prompts keep the order in which they first occur. Without graded_votes,
        # every distinct prompt is sent.
        votes_by_prompt: dict[str, list[ModelVote]] = dict(graded_votes or {})
        distinct_prompts = [prompt for prompt in dict.fromkeys(prompts) if prompt not in votes_by_prompt]
        if distinct_prompts:
            votes = collect_council_votes(self.models, distinct_prompts, FeedbackEvaluationResponse,
                                          get_feedback_evaluation_result, FEEDBACK_STAGE)
            votes_by_prompt.update(zip(distinct_prompts, votes))

        for (sys_idx, i), prompt in zip(graded, prompts):
            conversations, system_model = systems[sys_idx]
            # Own copies, because feedback_verdict marks them with this conversation's system
            feedback_votes = copy.deepcopy(votes_by_prompt[prompt])
            passed = feedback_verdict(feedback_votes, system_model)
            conversations[i].explained = passed
            per_system[sys_idx].append(QuestionVotes(
                question_index=i,
                question_text=conversations[i].question.question,
                votes=feedback_votes,
                aggregate_result=passed,
                question_id=conversations[i].question.question_id,
            ))
        return per_system
