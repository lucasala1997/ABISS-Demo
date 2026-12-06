"""Stage 7: unanswerable questions must resist the council's attempts to answer them."""
from validators.validator import Validator, counted_votes, mark_writer
from dataset_dataclasses.council_tracking import (
    AttemptJudgment, ChallengerAttemptRecord, StageResult, QuestionVotes, ModelVote,
)
from validators.challenger_sql import ChallengerAttempt, generate_challenger_sqls
from validators.council import collect_council_votes, majority_yes
from validators.prompts.sql_judge_prompt import (
    get_unsolvability_judge_prompt, GTSatisfactionResponse, get_gt_satisfaction_result,
)
from dataset_dataclasses.question import Question
from models.model import Model
from db_datasets.db_dataset import DBDataset, result_has_values
from utils.prompt_utils import SCHEMA_ROWS
from models.parallel import map_models


def question_as_asked(question: Question, sql: str) -> Question:
    """Return the question as a user asks it, with a challenger's SQL, for the Stage 7 judges.

    The unanswerability explanation (stored as hidden knowledge) is left out, so that the
    judges do not read the reason why the question is unanswerable as the user's
    clarified intent.
    """
    return Question(
        db_id=question.db_id,
        question=question.question,
        evidence=question.evidence,
        sql=sql,
        category=question.category,
        question_style=question.question_style,
        question_difficulty=question.question_difficulty,
    )


class UnsolvabilityVerification(Validator):
    """
    Stage 7: validator for unsolvable questions (questions that shouldn't have an SQL answer).

    The validation process:
    1. Every council model writes SQL for the question. A copy that fails is sampled
       again, but an empty or failing query is an outcome and is not retried.
    2. An attempt that runs and returns a value that is not NULL is judged by the council with the
       satisfaction criteria of Stage 4 in a neutral prompt: the SQL is shown as a
       candidate, and the unanswerability explanation is left out. One more No
       criterion applies only here: a query that depends on a value or definition that
       the database, the question and its evidence do not give, such as an assumed
       threshold, is no answer (ASSUMED_VALUE_RULE). The context also
       says that rejecting a query that approximates the request is better than
       accepting it, even when no better query exists (APPROXIMATION_RULE). The attempt is
       accepted when its Yes votes outnumber its No votes. Every judge votes, because a
       judge without a valid answer after MAX_TRIES tries stops the run.
    3. The question is removed if any attempt is accepted (it is answerable after all).
       Otherwise it is kept. Every other attempt counts as not solved: an
       attempt without SQL or whose SQL fails (unlike in Stages 5 and 6, where such an
       attempt gives no vote),
       and an attempt that returns no rows or only NULL values, which counts as
       no rows as in Stage 2. A query without result columns,
       such as a comment-only query, is no SQL, and so is a query that reads
       no table of the database, such as a canned message: the judges never see it. A
       question without any usable attempt is therefore kept.
    Each judge's vote on each attempt is recorded in attempt_judgments, and every
    attempt, also one that the judges did not see, in challenger_attempts.

    The writer rule: the question's writer still writes an attempt and judges
    every attempt, and both are recorded with wrote_question, but neither counts while
    another council member takes part (counted_votes). Its attempt is judged like the
    others, so that the record shows what it would have changed, but an accepted attempt
    of the writer does not remove the question then. Its vote as a judge does not count,
    so an attempt is accepted only when its counted Yes votes outnumber its counted No
    votes. In a council of one model, the writer's attempt and vote count. An attempt's own author, when it is not the writer,
    still judges it, and its vote counts. With an odd council,
    the author's Yes never decides: the other counted judges must still reach a majority
    on their own. Its No can block an acceptance. With an even council, the author's
    Yes can turn a tie of the other judges into an acceptance.
    """

    stage_name = "unsolvability_verification"
    # Each question is judged on its own prompt(s) (see Validator.independent_questions)
    independent_questions = True

    def __init__(self, db: DBDataset, models: list[Model], schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        attempts_per_model: list[list[ChallengerAttempt]] = map_models(
            lambda model: generate_challenger_sqls(self.db, model, questions, include_evidence=True,
                                                   stage=f"{self.stage_name}_challenger", schema_rows=self.schema_rows),
            self.models)

        # Attempts that ran and returned rows go to the judges
        to_judge: list[tuple[int, int]] = []  # (question index, model index)
        for i in range(len(questions)):
            for midx, attempts in enumerate(attempts_per_model):
                attempt = attempts[i]
                # An attempt whose values are all NULL counts as no rows, as in Stage 2
                if attempt.usable and attempt.execution is not None and result_has_values(attempt.execution.rows):
                    to_judge.append((i, midx))
        prompts = [
            get_unsolvability_judge_prompt(self.db, question_as_asked(questions[i], attempts_per_model[midx][i].sql),
                                           self.schema_rows)  # type: ignore[arg-type]
            for i, midx in to_judge
        ]
        judge_votes = collect_council_votes(
            self.models, prompts, GTSatisfactionResponse, get_gt_satisfaction_result, stage=self.stage_name,
        )

        # solved[i][midx]: True accepted, False not solved (rejected, no rows, no SQL or
        # failing SQL)
        solved: list[list[bool]] = [[False for _ in attempts_per_model] for _ in questions]
        attempt_judgments: list[AttemptJudgment] = []
        for (i, midx), votes in zip(to_judge, judge_votes):
            mark_writer(questions[i], votes)
            # The writer's vote as a judge is recorded; counted_votes leaves it out while another member votes
            accepted = majority_yes(counted_votes(votes))
            solved[i][midx] = accepted
            attempt_judgments.append(AttemptJudgment(
                question_index=i,
                question_id=questions[i].question_id,
                question_text=questions[i].question,
                attempt_model=self.models[midx].model_name,
                attempt_sql=attempts_per_model[midx][i].sql,  # type: ignore[arg-type]
                judge_votes=votes,
                accepted=accepted,
            ))

        valids: list[bool] = []
        question_votes: list[QuestionVotes] = []
        challenger_attempts: list[ChallengerAttemptRecord] = []
        for i, question in enumerate(questions):
            per_model: list[ModelVote] = []
            for midx, model in enumerate(self.models):
                attempt = attempts_per_model[midx][i]
                challenger_attempts.append(attempt.record(i, question, model.model_name, attempt.problem))
                # A computed vote: the challenger's answer is in its attempt record, and the
                # judges' votes are in attempt_judgments
                per_model.append(ModelVote(model_name=model.model_name, vote=solved[i][midx]))
            mark_writer(question, per_model)

            # The writer's attempt is recorded; counted_votes leaves it out while another member votes
            valid = not any(vote.vote for vote in counted_votes(per_model))
            valids.append(valid)
            question_votes.append(QuestionVotes.for_question(i, question, per_model, valid))

        return StageResult(
            stage_name=self.stage_name,
            validities=valids,
            question_votes=question_votes,
            attempt_judgments=attempt_judgments,
            challenger_attempts=challenger_attempts,
        )
