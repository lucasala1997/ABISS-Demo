"""Stage 6, information sufficiency: with the withheld information, a council model other than the writer must reach each reference."""
from collections import Counter
from utils.prompt_utils import SCHEMA_ROWS
import logging
from dataset_dataclasses.council_tracking import (
    ModelVote, QuestionVotes, EVENT_REFERENCE_NOT_REACHED, StageEvent, StageResult,
)
from dataset_dataclasses.question import Question
from db_datasets.db_dataset import DBDataset
from models.model import Model
from validators.challenger_sql import challenger_votes, generate_challenger_sqls
from validators.validator import Validator, counted_votes
from models.parallel import map_models

logger = logging.getLogger(__name__)

# Stage 6 samples with the base seed plus this offset. Its prompt is the
# writer's Phase 2 prompt, so with the same seed the writer would mostly repeat its own query.
# Phase 2 samples one answer per prompt, so it and its retries use the seeds base to
# base + MAX_TRIES - 1, and the offset lies beyond them.
SUFFICIENCY_SEED_OFFSET: int = 1000


def _outcome(vote: ModelVote, problem: str | None, counted: bool) -> str:
    """Describe one model's outcome for the removal record."""
    if vote.vote is True:
        text = "reached the reference"
    elif vote.vote is False:
        text = "another result"
    else:
        text = f"no result ({problem})"
    if vote.wrote_question:
        text += ", the writer, counted as the only council model" if counted else ", the writer, not counted"
    return f"{vote.model_name}: {text}"


class InformationSufficiency(Validator):
    """Stage 6: the information that a system must obtain is enough to reach each reference.

    The challengers get the withheld information and must reach the reference, so
    that the clarification that a user gives in the benchmark can lead a system to the
    answer, and a wrong reference, which no correct query matches, is
    removed. The meanings of an ambiguous question that reach this stage already have
    references that EX tells apart, because Stage 2 removes the other pairs. The stage
    checks every solvable question left:

        Question type               What each challenger sees
        Answerable                  the question alone
        Answerable With Evidence    the question and its evidence
        each ambiguous meaning      the question, its evidence and that meaning's hidden knowledge
        Missing User Knowledge      the question and that user's hidden knowledge

    An unanswerable question has no reference, so it is not checked. The prompt is the
    challengers' prompt with the information switched on, so no prompt text is new: it
    holds the question's evidence and hidden knowledge, when it has them, and no
    difficulty level.

    A model reaches the reference when its result equals the reference result under the EX
    comparator, with the challengers' time limit. An attempt without SQL, whose
    SQL fails, returns no result columns or reads no table of the database, or whose
    comparison has no result, does not reach it. A question passes when at least one council model other than
    its writer reaches the reference. One model is enough on purpose: the stage tests
    whether the reference can be reached at all, not whether it is easy. The writer is
    still asked and its attempt recorded, but it does not count while another council
    member takes part, because with the
    information it sees its own Phase 2 prompt again and would mostly repeat its own
    query, a mistake included. When the question's writer is not on the council, every
    model counts and every vote records False. In a council of one model the writer is
    the only voter, so its own attempt counts (counted_votes): Stage 6 then asks whether
    that model reaches its own reference. Every model
    samples with the base seed plus SUFFICIENCY_SEED_OFFSET, so that the writer's attempt is
    a new sample and not a repeat of its Phase 2 query. A model without a seed, such as one
    behind a provider's API, samples without the offset.

    The stage removes every question that no counted model reaches, and the generator then
    removes the partner of a removed meaning. Every model's attempt and outcome are
    recorded, for a kept and for a removed question, because later checks, such as a human check of
    reached against unreached references need them: the SQL, its problem and its row count in
    challenger_attempts, the comparison as the vote and the writer as wrote_question in
    question_votes, and one event of kind "reference_not_reached" per removed question.
    At the end the stage logs, for each category, how many questions it checked, reached
    and removed, so that a run can report the removed share per type.

    Cost: each council model writes one SQL per checked question, in one batch per model (generate_challenger_sqls), so the stage loads each
    model once. The two meanings of a pair get separate prompts, because their hidden
    knowledge differs.
    """

    stage_name = "information_sufficiency"
    # Each question is judged on its own prompt(s) (see Validator.independent_questions)
    independent_questions = True

    def __init__(self, db: DBDataset, models: list[Model], schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        attempts_per_model = map_models(
            lambda model: generate_challenger_sqls(self.db, model, questions, include_evidence=True,
                                                   stage=self.stage_name, include_hidden_knowledge=True,
                                                   seed_offset=SUFFICIENCY_SEED_OFFSET, schema_rows=self.schema_rows),
            self.models)
        per_question, challenger_attempts = challenger_votes(self.db, self.models, questions, attempts_per_model)
        validities: list[bool] = []
        question_votes: list[QuestionVotes] = []
        events: list[StageEvent] = []
        for i, (question, (votes, problems)) in enumerate(zip(questions, per_question)):
            # One model is enough. The writer's vote is recorded but not
            # counted, unless it is the only council model. With a writer outside
            # the council (False), every model counts.
            counted = counted_votes(votes)
            reached: bool = any(v.vote is True for v in counted)
            validities.append(reached)
            question_votes.append(QuestionVotes.for_question(i, question, votes, reached))
            if not reached:
                if not any(v.wrote_question for v in votes):
                    who = "no council model (the writer is not on the council, so every model counts)"
                elif any(v.wrote_question for v in counted):
                    who = "the only council model, the question's writer, has not"
                else:
                    who = "no council model other than the writer"
                detail = f"{who} reached the reference: " + "; ".join(
                    _outcome(vote, problem, any(vote is c for c in counted)) for vote, problem in zip(votes, problems))
                logger.info("[%s] Removing question %d: %s | %r", self.stage_name, i, detail, question.question)
                events.append(StageEvent.for_question(EVENT_REFERENCE_NOT_REACHED, question, detail=detail))

        logger.info("[%s] %d of %d questions kept: reached by a council model whose attempt counts",
                    self.stage_name, sum(validities), len(questions))
        # The removed share per type. The pair rule removes the partners afterwards, in the
        # generator, with its own log line.
        checked = Counter(question.category.get_label() for question in questions)
        reached_per_category = Counter(question.category.get_label()
                                       for question, valid in zip(questions, validities) if valid)
        for label in sorted(checked):
            logger.info("[%s] %s: %d checked, %d reached, %d removed", self.stage_name, label, checked[label],
                        reached_per_category[label], checked[label] - reached_per_category[label])
        return StageResult(
            stage_name=self.stage_name,
            validities=validities,
            question_votes=question_votes,
            events=events,
            challenger_attempts=challenger_attempts,
        )
