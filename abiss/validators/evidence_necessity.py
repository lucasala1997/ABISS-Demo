"""Stage 5: the evidence of an answerable-with-evidence question must be needed."""
import logging
from dataset_dataclasses.council_tracking import QuestionVotes, EVENT_REACHED_WITHOUT_EVIDENCE, StageEvent, StageResult
from dataset_dataclasses.question import Question
from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from models.model import Model
from validators.challenger_sql import challenger_votes, generate_challenger_sqls
from validators.validator import Validator, counted_votes
from models.parallel import map_models

logger = logging.getLogger(__name__)


class EvidenceNecessity(Validator):
    """
    Stage 5: validates that evidence is truly necessary for answerable-with-evidence questions.

    The check asks every council model to write SQL for the question WITHOUT the evidence.
    A model's vote is True when its SQL gives results equivalent to the reference SQL under
    the EX comparator, and False when they differ. If one model other than the writer
    reaches the reference, the evidence is not needed, because a tested system could do the
    same, and the question is removed; its event names the challengers that did. One witness
    is enough, as in Stages 6 and 7. An empty or failing query is not retried and reaches
    nothing, and so does a query without result columns, such as a comment-only query, a
    query that reads no table of the database, such as a canned message, and a query whose
    comparison with the reference has no result. A question that no counted challenger
    reaches stays, also when no attempt was usable: Stage 6 then checks that a model reaches
    its reference with the evidence. A copy that fails is a model error, which is sampled
    again and stops the run after MAX_TRIES tries. Every attempt is recorded in
    challenger_attempts, with its reason when it gives no vote. The question's writer still
    writes SQL and its vote is recorded, but it does not count while another council member
    takes part (in a council of one it counts, see counted_votes).
    """

    stage_name = "evidence_necessity"
    # Each question is judged on its own prompt(s) (see Validator.independent_questions)
    independent_questions = True

    def __init__(self, db: DBDataset, models: list[Model], schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        attempts_per_model = map_models(
            lambda model: generate_challenger_sqls(self.db, model, questions, include_evidence=False,
                                                   stage=self.stage_name, schema_rows=self.schema_rows),
            self.models)
        per_question, challenger_attempts = challenger_votes(self.db, self.models, questions, attempts_per_model)
        validities: list[bool] = []
        question_votes: list[QuestionVotes] = []
        events: list[StageEvent] = []
        for i, (question, (votes, _)) in enumerate(zip(questions, per_question)):
            # The writer's vote is recorded; counted_votes leaves it out while another member votes.
            # A council decision passes the counted votes.
            counted = counted_votes(votes)
            valid: bool = not any(v.vote is True for v in counted)
            if not valid:
                detail = "reached the reference without the evidence: " + ", ".join(
                    v.model_name for v in counted if v.vote is True)
                logger.info("[%s] Removing question %d: %s | %r", self.stage_name, i, detail, question.question)
                events.append(StageEvent.for_question(EVENT_REACHED_WITHOUT_EVIDENCE, question, detail=detail))
            validities.append(valid)
            question_votes.append(QuestionVotes.for_question(i, question, votes, valid))
        return StageResult(
            stage_name=self.stage_name,
            validities=validities,
            question_votes=question_votes,
            events=events,
            challenger_attempts=challenger_attempts,
        )
