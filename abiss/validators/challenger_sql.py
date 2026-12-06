"""Challenger SQL for validation Stages 5, 6 and 7.

In Stages 5 and 7 each council model writes SQL for a question with part of the
information withheld. Stage 6 gives the same challengers that information and asks
whether they reach the reference (see
validators/information_sufficiency.py). Every answer is the model adapter's copy of the
model's free answer. A copy that fails is a model error: it is sampled again, and after
MAX_TRIES tries without a valid copy the run stops. SQL that is empty or fails to run
is an outcome, never retried. SQL that runs but returns no result columns, such as
a query that holds only a comment, counts as no SQL, and so does SQL that reads no
table of the database, such as a canned message (SELECT 'This question cannot be answered'
AS response). In every stage such an
attempt reaches nothing: in Stages 5 and 6 it does not reach the reference, and in Stage 7
it counts as not solved. Challenger SQL runs with the scoring limit, not with the
shorter limit of reference SQL. Each stage keeps
every attempt with its SQL, its problem and its tries in ChallengerAttemptRecord.
"""
from contextlib import nullcontext
from dataclasses import dataclass
import logging
from db_datasets.db_dataset import CHALLENGER_TIME_LIMIT_SECONDS, DBDataset, QueryExecution, tables_read
from utils.prompt_utils import SCHEMA_ROWS
from generators.prompts.sql_prompt import SQLGenerationResponse, get_sql_generation_prompt, get_sql_result
from dataset_dataclasses.council_tracking import AnswerTryRecord, ModelVote, answer_try_records, ChallengerAttemptRecord
from dataset_dataclasses.question import Question, QuestionUnanswerable
from models.model import AnswerTries, Model
from validators.validator import mark_writer

logger = logging.getLogger(__name__)

# The problem of a usable attempt whose comparison with the reference has no result
NO_COMPARISON_RESULT: str = ("the comparison with the reference result has no result: the reference SQL "
                             "failed, or the comparison reached its work limit")


@dataclass
class ChallengerAttempt:
    """One model's SQL for one question.

    Attributes:
        sql: The SQL of the model's answer, or None when the answer holds an empty query.
        execution: The outcome of running sql, or None when the answer holds an empty query.
        problem: Why the attempt is unusable, or None when its SQL ran and returns result
            columns.
        tries: The tries of the model's answer.
    """
    sql: str | None
    execution: QueryExecution | None
    problem: str | None
    tries: list[AnswerTryRecord]

    @property
    def usable(self) -> bool:
        """True when the attempt has no problem: its SQL ran, returns result columns and reads a table.

        An empty result still counts as an attempt.
        """
        return self.problem is None

    def record(self, question_index: int, question: Question, model_name: str,
               problem: str | None) -> ChallengerAttemptRecord:
        """Return the tracking record of this attempt for one question.

        Args:
            problem: The attempt's problem as the stage sees it, which in Stages 5 and 6
                can also be a comparison without a result.
        """
        return ChallengerAttemptRecord(
            question_index=question_index,
            question_id=question.question_id,
            model_name=model_name,
            sql=self.sql,
            problem=problem,
            row_count=len(self.execution.rows) if self.execution is not None and self.execution.ok else None,
            tries=self.tries,
        )


def _run_sql(db: DBDataset, db_id: str, answer: AnswerTries) -> ChallengerAttempt:
    """Run the SQL of one answer with the challengers' time limit and describe the problem, if any."""
    sql = get_sql_result(answer.response)
    tries = answer_try_records(answer)
    # An empty SQL is an outcome ("no SQL"), not a model error that is retried: a
    # challenger may decline on purpose, which is what Stage 7 tests. It reaches nothing in
    # Stages 5 and 6 and counts as not solved in Stage 7.
    if not sql.strip():
        return ChallengerAttempt(sql=None, execution=None, problem="no SQL (the answer holds an empty query)",
                                 tries=tries)
    execution = db.execute_query_detailed(db_id=db_id, sql=sql, max_execution_time=CHALLENGER_TIME_LIMIT_SECONDS)
    # SQLite runs a query that holds only a comment as an empty statement, without result
    # columns. Such a query declines like an empty one, so it is no SQL too, with the same
    # effect in every stage. Its record keeps the SQL text.
    if execution.ok and not execution.columns:
        return ChallengerAttempt(sql=sql, execution=execution,
                                 problem="no SQL (the query returns no result columns, as a comment-only query does)",
                                 tries=tries)
    # A query that reads no table of the database, such as a canned message, does not query
    # the database either, so it is no SQL too. Otherwise a Stage 7 judge could accept the
    # message as an answer and so remove a sound question. A query that sqlglot cannot
    # parse (tables_read gives None) keeps its path.
    if execution.ok and tables_read(sql) == []:
        return ChallengerAttempt(sql=sql, execution=execution,
                                 problem="no SQL (the query reads no table of the database)", tries=tries)
    if execution.ok:
        return ChallengerAttempt(sql=sql, execution=execution, problem=None, tries=tries)
    if execution.timed_out:
        problem = f"time limit of {CHALLENGER_TIME_LIMIT_SECONDS:g} seconds exceeded"
    else:
        problem = f"error: {execution.error}"
    return ChallengerAttempt(sql=sql, execution=execution, problem=problem, tries=tries)


def generate_challenger_sqls(db: DBDataset,
                             model: Model,
                             questions: list[Question],
                             include_evidence: bool,
                             stage: str,
                             include_hidden_knowledge: bool = False,
                             seed_offset: int = 0,
                             schema_rows: int = SCHEMA_ROWS) -> list[ChallengerAttempt]:
    """Ask one model for SQL for each question and run the SQL.

    All questions go to the model in one batch, so a stage loads each model once.
    Questions that give the same prompt are asked once and share the attempt. Only Stage 6
    sees ambiguous pairs, and with the hidden knowledge the two meanings differ, so
    each gets its own prompt. An
    answer whose copy fails is sampled again, but SQL that fails to run is not.

    Args:
        include_evidence: False for Stage 5, which tests whether the evidence is needed.
        stage: The stage name for the usage log.
        include_hidden_knowledge: True only in Stage 6, which gives each
            meaning its hidden knowledge. The builder's own text for hidden
            knowledge then applies, as in Phase 2.
        seed_offset: Added to the model's base seed for this call only. Stage 6 passes its own
            offset (information_sufficiency.SUFFICIENCY_SEED_OFFSET), because its prompt equals
            the writer's Phase 2 prompt. A model without a seed, such as one behind a
            provider's API, samples without the offset.
        schema_rows: Sample rows per table in the schema (SCHEMA_ROWS, the paper's 5, unless the run sets another).

    Raises:
        NoValidAnswerError: If an answer has no valid copy after MAX_TRIES tries.
    """
    prompts = [get_sql_generation_prompt(
        db=db,
        db_id=q.db_id,
        question=q.question,
        evidence=q.evidence if include_evidence else None,
        hidden_knowledge=(q.hidden_knowledge if include_hidden_knowledge and isinstance(q, QuestionUnanswerable)
                          else None),
        schema_rows=schema_rows,
    ) for q in questions]
    # Ask each distinct (database, prompt) once
    keys = [(q.db_id, prompt) for q, prompt in zip(questions, prompts)]
    unique_keys = list(dict.fromkeys(keys))
    if not unique_keys:
        return []
    unique_prompts = [prompt for _, prompt in unique_keys]

    # No is_empty: an empty SQL is an outcome, not a model error (see _run_sql). A seed offset
    # holds for this call only.
    seed = (model.sampling_kwargs or {}).get("seed")
    offset = model.sampling_override(seed=seed + seed_offset) if seed_offset and seed is not None else nullcontext()
    with offset, model.log_tag(stage):
        model.init()
        results = model.generate_batch_with_retries(unique_prompts, [SQLGenerationResponse] * len(unique_prompts))
        model.close()
    attempts: list[ChallengerAttempt] = [_run_sql(db, db_id, result) for (db_id, _), result in zip(unique_keys, results)]

    # Failing SQL is an expected outcome, above all in Stage 7, so it is only counted. A query
    # without result columns or without a table ran, so it is not counted here.
    failing: int = sum(1 for attempt in attempts if attempt.execution is not None and not attempt.execution.ok)
    if failing:
        logger.info("[%s] %s: %d of %d challenger queries failed to run (not retried)",
                    stage, model.model_name, failing, len(unique_prompts))
    position = {key: k for k, key in enumerate(unique_keys)}
    return [attempts[position[key]] for key in keys]


def compare_with_reference(db: DBDataset, question: Question,
                           attempt: ChallengerAttempt) -> tuple[bool | None, str | None]:
    """Compare one challenger attempt with the question's reference under the EX comparator.

    The challenger's SQL runs with the challengers' time limit, and the
    reference with the dataset's limit, as in scoring.

    Returns:
        The vote and the attempt's problem as the stage records it. The vote is True when
        the results are equivalent and False when they differ. It is None for an unusable
        attempt, which keeps its own problem, and for a comparison without a
        result, whose problem says so.
    """
    if not attempt.usable:
        return None, attempt.problem
    assert attempt.sql is not None and question.sql is not None, "A usable attempt and a reference have SQL."
    vote: bool | None = db.compare_query_results(db_id=question.db_id, predicted_sql=attempt.sql,
                                                 ground_truth_sql=question.sql,
                                                 predicted_time_limit=CHALLENGER_TIME_LIMIT_SECONDS)
    if vote is None:
        return None, NO_COMPARISON_RESULT
    return vote, None


def challenger_votes(db: DBDataset, models: list[Model], questions: list[Question],
                     attempts_per_model: list[list[ChallengerAttempt]]
                     ) -> tuple[list[tuple[list[ModelVote], list[str | None]]], list[ChallengerAttemptRecord]]:
    """Compare every challenger attempt with its question's reference (Stages 5 and 6).

    Returns, for each question, the votes in the order of the models, with the writer marked
    (mark_writer), and the problem of each attempt; and the record of every attempt, question
    by question and model by model. A vote is a computed vote: the challenger's answer and its
    tries are in the attempt's record.
    """
    per_question: list[tuple[list[ModelVote], list[str | None]]] = []
    records: list[ChallengerAttemptRecord] = []
    for i, question in enumerate(questions):
        assert question.sql is not None, "A challenged question has a reference."
        votes: list[ModelVote] = []
        problems: list[str | None] = []
        for model, attempts in zip(models, attempts_per_model):
            vote, problem = compare_with_reference(db, question, attempts[i])
            records.append(attempts[i].record(i, question, model.model_name, problem))
            problems.append(problem)
            votes.append(ModelVote(model_name=model.model_name, vote=vote))
        mark_writer(question, votes)
        per_question.append((votes, problems))
    return per_question, records
