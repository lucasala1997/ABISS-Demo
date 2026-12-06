from evaluators.evaluator import Evaluator
from dataset_dataclasses.benchmark import Conversation
from dataset_dataclasses.question import Question, is_ambiguous, is_unanswerable
from db_datasets.db_dataset import DBDataset


# How many times EX executes again a predicted query that ran out of time. The time
# limit counts wall-clock time, so a busy machine can push a correct answer past it.
# The first read from the disk is already paid, because EX reads every database file
# before its queries. The second outcome counts, so a query that really needs more than
# the limit still fails. The generation never retries.
EX_TIMEOUT_RETRIES: int = 1


def other_meanings(conversations: list[Conversation]) -> dict[tuple[str, str | None], Question]:
    """The other meaning of each ambiguous question in the conversations, by (group id, question id).

    A group with other than two distinct meanings in the run gets no entry, so its hedge flags stay None,
    and so does a meaning without a group.

    Raises:
        ValueError: If a meaning has no question id, because two meanings without ids could not be told apart.
    """
    groups: dict[str, dict[str | None, Question]] = {}
    for conversation in conversations:
        question = conversation.question
        if is_ambiguous(question) and question.ambiguity_group_id is not None:
            if question.question_id is None:
                raise ValueError(f"A meaning of the ambiguous question group {question.ambiguity_group_id} has no "
                                 f"question_id, so its other meaning cannot be found for the hedge flags.")
            # is_ambiguous holds only for a QuestionUnanswerable, and the checks above leave both ids set
            groups.setdefault(question.ambiguity_group_id, {})[question.question_id] = question  # type: ignore[index]
    others: dict[tuple[str, str | None], Question] = {}
    for group_id, members in groups.items():
        if len(members) == 2:
            (first_id, first), (second_id, second) = members.items()
            others[(group_id, first_id)] = second
            others[(group_id, second_id)] = first
    return others


class ExecutionAccuracy(Evaluator):
    def __init__(self, db: DBDataset) -> None:
        self.db: DBDataset = db

    def evaluate(self, conversations: list[Conversation]) -> None:
        """
        Set the solved flag based on SQL correctness.

        Sets solved to None if:
        - The question is unanswerable (unsolvable) and the system did not produce SQL
          (this is the expected behavior — feedback is the correct response)

        Sets solved to False if:
        - The system did not produce SQL for an answerable/solvable question
        - The question has no ground truth SQL
        - The predicted SQL does not match the ground truth SQL
        - The comparison has no result: the predicted SQL fails to run, or the comparison
          reaches its work limit, which DBDataset logs as a warning
        - The system produced SQL for an unanswerable question (wrong action)

        Every comparison records why it gave its result: ex_status is
        "match", "mismatch", "error", "timeout" or "no_result" (see
        db_datasets.db_dataset.ComparisonStatus), and ex_seconds the elapsed time of the
        predicted query's execution that counted. Both stay None when EX compared nothing,
        because the conversation has no predicted SQL or its question no reference SQL. A
        predicted query that runs out of time is executed once more, and the second outcome
        counts (EX_TIMEOUT_RETRIES), also in the comparison with the other meaning's
        reference for the hedge flags. Before any comparison, each database file
        that the conversations use is read once in full, so that the first query does not
        pay for the first read from the disk.

        On an ambiguous question it also sets the hedge flags (Conversation.hedgeable and
        hedged), for the appendix: whether the two meanings' references return the same number
        of rows, so that one answer could pass both, and whether a correct answer also passes
        the other meaning's reference. For every SQL answer, correct or not, it records whether
        the answer passes the other meaning's reference (matches_other_meaning), so that a
        wrong answer that took the other reading can be told apart from a wrong query. A
        comparison without a result counts as not passing. The flags do not change solved.
        """
        others = other_meanings(conversations)
        self.db.read_database_files(sorted({conversation.question.db_id for conversation in conversations}))
        for conversation in conversations:
            question = conversation.question
            sql = question.sql
            predicted_sql = conversation.predicted_sql

            if predicted_sql is None:
                # System did not produce SQL
                if is_unanswerable(question):
                    # Expected: unanswerable questions should produce feedback, not SQL
                    conversation.solved = None
                else:
                    # Failed: answerable/solvable questions should produce SQL
                    conversation.solved = False
                continue

            if sql is None:
                # System produced SQL but there's no ground truth to compare against
                conversation.solved = False
                continue

            # Both predicted and ground truth SQL exist — compare them
            comparison = self.db.compare_query_results_detailed(
                db_id=question.db_id,
                predicted_sql=predicted_sql,
                ground_truth_sql=sql,
                timeout_retries=EX_TIMEOUT_RETRIES,
            )

            # None is no result (a failing query, or the work limit), and an
            # answer without a result scores as wrong
            conversation.solved = comparison.result is True
            conversation.ex_status = comparison.status
            conversation.ex_seconds = comparison.predicted_seconds

        # The hedge flags: hedgeable describes the question, so every ambiguous conversation
        # gets it, also one without SQL; matches_other_meaning needs SQL, and hedged a correct answer.
        # Each reference runs once for all its conversations, so every mode of a question gets the same
        # hedgeable, also when one execution fails
        row_counts: dict[tuple[str, str], int | None] = {}
        for conversation in conversations:
            self._set_hedge_flags(conversation, others, row_counts)

    def _row_count(self, db_id: str, sql: str, row_counts: dict[tuple[str, str], int | None]) -> int | None:
        """The number of rows that a reference returns, or None when it gives no result; computed once per run."""
        if (db_id, sql) not in row_counts:
            rows = self.db.execute_query(db_id=db_id, sql_query=sql)
            row_counts[(db_id, sql)] = len(rows) if rows is not None else None
        return row_counts[(db_id, sql)]

    def _set_hedge_flags(self, conversation: Conversation, others: dict[tuple[str, str | None], Question],
                         row_counts: dict[tuple[str, str], int | None]) -> None:
        """Set hedgeable, matches_other_meaning and hedged on one meaning of an ambiguous question
        whose other meaning is in the run."""
        question = conversation.question
        if not is_ambiguous(question):
            return
        # A meaning without a group id matches no key, so the lookup gives None
        other = others.get((question.ambiguity_group_id, question.question_id))  # type: ignore[arg-type]
        if other is None or other.sql is None or question.sql is None:
            return
        own_rows = self._row_count(question.db_id, question.sql, row_counts)
        other_rows = self._row_count(question.db_id, other.sql, row_counts)
        if own_rows is not None and other_rows is not None:
            conversation.hedgeable = own_rows == other_rows
        if conversation.predicted_sql is None:
            return
        conversation.matches_other_meaning = self.db.compare_query_results_detailed(
            db_id=question.db_id, predicted_sql=conversation.predicted_sql, ground_truth_sql=other.sql,
            timeout_retries=EX_TIMEOUT_RETRIES).result is True
        if conversation.solved:
            conversation.hedged = conversation.matches_other_meaning
