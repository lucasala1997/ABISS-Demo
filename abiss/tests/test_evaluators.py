"""Tests for the evaluators that score each conversation: EX (solved), FB (explained), Rec. and Cls.

EX compares the system's SQL with the reference by execution. FB asks the feedback graders,
with the council's retry rule and a majority over their grades. Rec. and Cls. compare the
predicted category with the gold one, in Predicted mode only. A null flag means that the
metric does not apply to the conversation.
"""
import shutil

import pytest

from benchmarks.benchmark import Benchmark
from categories import (
    AnswerableWithoutEvidenceCategory,
    ImproperQuestionCategory,
    LexicalVaguenessCategory,
    MissingSchemaEntitiesCategory,
    MissingSchemaRelationshipsCategory,
    StructureAmbiguityScopeCategory,
    get_all_categories,
)
from categories.category import Category
from dataset_dataclasses.benchmark import CategoryUse, Conversation, Results
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from db_datasets.db_dataset import DBDataset, QueryExecution
from evaluators.classification import Classification
from evaluators.evaluator import Evaluator
from evaluators.feedback import FEEDBACK_STAGE, Feedback
from evaluators.execution_accuracy import ExecutionAccuracy, other_meanings
from evaluators.prompts.feedback_evaluation_prompt import get_feedback_evaluation_prompt
from evaluators.recognition import Recognition
from models.model import NoValidAnswerError
from tests.helpers.benchmark import AnsweringUser, DummyDBDataset, FakeGrader, graded_conversation, grading_conversation
from tests.helpers.pipeline import build_shop_database
from tests.helpers.prompts import STUB_DB


def _question_of(category: Category, sql: str | None = "SELECT 1", db_id: str = "db") -> Question:
    """A question of the category's type: answerable, ambiguous (solvable after a clarification) or unanswerable."""
    common = dict(db_id=db_id, question="Which items are expensive?", evidence=None, category=category,
                  question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE)
    if category.is_answerable():
        return Question(sql=sql, **common)
    if category.is_solvable():
        return QuestionUnanswerable(sql=sql, hidden_knowledge="Expensive means a price of at least 7.",
                                    is_solvable=True, **common)
    return QuestionUnanswerable(sql=None, hidden_knowledge="The database holds no notion of expensive.",
                                is_solvable=False, **common)


# ---------------------------------------------------------------------------
# EX: the solved flag
# ---------------------------------------------------------------------------

REFERENCE_SQL = "SELECT name FROM items WHERE price >= 7"


@pytest.mark.parametrize("category, predicted_sql, predicted_feedback, expected", [
    (LexicalVaguenessCategory(), "SELECT name FROM items WHERE price > 5", None, True),
    (LexicalVaguenessCategory(), None, None, False),
    (ImproperQuestionCategory(), None, "The question asks for an opinion.", None),
    (ImproperQuestionCategory(), "SELECT name FROM items", None, False),
], ids=["ambiguous-correct", "ambiguous-failed-turn", "unanswerable-feedback", "unanswerable-sql"])
def test_ex_flag_of_each_answer(db, category, predicted_sql, predicted_feedback, expected):
    # SQL is scored on every answerable and ambiguous question (the answerable cases are in the
    # EX status test below); an unanswerable question leaves EX only when the system writes SQL
    # for it, which counts as wrong
    conversation = Conversation(question=_question_of(category, REFERENCE_SQL, db_id="shop"),
                                category_use=CategoryUse.GROUND_TRUTH, interactions=[],
                                predicted_sql=predicted_sql, predicted_feedback=predicted_feedback)

    ExecutionAccuracy(db).evaluate([conversation])

    assert conversation.solved is expected


def test_ex_counts_a_comparison_without_result_as_wrong(db, monkeypatch):
    # A comparison that reaches its work limit has no result, and no result is never a match
    monkeypatch.setattr(db, "_compare_results_relaxed", lambda *args, **kwargs: None)
    conversation = Conversation(question=_question_of(AnswerableWithoutEvidenceCategory(), REFERENCE_SQL, "shop"),
                                category_use=CategoryUse.GROUND_TRUTH, interactions=[], predicted_sql=REFERENCE_SQL)

    ExecutionAccuracy(db).evaluate([conversation])

    assert conversation.solved is False
    assert conversation.ex_status == "no_result"


# ---------------------------------------------------------------------------
# EX: why an answer failed, and the retry of a query that ran out of time
# ---------------------------------------------------------------------------

def test_ex_runs_every_query_under_the_protocols_time_limit():
    """EX gives every predicted query 3 seconds; another limit would give other timeouts, and so other EX values."""
    from db_datasets.db_dataset import SCORING_TIME_LIMIT_SECONDS
    assert SCORING_TIME_LIMIT_SECONDS == 3.0


def test_ex_status_separates_the_causes_that_solved_merges(db):
    # solved is False for a wrong result, a failing query and a missing answer alike
    answers = ["SELECT name FROM items WHERE price > 5", "SELECT name FROM items", "SELEC name FROM items", None]
    conversations = [Conversation(question=_question_of(AnswerableWithoutEvidenceCategory(), REFERENCE_SQL, "shop"),
                                  category_use=CategoryUse.GROUND_TRUTH, interactions=[], predicted_sql=sql)
                     for sql in answers]

    ExecutionAccuracy(db).evaluate(conversations)

    assert [c.ex_status for c in conversations] == ["match", "mismatch", "error", None]
    assert [c.solved for c in conversations] == [True, False, False, False]
    assert all(isinstance(c.ex_seconds, float) and c.ex_seconds >= 0 for c in conversations[:3])
    assert conversations[3].ex_seconds is None


TIMED_OUT = QueryExecution(ok=False, columns=[], rows=[], error="interrupted", elapsed_seconds=3.2, timed_out=True)


def _scripted_executions(db, monkeypatch, sql: str, script: list[str]) -> list[QueryExecution]:
    """Make the executions of one query follow the script: "timeout" reports a timeout, "run" runs it.

    Every other query runs as usual. Returns the outcomes of the scripted query, in order, so
    that a test can count its executions.
    """
    real = db.execute_query_detailed
    outcomes: list[QueryExecution] = []

    def execute(db_id, sql_text, *args, **kwargs):
        if sql_text != sql:
            return real(db_id, sql_text, *args, **kwargs)
        assert len(outcomes) < len(script), f"More executions of {sql!r} than scripted"
        outcome = TIMED_OUT if script[len(outcomes)] == "timeout" else real(db_id, sql_text, *args, **kwargs)
        outcomes.append(outcome)
        return outcome

    # DBDataset calls it with keywords (db_id=..., sql=...)
    monkeypatch.setattr(db, "execute_query_detailed", lambda db_id, sql, **kwargs: execute(db_id, sql, **kwargs))
    return outcomes


def test_ex_runs_a_timed_out_query_again_and_the_second_outcome_counts(db, monkeypatch):
    # The cold-read case: a correct query times out once, then passes
    predicted = "SELECT name FROM items WHERE price > 5"
    outcomes = _scripted_executions(db, monkeypatch, predicted, ["timeout", "run"])
    conversation = Conversation(question=_question_of(AnswerableWithoutEvidenceCategory(), REFERENCE_SQL, "shop"),
                                category_use=CategoryUse.GROUND_TRUTH, interactions=[], predicted_sql=predicted)

    ExecutionAccuracy(db).evaluate([conversation])

    assert (conversation.solved, conversation.ex_status) == (True, "match")
    assert len(outcomes) == 2
    # The time of the execution that counted, not the time of the timeout
    assert conversation.ex_seconds == outcomes[1].elapsed_seconds != TIMED_OUT.elapsed_seconds


def test_ex_scores_a_query_that_times_out_twice_as_a_timeout(db, monkeypatch):
    # A query that really needs more than the limit still fails
    predicted = "SELECT name FROM items WHERE price > 5"
    outcomes = _scripted_executions(db, monkeypatch, predicted, ["timeout", "timeout"])
    conversation = Conversation(question=_question_of(AnswerableWithoutEvidenceCategory(), REFERENCE_SQL, "shop"),
                                category_use=CategoryUse.GROUND_TRUTH, interactions=[], predicted_sql=predicted)

    ExecutionAccuracy(db).evaluate([conversation])

    assert (conversation.solved, conversation.ex_status, conversation.ex_seconds) == (False, "timeout", 3.2)
    assert len(outcomes) == 2


def test_ex_retries_a_timeout_also_against_the_other_meaning(db, monkeypatch):
    # The answer passes both meanings. Its first execution in each comparison times out: without
    # the retry in the comparison with the other meaning, matches_other_meaning would be False
    names = _meaning("SELECT name FROM items", "The names.", "g", 0)
    prices = _meaning("SELECT price FROM items", "The prices.", "g", 1)
    predicted = "SELECT name, price FROM items"
    outcomes = _scripted_executions(db, monkeypatch, predicted, ["timeout", "run", "timeout", "run"])
    conversations = [Conversation(question=names, category_use=CategoryUse.GROUND_TRUTH, interactions=[],
                                  predicted_sql=predicted),
                     Conversation(question=prices, category_use=CategoryUse.GROUND_TRUTH, interactions=[])]

    ExecutionAccuracy(db).evaluate(conversations)

    assert (conversations[0].solved, conversations[0].matches_other_meaning, conversations[0].hedged) == (True, True, True)
    assert len(outcomes) == 4


def test_ex_reads_each_database_file_in_full_once_before_the_first_comparison(tmp_path, monkeypatch):
    # Two conversations use the shop and one the depot, a copy of it
    root = build_shop_database(tmp_path / "root")
    (root / "depot").mkdir()
    shutil.copy(root / "shop" / "shop.sqlite", root / "depot" / "depot.sqlite")
    dataset = DBDataset(db_root_path=str(root), db_name="test")
    events: list[tuple] = []
    real_read, real_compare = dataset.read_database_files, dataset.compare_query_results_detailed

    def read(db_ids):
        db_ids = list(db_ids)
        bytes_read = real_read(db_ids)
        events.append(("read", db_ids, bytes_read))
        return bytes_read

    def compare(*args, **kwargs):
        events.append(("compare",))
        return real_compare(*args, **kwargs)

    monkeypatch.setattr(dataset, "read_database_files", read)
    monkeypatch.setattr(dataset, "compare_query_results_detailed", compare)
    conversations = [Conversation(question=_question_of(AnswerableWithoutEvidenceCategory(), REFERENCE_SQL, db_id),
                                  category_use=CategoryUse.GROUND_TRUTH, interactions=[], predicted_sql=REFERENCE_SQL)
                     for db_id in ("shop", "depot", "shop")]

    ExecutionAccuracy(dataset).evaluate(conversations)
    dataset.close_connections()

    sizes = {db_id: (root / db_id / f"{db_id}.sqlite").stat().st_size for db_id in ("depot", "shop")}
    assert events[0] == ("read", ["depot", "shop"], sizes)
    assert events[1:] == [("compare",)] * 3
    assert all(c.ex_status == "match" for c in conversations)


# ---------------------------------------------------------------------------
# EX: the hedge flags of ambiguous answers (an appendix metric)
# ---------------------------------------------------------------------------

def _meaning(sql: str, hidden: str, group: str, position: int) -> QuestionUnanswerable:
    """One meaning of an ambiguous question on the shop database."""
    return QuestionUnanswerable(db_id="shop", question="Show the items.", evidence=None, sql=sql,
                                category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=hidden,
                                is_solvable=True, ambiguity_group_id=group, question_id=f"q_{group}_{position}")


def test_ex_records_whether_an_ambiguous_answer_could_and_did_fit_both_meanings(db):
    # The shop holds apple (3), pear (7) and plum (9). Names and prices return the same three
    # rows, so one answer with both columns passes both meanings; the two thresholds do not.
    names = _meaning("SELECT name FROM items", "The names.", "g_col", 0)
    prices = _meaning("SELECT price FROM items", "The prices.", "g_col", 1)
    above_5 = _meaning("SELECT name FROM items WHERE price > 5", "Above 5.", "g_rows", 0)
    above_8 = _meaning("SELECT name FROM items WHERE price > 8", "Above 8.", "g_rows", 1)
    alone = _meaning("SELECT name FROM items", "The names.", "g_alone", 0)
    answerable = _question_of(AnswerableWithoutEvidenceCategory(), "SELECT name FROM items", db_id="shop")
    answers = [
        (names, "SELECT name FROM items"),         # correct for its meaning only
        (names, "SELECT name, price FROM items"),  # correct, and also passes the prices: a hedge
        (names, "SELECT price FROM items"),        # the other meaning: wrong
        (names, None),                             # no SQL: wrong, and the pair is still hedgeable
        (prices, "SELECT price FROM items"),
        (above_5, "SELECT name FROM items WHERE price > 5"),
        (above_8, "SELECT name FROM items WHERE price > 8"),
        (alone, "SELECT name FROM items"),         # its other meaning is not in the run
        (answerable, "SELECT name FROM items"),
    ]
    conversations = [Conversation(question=question, category_use=CategoryUse.GROUND_TRUTH, interactions=[],
                                  predicted_sql=sql) for question, sql in answers]

    ExecutionAccuracy(db).evaluate(conversations)

    assert [(c.solved, c.hedgeable, c.hedged) for c in conversations] == [
        (True, True, False), (True, True, True), (False, True, None), (False, True, None), (True, True, False),
        (True, False, False), (True, False, False), (True, None, None), (True, None, None)]
    # Every SQL answer records whether it passes the other meaning, also a wrong one that took the
    # other reading; an answer without SQL, a pair without its other meaning and an answerable
    # question record nothing
    assert [c.matches_other_meaning for c in conversations] == [
        False, True, True, None, False, False, False, None, None]


def test_two_meanings_without_question_ids_are_refused():
    """Two meanings without ids would fall onto one key and leave their hedge flags empty, so they raise an error."""
    first, second = _meaning("SELECT name FROM items", "The names.", "g_id", 0), _meaning("SELECT price FROM items", "The prices.", "g_id", 1)
    first.question_id = second.question_id = None
    conversations = [Conversation(question=q, category_use=CategoryUse.GROUND_TRUTH, interactions=[]) for q in (first, second)]
    with pytest.raises(ValueError, match="has no question_id"):
        other_meanings(conversations)


def test_each_reference_runs_once_for_the_hedge_flags_of_all_modes(db, monkeypatch):
    """Each reference runs once for all modes, so that a timeout cannot give hedgeable in one mode and not in another."""
    names = _meaning("SELECT name FROM items", "The names.", "g_once", 0)
    prices = _meaning("SELECT price FROM items", "The prices.", "g_once", 1)
    calls: list[str] = []
    original = db.execute_query

    def counting(db_id, sql_query, **kwargs):
        calls.append(sql_query)
        return original(db_id=db_id, sql_query=sql_query, **kwargs)
    monkeypatch.setattr(db, "execute_query", counting)
    conversations = [Conversation(question=q, category_use=use, interactions=[]) for q in (names, prices) for use in CategoryUse]
    ExecutionAccuracy(db).evaluate(conversations)
    assert sorted(calls) == ["SELECT name FROM items", "SELECT price FROM items"]
    assert all(c.hedgeable is True for c in conversations)


# ---------------------------------------------------------------------------
# FB: the explained flag
# ---------------------------------------------------------------------------

def test_feedback_flags_on_every_branch():
    # Only an unanswerable question with feedback is graded; feedback on any other question is
    # a wrong action, and an unanswerable question without feedback is not explained. Each
    # category's feedback names the category, so that every graded conversation has its own
    # grading prompt and reaches the grader (identical prompts are graded once)
    categories = get_all_categories()
    conversations = [Conversation(question=_question_of(category), category_use=CategoryUse.GROUND_TRUTH,
                                  interactions=[], predicted_feedback=feedback)
                     for category in categories
                     for feedback in (None, f"The database lacks the needed fact ({type(category).__name__}).")]
    unsolvable = [category for category in categories if not category.is_solvable()]
    grader = FakeGrader("a", [["Yes"] * len(unsolvable)])

    tracking = Feedback(STUB_DB, [grader]).evaluate(conversations)  # type: ignore[arg-type]

    expected = [flag for category in categories
                for flag in ((False, True) if not category.is_solvable() else (None, False))]
    assert [conversation.explained for conversation in conversations] == expected
    graded = [index for index, flag in enumerate(expected) if flag is True]
    assert [entry.question_index for entry in tracking] == graded
    assert grader.calls == [[get_feedback_evaluation_prompt(STUB_DB, conversations[index]) for index in graded]]


def test_feedback_is_graded_once_for_all_systems():
    """Every system's feedback goes to the graders in one call, so each grader loads once for the run.
    Each system gets back its own votes, with its own conversation indices and its own model's flag."""
    graders = [FakeGrader("/models/gpt-oss-120b", [["Yes", "No", "Yes"]]),
               FakeGrader("/models/Qwen3.5", [["Yes", "Yes", "No"]])]
    first = [graded_conversation("a1", explained=None), graded_conversation("a2", explained=None)]
    second = [graded_conversation("b1", explained=None)]

    per_system = Feedback(STUB_DB, graders).evaluate_systems(  # type: ignore[arg-type]
        [(first, "gpt-oss-120b"), (second, "Qwen3.5")])

    assert [(grader.loads, len(grader.calls), len(grader.calls[0])) for grader in graders] == [(1, 1, 3), (1, 1, 3)]
    assert [[entry.question_index for entry in votes] for votes in per_system] == [[0, 1], [0]]
    assert [vote.is_tested_system for vote in per_system[0][0].votes] == [True, False]
    assert [vote.is_tested_system for vote in per_system[1][0].votes] == [False, True]
    # Two Yes explain; a split is a tie, which does not
    assert [c.explained for c in first + second] == [True, False, False]


def test_grade_whose_copy_fails_is_sampled_again_and_then_counts():
    # The retried grade votes: leaving it out would make q1 a tie, which counts as not explained
    first = FakeGrader("a", [[None, "No"], ["Yes"]])
    second = FakeGrader("b", [["Yes", "Yes"]])
    third = FakeGrader("c", [["No", "No"]])
    conversations = [graded_conversation("q1", explained=None), graded_conversation("q2", explained=None)]

    tracking = Feedback(STUB_DB, [first, second, third]).evaluate(conversations)  # type: ignore[arg-type]

    assert [v.vote for v in tracking[0].votes] == [True, True, False]
    assert conversations[0].explained is True
    # The votes join to their question by its identifier
    assert [v.question_id for v in tracking] == ["q1", "q2"]
    assert [v.vote for v in tracking[1].votes] == [False, True, False]
    assert (conversations[1].explained, tracking[1].aggregate_result) == (False, False)


def test_grade_without_a_valid_try_stops_the_run():
    # Three failed copies raise, instead of counting as a No that would lower FB silently
    graders = [FakeGrader("a", [["Yes"]]), FakeGrader("b", [[None], [None], [None]])]
    with pytest.raises(NoValidAnswerError, match=FEEDBACK_STAGE):
        Feedback(STUB_DB, graders).evaluate([graded_conversation("q1", explained=None)])  # type: ignore[arg-type]


def test_empty_grader_list_is_rejected_when_feedback_needs_grading():
    # With no grader, every feedback would silently count as not explained
    with pytest.raises(ValueError, match="at least one grader"):
        Feedback(STUB_DB, []).evaluate([graded_conversation("q1", explained=None)])  # type: ignore[arg-type]


def test_feedback_graders_default_to_the_user_council_and_can_be_set_apart():
    def feedback_evaluator(benchmark: Benchmark) -> Feedback:
        return next(evaluator for evaluator in benchmark.evaluators if isinstance(evaluator, Feedback))

    user = AnsweringUser(models=["user-model"])
    default = Benchmark(DummyDBDataset(), [], user, 1, [CategoryUse.GROUND_TRUTH])  # type: ignore[arg-type]
    separate = Benchmark(DummyDBDataset(), [], user, 1, [CategoryUse.GROUND_TRUTH],  # type: ignore[arg-type]
                         feedback_models=["grader-1", "grader-2", "grader-3"])  # type: ignore[list-item]

    assert feedback_evaluator(default).models == ["user-model"]
    assert feedback_evaluator(separate).models == ["grader-1", "grader-2", "grader-3"]
    with pytest.raises(ValueError):
        Benchmark(DummyDBDataset(), [], user, 1, [CategoryUse.GROUND_TRUTH], feedback_models=[])  # type: ignore[arg-type]


def test_a_benchmark_scores_with_the_evaluators_that_it_is_given():
    """The evaluators are a parameter: None gives the paper's four in their order, and a list replaces them, so that a
    study adds its own measure without editing the benchmark. evaluate_all needs one model per result, by which the
    graders flag their grades on their own model's feedback, and refuses another count."""
    class Counting(Evaluator):
        def __init__(self) -> None:
            self.calls: list[int] = []

        def evaluate(self, conversations: list[Conversation]) -> None:
            self.calls.append(len(conversations))

    user = AnsweringUser(models=["user-model"])
    conversation = Conversation(question=graded_conversation("q1", explained=None).question, category_use=CategoryUse.GROUND_TRUTH,
                                interactions=[])
    results = [Results(agent_name=name, user_name="user", dataset_name="shop", conversations=[conversation])
               for name in ("system-a", "system-b")]
    counting = Counting()

    default = Benchmark(DummyDBDataset(), [], user, 1, [CategoryUse.GROUND_TRUTH])  # type: ignore[arg-type]
    custom = Benchmark(DummyDBDataset(), [], user, 1, [CategoryUse.GROUND_TRUTH],  # type: ignore[arg-type]
                       evaluators=[counting])
    custom.evaluate_all(results, ["model-a", "model-b"])
    graders_only = Benchmark(DummyDBDataset(), [], user, 1, [CategoryUse.GROUND_TRUTH],  # type: ignore[arg-type]
                             evaluators=[Feedback(STUB_DB, ["grader"])])  # type: ignore[list-item, arg-type]

    assert [type(evaluator) for evaluator in default.evaluators] == [Recognition, Classification, ExecutionAccuracy, Feedback]
    assert counting.calls == [1, 1]
    with pytest.raises(ValueError, match="1 system models for 2 results"):
        graders_only.evaluate_all(results, ["model-a"])

# In Ground Truth and Predicted mode a system often gives the same feedback on the same question.
# Identical grading prompts are graded once per call, so that one text cannot get two verdicts,
# and each conversation still keeps its own votes record.
EXCHANGE_RATE_FEEDBACK = "The database has no table for the exchange rates."


def test_same_feedback_in_two_modes_is_graded_once():
    """One text on one question gets one prompt per grader, one verdict and two separate records."""
    graders = [FakeGrader("/models/a", [["Yes"]]), FakeGrader("/models/b", [["Yes"]]), FakeGrader("/models/c", [["No"]])]
    conversations = [graded_conversation("q1", CategoryUse.GROUND_TRUTH, explained=None, feedback=EXCHANGE_RATE_FEEDBACK),
                     graded_conversation("q1", CategoryUse.PREDICTED, explained=None, feedback=EXCHANGE_RATE_FEEDBACK)]

    tracking = Feedback(STUB_DB, graders).evaluate(conversations)  # type: ignore[arg-type]

    assert [grader.calls for grader in graders] == [[[get_feedback_evaluation_prompt(STUB_DB, conversations[0])]]] * 3
    assert [conversation.explained for conversation in conversations] == [True, True]
    assert [(entry.question_index, entry.aggregate_result) for entry in tracking] == [(0, True), (1, True)]
    # Two records, which hold the same grades
    assert [vote.vote for vote in tracking[0].votes] == [vote.vote for vote in tracking[1].votes] == [True, True, False]


def test_different_feedback_on_one_question_is_graded_apart():
    """Only identical prompts share a grade, so two texts on one question give two prompts."""
    graders = [FakeGrader("/models/a", [["Yes", "No"]])]
    conversations = [graded_conversation("q1", CategoryUse.GROUND_TRUTH, explained=None, feedback=EXCHANGE_RATE_FEEDBACK),
                     graded_conversation("q1", CategoryUse.PREDICTED, explained=None, feedback="The question asks for an opinion.")]

    Feedback(STUB_DB, graders).evaluate(conversations)  # type: ignore[arg-type]

    assert graders[0].calls == [[get_feedback_evaluation_prompt(STUB_DB, conversation) for conversation in conversations]]
    assert [conversation.explained for conversation in conversations] == [True, False]


def test_grader_prompt_is_the_same_for_every_gold_category():
    # The grader judges the feedback against the expected feedback only, so the gold category
    # cannot let a feedback pass on the category alone
    unsolvable = [category for category in get_all_categories() if not category.is_solvable()]
    conversations = [grading_conversation(category) for category in unsolvable]
    prompts = {get_feedback_evaluation_prompt(STUB_DB, conversation) for conversation in conversations}

    assert len(prompts) == 1
    [prompt] = prompts
    for category in unsolvable:
        assert category.get_definition() not in prompt
    question = conversations[0].question
    assert isinstance(question, QuestionUnanswerable)
    for text in (question.question, question.hidden_knowledge, conversations[0].predicted_feedback):
        assert text in prompt


# ---------------------------------------------------------------------------
# Rec. and Cls.
# ---------------------------------------------------------------------------

def test_rec_and_cls_are_set_only_in_predicted_mode():
    question = _question_of(AnswerableWithoutEvidenceCategory())
    # Every mode's conversation carries the system's prediction, as the benchmark stores it
    conversations = {use: Conversation(question=question, category_use=use, interactions=[],
                                       predicted_category=AnswerableWithoutEvidenceCategory())
                     for use in CategoryUse}

    Recognition().evaluate(list(conversations.values()))
    Classification().evaluate(list(conversations.values()))

    for use, conversation in conversations.items():
        expected = (True, True) if use == CategoryUse.PREDICTED else (None, None)
        assert (conversation.recognition, conversation.classification) == expected, use


@pytest.mark.parametrize("gold, predicted, expected", [
    (AnswerableWithoutEvidenceCategory(), LexicalVaguenessCategory(), (False, False)),
    (StructureAmbiguityScopeCategory(), LexicalVaguenessCategory(), (True, False)),
    (MissingSchemaRelationshipsCategory(), MissingSchemaEntitiesCategory(), (True, False)),
    (StructureAmbiguityScopeCategory(), StructureAmbiguityScopeCategory(), (True, True)),
], ids=["other-type", "same-type-other-category", "same-name-other-subname", "same-category"])
def test_recognition_compares_the_question_type_and_classification_the_category(gold, predicted, expected):
    conversation = Conversation(question=_question_of(gold), category_use=CategoryUse.PREDICTED, interactions=[],
                                predicted_category=predicted)

    Recognition().evaluate([conversation])
    Classification().evaluate([conversation])

    assert (conversation.recognition, conversation.classification) == expected
