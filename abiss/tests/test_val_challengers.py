"""Tests for the council stages whose models write SQL, with fake challengers: Stage 5 (the evidence
is needed), Stage 6 (with the withheld information a model other than the writer reaches the
reference), and Stage 7 (an unanswerable question resists every attempt).

Challenger SQL that is empty, fails, returns no result columns or cannot be compared is an outcome,
never retried, and each stage counts it by its own rule. Every attempt is recorded with its SQL.
"""
import sqlite3

import pytest

from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.answerable_with_evidence import AnswerableWithEvidenceCategory
from categories.category import Category
from categories.conflicting_knowledge import ConflictingKnowledgeCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from categories.missing_user_knowledge import MissingUserKnowledgeCategory
from dataset_dataclasses.question import (
    Question, QuestionUnanswerable, QuestionStyle, QuestionDifficulty, is_ambiguous, is_answerable,
)
from db_datasets.db_dataset import DBDataset
from generators.prompts.sql_prompt import SQLGenerationResponse, get_sql_generation_prompt
from generators.generator import Generator
from tests.helpers.pipeline import build_shop_database
from tests.helpers.generation import (
    OUTSIDE_WRITER, Answer, ScriptedModel, comparison_without_result, question, sql_answer,
)
from validators import sql_executability
from validators.challenger_sql import NO_COMPARISON_RESULT
from validators.evidence_necessity import EvidenceNecessity
from validators.information_sufficiency import SUFFICIENCY_SEED_OFFSET, InformationSufficiency
from validators.prompts.sql_judge_prompt import GTSatisfactionResponse
from validators.sql_executability import SQLExecutability
from validators.unsolvability_verification import UnsolvabilityVerification
from dataset_dataclasses.council_tracking import (
    EVENT_GROUP_PARTNER_REMOVED,
    EVENT_REACHED_WITHOUT_EVIDENCE,
    EVENT_REFERENCE_NOT_REACHED,
)

# Slow, and it reads a table, so that a challenger that writes it has SQL
SLOW_SQL = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 2000000) "
            "SELECT COUNT(*) FROM c JOIN items ON items.id = 1")
NAMES_SQL: str = "SELECT name FROM items"
PRICES_SQL: str = "SELECT price FROM items"
ABOVE_5_SQL: str = "SELECT name FROM items WHERE price > 5"
ABOVE_8_SQL: str = "SELECT name FROM items WHERE price > 8"
FAILING_SQL: str = "SELECT nope FROM items"


@pytest.fixture
def customers_db(tmp_path) -> DBDataset:
    """The 'shop' database of the other tests, three items, with a table of three customers."""
    conn = sqlite3.connect(build_shop_database(tmp_path / "root") / "shop" / "shop.sqlite")
    conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT, city TEXT)")
    conn.executemany("INSERT INTO customers (first_name, last_name, city) VALUES (?, ?, ?)",
                     [("Ada", "Lovelace", "London"), ("Alan", "Turing", "Wilmslow"), ("Grace", "Hopper", "Arlington")])
    conn.commit()
    conn.close()
    dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
    yield dataset
    dataset.close_connections()


def votes_of(result, index: int = 0) -> list[bool | int | None]:
    return [v.vote for v in result.question_votes[index].votes]


class TestEvidenceNecessity:
    """Stage 5: a question goes when one counted challenger reproduces the reference without the
    evidence. SQL that fails, returns no result columns or cannot be compared reaches nothing."""

    def test_failing_sql_is_asked_once_and_reaches_nothing(self, customers_db):
        # A later call would give the matching query, but a failing query is an outcome
        model = ScriptedModel("m1", sql_answer("SELECT nme FROM items", "SELECT name FROM items"))
        result = EvidenceNecessity(customers_db, [model]).validate([question()])
        assert len(model.calls) == 1
        assert result.validities == [True]
        assert votes_of(result) == [None]
        assert result.events == []
        # The attempt's record keeps the SQL that failed and the reason
        [record] = result.challenger_attempts
        assert (record.model_name, record.sql, record.row_count) == ("m1", "SELECT nme FROM items", None)
        assert "no such column: nme" in record.problem

    def test_the_stage_2_time_limit_does_not_reach_later_stages(self, customers_db, monkeypatch):
        """Stage 2 runs a reference with a shorter time limit than the challenger stages. A
        reference that timed out there still runs in a later stage on the same dataset, with
        the challenger's query, so neither the limit nor the failed result carries over."""
        monkeypatch.setattr(sql_executability, "REFERENCE_SQL_TIME_LIMIT_SECONDS", 0.01)
        assert SQLExecutability(customers_db).validate([question(sql=SLOW_SQL)]).validities == [False]
        model = ScriptedModel("m1", sql_answer(SLOW_SQL))
        result = EvidenceNecessity(customers_db, [model]).validate([question(sql=SLOW_SQL)])
        assert votes_of(result) == [True]

    def test_unknown_comparison_does_not_reach(self, customers_db, monkeypatch):
        comparison_without_result(customers_db, monkeypatch)
        model = ScriptedModel("m1", sql_answer("SELECT name FROM items"))
        result = EvidenceNecessity(customers_db, [model]).validate([question()])
        assert votes_of(result) == [None]
        assert result.validities == [True]
        assert result.events == []
        # The SQL ran, so its record counts the rows, but its comparison has no result
        [record] = result.challenger_attempts
        assert record.row_count == 3 and record.problem == NO_COMPARISON_RESULT

    def test_comment_only_sql_is_no_sql(self, customers_db):
        # SQLite runs a query that holds only a comment as an empty statement. Such an answer is
        # no SQL and reaches nothing, not a vote that does not match, and here the one usable
        # attempt solves the question, which removes it.
        models = [ScriptedModel("m1", sql_answer("SELECT name FROM items")),
                  ScriptedModel("m2", sql_answer("-- The question cannot be answered")),
                  ScriptedModel("m3", sql_answer("/* No table holds this. */"))]
        result = EvidenceNecessity(customers_db, models).validate([question()])
        assert result.validities == [False]
        assert votes_of(result) == [True, None, None]
        # The records keep the comment and name the problem
        records = result.challenger_attempts
        assert [r.sql for r in records[1:]] == ["-- The question cannot be answered", "/* No table holds this. */"]
        assert all(r.problem.startswith("no SQL") for r in records[1:])
        # In Stage 7 the same answer counts as not solved, with the same record
        result = UnsolvabilityVerification(customers_db, models[1:2]).validate([unanswerable()])
        assert result.validities == [True]
        assert votes_of(result) == [False]
        [record] = result.challenger_attempts
        assert record.sql == "-- The question cannot be answered" and record.problem.startswith("no SQL")

    def test_a_query_that_reads_no_table_is_no_sql(self, customers_db):
        # A query that reads no table of the database does not query it, even
        # when its constant equals the reference result. Here SELECT 3 matches the reference's count,
        # which would otherwise remove the question as one that needs no evidence.
        models = [ScriptedModel("m1", sql_answer("SELECT 3")),
                  ScriptedModel("m2", sql_answer("SELECT 'This question cannot be answered' AS response"))]
        result = EvidenceNecessity(customers_db, models).validate([question(sql="SELECT COUNT(*) FROM items")])
        assert result.validities == [True]
        assert votes_of(result) == [None, None]
        assert all(r.problem == "no SQL (the query reads no table of the database)" for r in result.challenger_attempts)

    @pytest.mark.parametrize("sqls, kept, votes", [
        # One match is enough: the evidence is not needed
        (["SELECT name FROM items", "SELECT nope", "SELECT name FROM nowhere"], False, [True, None, None]),
        # One match and one miss still remove the question
        (["SELECT name FROM items", "SELECT price FROM items", "SELECT nope"], False, [True, False, None]),
        # No match keeps it
        (["SELECT price FROM items", "SELECT id FROM items", "SELECT nope"], True, [False, False, None]),
    ], ids=["one-match", "one-match-one-miss", "no-match"])
    def test_one_counted_attempt_that_reaches_the_reference_removes(self, customers_db, sqls, kept, votes):
        models = [ScriptedModel(f"m{k}", sql_answer(sql)) for k, sql in enumerate(sqls, start=1)]
        result = EvidenceNecessity(customers_db, models).validate([question()])
        assert result.validities == [kept]
        assert votes_of(result) == votes
        # A removal names the challenger that reached the reference
        assert [(e.event, e.detail) for e in result.events] == (
            [] if kept else [(EVENT_REACHED_WITHOUT_EVIDENCE, "reached the reference without the evidence: m1")])


def answerable(text: str = "List the item names.", sql: str = NAMES_SQL, writer: str | None = "m1",
               evidence: str | None = None, question_id: str | None = None) -> Question:
    """An answerable question written by writer, with evidence when evidence is given."""
    category: Category = AnswerableWithEvidenceCategory() if evidence else AnswerableWithoutEvidenceCategory()
    return Question(db_id="shop", question=text, evidence=evidence, sql=sql, category=category,
                    question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE,
                    generator_model=writer, question_id=question_id)


def pair(text: str, meanings: list[tuple[str, str]], category: Category | None = None, evidence: str | None = None,
         writer: str | None = "m1", group: str = "g1") -> list[QuestionUnanswerable]:
    """The two meanings of one ambiguous question, as (hidden knowledge, reference SQL)."""
    return [QuestionUnanswerable(db_id="shop", question=text, evidence=evidence, sql=sql,
                                 category=category or LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                 question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=hidden,
                                 is_solvable=True, ambiguity_group_id=group, generator_model=writer,
                                 question_id=f"q_{group}_{position}")
            for position, (hidden, sql) in enumerate(meanings)]


def by_prompt(table: dict[str, str], default: str = PRICES_SQL) -> Answer:
    """Challenger that writes the SQL of the first key of table that its prompt holds, else default."""
    def answer(call, text, constraint):
        for key, sql in table.items():
            if key in text:
                return SQLGenerationResponse(sql=sql)
        return SQLGenerationResponse(sql=default)
    return answer


def writers_of(result, index: int = 0) -> list[bool | None]:
    return [v.wrote_question for v in result.question_votes[index].votes]


class TestInformationSufficiency:
    """Stage 6. With the information that a system must obtain, a council model other than the
    question's writer must reach the reference under the EX comparator. The writer is asked and
    recorded, but never counts, and every model's attempt is recorded for kept and removed
    questions. Stage 2 has already removed the pairs whose references EX cannot tell apart."""

    def test_stage6_samples_with_its_own_seed_and_stage5_with_the_base_seed(self, customers_db):
        # Stage 6's prompt is the writer's Phase 2 prompt, so it samples with its own seed, and in a council
        # of one the writer's attempt is a new sample, not a repeat
        class SeedRecorder(ScriptedModel):
            def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
                self.seeds.append(self.sampling_kwargs["seed"])
                return super().answer_batch(prompts, constraints, retry_index, sample_index)
        model = SeedRecorder("m1", sql_answer(NAMES_SQL))
        model.seeds = []
        model.sampling_kwargs = {"seed": 42, "n": 1}
        InformationSufficiency(customers_db, [model]).validate([answerable()])
        EvidenceNecessity(customers_db, [model]).validate([answerable("Which items are expensive?", ABOVE_5_SQL,
                                                         evidence="Expensive means a price above 5.")])
        assert model.seeds == [42 + SUFFICIENCY_SEED_OFFSET, 42]
        assert model.sampling_kwargs == {"seed": 42, "n": 1}

    def test_each_type_gets_its_information(self, customers_db):
        evidence = "Expensive means a price above 5."
        conflicting = "Evidence 1: Premium means a price above 5.\nEvidence 2: Premium means a price above 8."
        questions: list[Question] = [
            answerable("List the item names."),
            answerable("Which items are expensive?", ABOVE_5_SQL, evidence=evidence),
            *pair("Which items are pricey?", [("Above 5.", ABOVE_5_SQL), ("Above 8.", ABOVE_8_SQL)], group="g_lv"),
            *pair("Which items are premium?", [("Use the first definition.", ABOVE_5_SQL),
                                               ("Use the second definition.", ABOVE_8_SQL)],
                  category=ConflictingKnowledgeCategory(), evidence=conflicting, group="g_ck"),
            *pair("Which items did I buy?", [("The user bought apples.", "SELECT name FROM items WHERE name = 'apple'"),
                                             ("The user bought pears.", "SELECT name FROM items WHERE name = 'pear'")],
                  category=MissingUserKnowledgeCategory(), group="g_muk"),
        ]
        models = [ScriptedModel("m2", sql_answer("SELECT 1")), ScriptedModel("m3", sql_answer("SELECT 1"))]
        InformationSufficiency(customers_db, models).validate(questions)
        prompts = [get_sql_generation_prompt(db=customers_db, db_id="shop", question=q.question, evidence=q.evidence,
                                             hidden_knowledge=q.hidden_knowledge if isinstance(q, QuestionUnanswerable)
                                             else None)
                   for q in questions]
        for model in models:
            # One batch per model, with one prompt per question: the meanings of a pair differ
            assert model.calls == [prompts]
        assert len(set(prompts)) == len(questions)
        assert "**Evidence:**" not in prompts[0] and "**Hidden Knowledge:**" not in prompts[0]
        assert f"**Evidence:** {evidence}" in prompts[1] and "**Hidden Knowledge:**" not in prompts[1]
        for prompt, q in zip(prompts[2:], questions[2:]):
            assert isinstance(q, QuestionUnanswerable)
            assert f"**Hidden Knowledge:** {q.hidden_knowledge}" in prompt
        assert all(f"**Evidence:** {conflicting}" in prompt for prompt in prompts[4:6])
        assert all("**Evidence:**" not in prompt for prompt in prompts[2:4] + prompts[6:8])

    def test_one_model_other_than_the_writer_is_enough(self, customers_db):
        models = [ScriptedModel("m1", sql_answer(NAMES_SQL)), ScriptedModel("m2", sql_answer(PRICES_SQL)),
                  ScriptedModel("m3", sql_answer(NAMES_SQL))]
        result = InformationSufficiency(customers_db, models).validate([answerable(writer="m1")])
        assert result.stage_name == InformationSufficiency.stage_name
        assert result.validities == [True] and result.events == []
        assert votes_of(result) == [True, False, True]
        assert writers_of(result) == [True, False, False]
        assert result.question_votes[0].aggregate_result is True

    def test_the_writer_alone_does_not_count(self, customers_db):
        models = [ScriptedModel("m1", sql_answer(NAMES_SQL)), ScriptedModel("m2", sql_answer(PRICES_SQL)),
                  ScriptedModel("m3", sql_answer(FAILING_SQL))]
        result = InformationSufficiency(customers_db, models).validate([answerable(writer="m1")])
        assert result.validities == [False]
        assert votes_of(result) == [True, False, None]
        assert writers_of(result) == [True, False, False]
        [event] = result.events
        assert event.event == EVENT_REFERENCE_NOT_REACHED
        # The removal record names every model's outcome, the writer's included
        assert all(name in event.detail for name in ("m1", "m2", "m3"))
        # The writer's attempt is recorded with its SQL
        assert [(a.model_name, a.sql) for a in result.challenger_attempts] == [
            ("m1", NAMES_SQL), ("m2", PRICES_SQL), ("m3", FAILING_SQL)]

    def test_in_a_council_of_one_the_writer_counts(self, customers_db):
        # In a council of one model the writer is the only council model, so its
        # own attempt counts, and reaching its reference keeps the question. In a larger council
        # the writer's attempt alone does not count (test_the_writer_alone_does_not_count).
        result = InformationSufficiency(customers_db, [ScriptedModel("m1", sql_answer(NAMES_SQL))]).validate([answerable(writer="m1")])
        assert result.validities == [True] and result.events == []
        assert votes_of(result) == [True] and writers_of(result) == [True]
        # Missing the reference removes it, and the record says the writer counted
        result = InformationSufficiency(customers_db, [ScriptedModel("m1", sql_answer(PRICES_SQL))]).validate([answerable(writer="m1")])
        assert result.validities == [False]
        [event] = result.events
        assert "the only council model" in event.detail and "counted as the only council model" in event.detail

    def test_unusable_attempts_and_comparisons_without_result_do_not_reach(self, customers_db, monkeypatch):
        models = [ScriptedModel("m1", sql_answer(NAMES_SQL)), ScriptedModel("m2", sql_answer(FAILING_SQL)),
                  ScriptedModel("m3", sql_answer("")), ScriptedModel("m4", sql_answer("-- No query."))]
        result = InformationSufficiency(customers_db, models).validate([answerable(writer="m1")])
        assert result.validities == [False]
        assert votes_of(result) == [True, None, None, None]
        records = result.challenger_attempts
        assert [r.row_count for r in records] == [3, None, None, 0]
        assert records[0].problem is None
        assert "no such column: nope" in records[1].problem
        assert records[2].problem.startswith("no SQL") and records[3].problem.startswith("no SQL")

        # A comparison without a result is never a match
        comparison_without_result(customers_db, monkeypatch)
        result = InformationSufficiency(customers_db, [ScriptedModel("m2", sql_answer(NAMES_SQL))]).validate(
            [answerable(writer="m1")])
        assert result.validities == [False]
        assert votes_of(result) == [None]
        assert result.challenger_attempts[0].problem == NO_COMPARISON_RESULT
        assert NO_COMPARISON_RESULT in result.events[0].detail

    def test_an_unreached_meaning_takes_its_partner(self, customers_db):
        writer = ScriptedModel("m1", by_prompt({"**Hidden Knowledge:** Above 5.\n": ABOVE_5_SQL,
                                                "**Hidden Knowledge:** Above 8.\n": ABOVE_8_SQL}))
        other = ScriptedModel("m2", by_prompt({"**Hidden Knowledge:** Above 5.\n": ABOVE_5_SQL}))
        generator = Generator(db=customers_db, writer_models=[], council_models=[writer, other], competitor_categories=[], n_samples=1,
                              seed=42, intermediate_results_folder=None)
        questions = pair("Which items are expensive?", [("Above 5.", ABOVE_5_SQL), ("Above 8.", ABOVE_8_SQL)])
        kept, result = generator.apply_validator(questions, InformationSufficiency(customers_db, [writer, other]),
                                                 (is_ambiguous, is_answerable))
        assert kept == []
        assert result.validities == [True, False]
        assert [(e.event, e.question_id) for e in result.events] == [
            (EVENT_REFERENCE_NOT_REACHED, "q_g1_1"), (EVENT_GROUP_PARTNER_REMOVED, "q_g1_0")]
        # The record still says which meaning was reached
        assert [qv.aggregate_result for qv in result.question_votes] == [True, False]
        assert [votes_of(result, i) for i in (0, 1)] == [[True, True], [True, False]]

    def test_records_keep_every_attempt_of_kept_and_removed_questions(self, customers_db):
        models = [ScriptedModel("m1", sql_answer(NAMES_SQL)),
                  ScriptedModel("m2", by_prompt({"List the item names.": NAMES_SQL})),
                  ScriptedModel("m3", sql_answer(FAILING_SQL))]
        questions = [answerable("List the item names.", question_id="q_a_0"),
                     answerable("Show the item names.", question_id="q_b_0")]
        result = InformationSufficiency(customers_db, models).validate(questions)
        assert result.validities == [True, False]
        records = result.challenger_attempts
        assert [(r.question_index, r.question_id, r.model_name, r.sql) for r in records] == [
            (0, "q_a_0", "m1", NAMES_SQL), (0, "q_a_0", "m2", NAMES_SQL), (0, "q_a_0", "m3", FAILING_SQL),
            (1, "q_b_0", "m1", NAMES_SQL), (1, "q_b_0", "m2", PRICES_SQL), (1, "q_b_0", "m3", FAILING_SQL)]
        assert all(r.tries and r.tries[-1].copy == {"sql": r.sql} for r in records)
        # The votes list the models in the order of the attempt records
        for qv in result.question_votes:
            assert [v.model_name for v in qv.votes] == ["m1", "m2", "m3"]
        assert [qv.question_id for qv in result.question_votes] == ["q_a_0", "q_b_0"]
        assert [votes_of(result, i) for i in (0, 1)] == [[True, True, None], [True, False, None]]


def unanswerable(feedback: str = "The table has no colour column.") -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question="What colour is each item?", evidence=None, sql=None,
                                category=MissingSchemaEntitiesCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=feedback,
                                is_solvable=False, generator_model=OUTSIDE_WRITER)


def judge(accept: bool) -> Answer:
    """A model that writes 'SELECT name FROM items' as a challenger and judges with a fixed verdict."""
    def answer(call, text, constraint):
        if constraint is SQLGenerationResponse:
            return SQLGenerationResponse(sql="SELECT name FROM items")
        return GTSatisfactionResponse(answer="Yes" if accept else "No")
    return answer


class TestUnsolvabilityVerification:
    """Stage 7: every council model tries to answer the question, the council judges each attempt
    that returns rows, and one accepted attempt removes the question."""

    def test_judges_do_not_see_the_unanswerability_explanation(self, customers_db):
        # A judge who sees the explanation of why the question cannot be answered can read it
        # as the user's intent
        model = ScriptedModel("m1", judge(accept=False))
        explanation = "The table has no colour column."
        result = UnsolvabilityVerification(customers_db, [model]).validate([unanswerable(explanation)])
        assert result.validities == [True]
        judge_prompts = model.calls[1]
        assert len(judge_prompts) == 1 and explanation not in judge_prompts[0]
        assert "SELECT name FROM items" in judge_prompts[0]

    def test_each_judge_vote_is_recorded_and_an_accepted_attempt_removes(self, customers_db):
        models = [ScriptedModel("m1", judge(accept=True)), ScriptedModel("m2", judge(accept=True)),
                  ScriptedModel("m3", judge(accept=False))]
        result = UnsolvabilityVerification(customers_db, models).validate([unanswerable()])
        assert result.validities == [False]
        # Three attempts, each judged by three models
        assert len(result.attempt_judgments) == 3
        assert [v.vote for v in result.attempt_judgments[0].judge_votes] == [True, True, False]
        assert all(j.accepted for j in result.attempt_judgments)

    def test_in_a_council_of_one_the_writers_accepted_attempt_removes(self, customers_db):
        # With one model, its own attempt and its own vote count, so an
        # accepted attempt removes the question, as a run with only questions and votes coming from
        # Qwen3.5 requires
        q = unanswerable()
        q.generator_model = "m1"
        result = UnsolvabilityVerification(customers_db, [ScriptedModel("m1", judge(accept=True))]).validate([q])
        assert result.validities == [False]
        [judgment] = result.attempt_judgments
        assert judgment.accepted and [v.wrote_question for v in judgment.judge_votes] == [True]

    def test_canned_messages_are_no_sql_and_never_reach_the_judges(self, customers_db):
        # A canned message such as SELECT 'This question cannot be answered' reads no table, so
        # it is no SQL: the question is kept even with judges that would accept anything.
        def canned(message: str) -> Answer:
            def answer(call, text, constraint):
                if constraint is SQLGenerationResponse:
                    return SQLGenerationResponse(sql=message)
                return GTSatisfactionResponse(answer="Yes")
            return answer
        models = [ScriptedModel("m1", canned("SELECT 'This question cannot be answered' AS response")),
                  ScriptedModel("m2", canned("-- Not about the database\nSELECT 'I am doing well, thank you!'")),
                  ScriptedModel("m3", canned("WITH t AS (SELECT 'no data' AS m) SELECT m FROM t"))]
        result = UnsolvabilityVerification(customers_db, models).validate([unanswerable()])
        assert result.validities == [True]
        assert result.attempt_judgments == []
        assert all(r.problem == "no SQL (the query reads no table of the database)" for r in result.challenger_attempts)
        # Each model was asked for SQL once and never as a judge
        assert all(len(model.calls) == 1 for model in models)

    def test_attempts_that_return_only_null_values_never_reach_the_judges(self, customers_db):
        # An all-NULL result counts as no rows, as in Stage 2, so the judges never see it
        def null_rows(call, text, constraint):
            if constraint is SQLGenerationResponse:
                return SQLGenerationResponse(sql="SELECT NULL AS colour FROM items")
            return GTSatisfactionResponse(answer="Yes")
        models = [ScriptedModel("m1", null_rows), ScriptedModel("m2", null_rows)]
        result = UnsolvabilityVerification(customers_db, models).validate([unanswerable()])
        assert result.validities == [True]
        assert result.attempt_judgments == []
        assert all(r.problem is None and r.row_count and r.row_count > 0 for r in result.challenger_attempts)
        # Each model was asked for SQL once and never as a judge
        assert all(len(model.calls) == 1 for model in models)

    def test_attempts_that_fail_or_return_no_rows_count_as_not_solved(self, customers_db):
        # Failing SQL, an empty result and an empty query do not solve the question, so a
        # question without any usable attempt is kept and nothing goes to the judges
        models = [ScriptedModel("m1", sql_answer("SELECT colour FROM items")),
                  ScriptedModel("m2", sql_answer("SELECT name FROM colours")),
                  ScriptedModel("m3", sql_answer("SELECT name FROM items WHERE price > 100")),
                  ScriptedModel("m4", sql_answer(""))]
        q = unanswerable()
        q.question_id = "q_0123456789abcdef_0"
        result = UnsolvabilityVerification(customers_db, models).validate([q])
        assert result.validities == [True]
        assert votes_of(result) == [False] * 4
        assert result.attempt_judgments == [] and result.events == []
        # Every attempt has a record, also the ones that the judges did not see. An empty query
        # has no SQL and names its problem, and a query that ran counts its rows.
        records = result.challenger_attempts
        assert [(r.model_name, r.sql, r.row_count) for r in records] == [
            ("m1", "SELECT colour FROM items", None), ("m2", "SELECT name FROM colours", None),
            ("m3", "SELECT name FROM items WHERE price > 100", 0), ("m4", None, None)]
        assert [r.problem is not None for r in records] == [True, True, False, True]
        assert records[3].problem.startswith("no SQL")
        assert records[0].tries[0].copy == {"sql": "SELECT colour FROM items"}
        # Every record of the question carries its id
        assert {r.question_id for r in records} == {result.question_votes[0].question_id} == {q.question_id}
