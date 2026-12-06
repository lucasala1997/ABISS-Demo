"""Tests for the validation steps that need no model: the placeholder check, duplicate removal,
the checks of Stage 2 (each reference does not read the clock, runs, returns values and fixes which rows it returns, and the
meanings of an ambiguous question have references that EX tells apart), the rule that keeps the two meanings of an ambiguous
question together, and the rules that measure a query's difficulty."""
import re
import sqlite3

import pytest

from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.improper_question import ImproperQuestionCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from dataset_dataclasses.question import Question, QuestionUnanswerable, QuestionStyle, QuestionDifficulty
from db_datasets.db_dataset import DBDataset
from utils.style_and_difficulty_utils import DIFFICULTY_CRITERIA
from validators.ambiguity_groups import drop_incomplete_groups
from generators.sql_difficulty import classify_sql_difficulty
from validators.duplicate_removal import DuplicateRemoval
from validators.placeholder_check import PlaceholderCheck, is_placeholder_text
from validators import sql_executability
from validators.sql_executability import SQLExecutability
from dataset_dataclasses.council_tracking import (
    EVENT_DUPLICATE,
    EVENT_GROUP_PARTNER_REMOVED,
    EVENT_REFERENCE_SQL_FAILED,
    EVENT_SAME_RESULTS,
)
from tests.helpers.generation import comparison_without_result

SLOW_SQL = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 2000000) "
            "SELECT COUNT(*) FROM c")


def answerable(text: str, sql: str | None = None, db_id: str = "shop") -> Question:
    return Question(db_id=db_id, question=text, evidence=None, sql=sql,
                    category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                    question_difficulty=QuestionDifficulty.SIMPLE)


def meaning(text: str, hidden: str, group: str, sql: str | None = None, db_id: str = "shop") -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id=db_id, question=text, evidence=None, sql=sql,
                                category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=hidden,
                                is_solvable=True, ambiguity_group_id=group)


def unsolvable(text: str, feedback: str) -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question=text, evidence=None, sql=None,
                                category=MissingSchemaEntitiesCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=feedback,
                                is_solvable=False)


class TestPlaceholderCheck:
    """Whole texts that copy the output template are rejected, fragments are not."""

    @pytest.mark.parametrize("text", ["<A natural language question...>", "<...>", "...", "  … ", ""])
    def test_template_placeholders_are_rejected(self, text):
        assert is_placeholder_text(text, []) is True

    @pytest.mark.parametrize("text", [
        "Which posts are tagged <bayesian>?",          # real BIRD questions contain tags
        "Show the top players...",                      # an ellipsis after a real question
        "List the names of all students older than 18.",
    ])
    def test_real_questions_are_kept(self, text):
        descriptions = [f.description for f in AnswerableWithoutEvidenceCategory.get_output().model_fields.values()]
        assert is_placeholder_text(text, descriptions) is False

    def test_copied_or_truncated_field_description_is_rejected(self):
        description = LexicalVaguenessCategory.get_output().model_fields["question"].description
        assert is_placeholder_text(description, [description]) is True
        assert is_placeholder_text(f'"{description[:40]}..."', [description]) is True

    def test_stage_checks_question_hidden_knowledge_and_feedback(self):
        questions = [
            answerable("How many items are there?"),
            answerable("<...>"),
            meaning("Which items are recent?", "...", group="g1"),
            unsolvable("What is the item colour?", "<Explanation of why this question is not solvable>"),
        ]
        result = PlaceholderCheck().validate(questions)
        assert result.validities == [True, False, False, False]
        assert [e.detail.split(":")[0] for e in result.events] == ["question", "hidden_knowledge", "feedback"]


class TestDuplicateRemoval:
    """Repeats are removed within one database, and the two meanings of a question stay together."""

    def test_two_interpretations_of_one_question_are_kept(self):
        questions = [meaning("Recent items?", "Last week.", "g1", "SELECT 1"),
                     meaning("Recent items?", "Last year.", "g1", "SELECT 2")]
        assert DuplicateRemoval().validate(questions).validities == [True, True]

    def test_later_group_with_repeated_text_is_removed_whole_and_names_the_match(self):
        questions = [meaning("Recent items?", "Last week.", "g1"),
                     meaning("Recent items?", "Last year.", "g1"),
                     meaning("Recent items?", "Last day.", "g2"),
                     meaning("Recent items?", "Last month.", "g2")]
        result = DuplicateRemoval().validate(questions)
        assert result.validities == [True, True, False, False]
        assert all(e.event == EVENT_DUPLICATE for e in result.events)
        assert "db_id=shop" in result.events[0].detail and "ambiguity_group_id=g1" in result.events[0].detail

    def test_exact_copy_inside_a_group_removes_the_group(self):
        questions = [meaning("Recent items?", "Last week.", "g1"),
                     meaning("Recent items?", "Last week.", "g1")]
        assert DuplicateRemoval().validate(questions).validities == [False, False]

    def test_same_text_or_template_on_another_database_is_kept(self):
        questions = [answerable("How many items?", "SELECT COUNT(*) FROM items WHERE id > 3", db_id="shop"),
                     answerable("How many items?", "SELECT COUNT(*) FROM items WHERE id > 4", db_id="store")]
        assert DuplicateRemoval().validate(questions).validities == [True, True]

    def test_an_improper_question_repeats_across_databases(self):
        # An improper question does not depend on its database, so the same text on another
        # database of the run is the same benchmark item, even with feedback that names the domain
        questions = [QuestionUnanswerable(db_id=db_id, question="What is the capital city of France?", evidence=None,
                                          sql=None, category=ImproperQuestionCategory(),
                                          question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE,
                                          hidden_knowledge=f"The {db_id} database has no geography.", is_solvable=False)
                     for db_id in ("shop", "store")]
        result = DuplicateRemoval().validate(questions)
        assert result.validities == [True, False]
        assert "same question text" in result.events[0].detail and "db_id=shop" in result.events[0].detail

    def test_same_template_on_the_same_database_is_removed(self):
        questions = [answerable("How many items have id above 3?", "SELECT COUNT(*) FROM items WHERE id > 3"),
                     answerable("Count items with id over 4.", "SELECT COUNT(*) FROM items WHERE id > 4")]
        assert DuplicateRemoval().validate(questions).validities == [True, False]

    def test_removed_candidate_does_not_block_a_later_one(self):
        # The text of a removed question must not block a later question with that text.
        # Only kept questions count as seen, so the third question is kept.
        questions = [answerable("Q one", "SELECT COUNT(*) FROM items WHERE id > 3"),
                     answerable("Q two", "SELECT COUNT(*) FROM items WHERE id > 9"),
                     answerable("Q two", "SELECT name FROM items")]
        assert DuplicateRemoval().validate(questions).validities == [True, False, True]


class TestGroupIntegrity:
    """A group that lost a member after a stage is removed whole, and the record names the stage."""

    def test_partner_of_a_removed_interpretation_is_removed(self):
        a, b = meaning("Q", "h1", "g1"), meaning("Q", "h2", "g1")
        c, d = meaning("R", "h1", "g2"), meaning("R", "h2", "g2")
        single = answerable("S")
        kept, events = drop_incomplete_groups([a, c, d, single], [a, b, c, d, single], "gt_satisfaction")
        assert kept == [c, d, single]
        assert [(e.event, e.ambiguity_group_id) for e in events] == [(EVENT_GROUP_PARTNER_REMOVED, "g1")]
        assert "gt_satisfaction" in events[0].detail


@pytest.fixture
def items_db(tmp_path) -> DBDataset:
    db_dir = tmp_path / "root" / "shop"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "shop.sqlite")
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany("INSERT INTO items (name) VALUES (?)", [("apple",), ("pear",)])
    conn.commit()
    conn.close()
    dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
    yield dataset
    dataset.close_connections()


class TestReferenceSQL:
    """Stage 2 drops a reference SQL that fails, exceeds the reference time limit or returns no value."""

    def test_failures_are_removed_with_their_reason(self, items_db, monkeypatch):
        # A tiny reference limit stands for the real one, which the slow query then exceeds
        monkeypatch.setattr(sql_executability, "REFERENCE_SQL_TIME_LIMIT_SECONDS", 0.01)
        questions = [answerable("ok", "SELECT name FROM items"),
                     answerable("slow", SLOW_SQL),
                     answerable("error", "SELECT nope FROM items"),
                     answerable("empty", "SELECT name FROM items WHERE id > 99")]
        result = SQLExecutability(items_db).validate(questions)
        assert result.validities == [True, False, False, False]
        assert all(e.event == EVENT_REFERENCE_SQL_FAILED for e in result.events)
        assert "time limit" in result.events[0].detail
        assert "no such column" in result.events[1].detail
        assert "no rows" in result.events[2].detail

    @pytest.mark.parametrize("sql", [
        "SELECT AVG(id) FROM items WHERE id > 99",  # an aggregate over no row gives one NULL row
        "SELECT NULL, NULL FROM items",              # several rows of NULLs
    ])
    def test_all_null_reference_is_removed(self, items_db, sql):
        # Every query whose filter matches nothing returns the same NULL row, so the challenger
        # stages and the benchmark would score such a query as correct
        result = SQLExecutability(items_db).validate([answerable("Which items exist?", sql)])
        assert result.validities == [False]
        [event] = result.events
        assert event.event == EVENT_REFERENCE_SQL_FAILED and "NULL" in event.detail

    @pytest.mark.parametrize("sql", [
        "SELECT NULL, name FROM items",                      # one NULL and one value per row
        "SELECT CASE WHEN id = 1 THEN name END FROM items",  # one row with a value, one all-NULL row
        "SELECT '' FROM items",                              # an empty text is a value
        "SELECT COUNT(*) FROM items WHERE id > 99",          # a zero is a value: it can be the true answer
    ])
    def test_reference_with_one_value_is_kept(self, items_db, sql):
        result = SQLExecutability(items_db).validate([answerable("Which items exist?", sql)])
        assert result.validities == [True]
        assert result.events == []


class TestClockReferences:
    """Stage 2 drops a reference that reads the current date or time: its rows can change from day to day."""

    @pytest.mark.parametrize("sql", [
        "SELECT name FROM items WHERE datetime('now') > '2000-01-01'",
        "SELECT strftime('%Y', 'now') AS year, name FROM items",
        "SELECT julianday('now') - id FROM items",
        "SELECT name FROM items WHERE date('now', '-5 years') > '2000'",
        "SELECT name, CURRENT_TIMESTAMP FROM items",
        "SELECT name FROM items WHERE current_date > '2000-01-01'",
        # Without a time value SQLite reads 'now'
        "SELECT date() AS today, name FROM items",
        "SELECT name FROM items WHERE julianday() - id > 0",
        "SELECT strftime('%Y') AS year, name FROM items",
        "SELECT name FROM items WHERE id < unixepoch(datetime())",
        # A double-quoted "now" names no column, so SQLite reads it as the string 'now'
        'SELECT name FROM items WHERE date("now") > \'2000-01-01\'',
        'SELECT name FROM items WHERE datetime("now", "-1 day") > \'2000-01-01\'',
        'SELECT strftime("%Y", "now") AS year, name FROM items',
    ])
    def test_clock_reference_is_removed_with_its_reason(self, items_db, sql):
        result = SQLExecutability(items_db).validate([answerable("Which items exist?", sql)])
        assert result.validities == [False]
        [event] = result.events
        assert event.event == EVENT_REFERENCE_SQL_FAILED and "reads the current date or time" in event.detail

    @pytest.mark.parametrize("sql", [
        "SELECT name FROM items WHERE name <> 'now'",           # a string 'now' compared with a column
        "SELECT datetime(id, 'unixepoch') FROM items",           # a date function of a column
        "SELECT name FROM items /* date('now') */ WHERE id > 0",  # 'now' inside a comment
        "SELECT strftime('%Y', id, 'unixepoch') FROM items",       # a format and a column as time value
        "SELECT date(datetime(id, 'unixepoch')) FROM items",       # nested calls, each with a time value
    ])
    def test_reference_that_only_looks_like_the_clock_is_kept(self, items_db, sql):
        result = SQLExecutability(items_db).validate([answerable("Which items exist?", sql)])
        assert result.validities == [True]
        assert result.events == []

    def test_pair_with_a_clock_meaning_leaves_whole(self, items_db):
        # Stage 2 removes the meaning that reads the clock, and the pair rule its partner
        clock = meaning("Which items are recent?", "Added in the last five years.", "g1",
                               "SELECT name FROM items WHERE date('now', '-5 years') > '2000'")
        other = meaning("Which items are recent?", "The last one added.", "g1",
                               "SELECT name FROM items WHERE id = 2")
        result = SQLExecutability(items_db).validate([clock, other])
        assert result.validities == [False, True]
        kept, events = drop_incomplete_groups([other], [clock, other], result.stage_name)
        assert kept == []
        assert [e.event for e in result.events + events] == [EVENT_REFERENCE_SQL_FAILED, EVENT_GROUP_PARTNER_REMOVED]


class TestAverageOrSumOfWords:
    """Stage 2 drops a reference that averages or sums a column whose values are words.

    SQLite reads a word as 0, so such an average is a number that answers nothing.
    """

    @pytest.fixture
    def store(self, tmp_path) -> DBDataset:
        """Players with a work rate in words, a height stored as numeric text, and a weight as a number."""
        db_dir = tmp_path / "root" / "store"
        db_dir.mkdir(parents=True)
        conn = sqlite3.connect(db_dir / "store.sqlite")
        conn.execute("CREATE TABLE players (id INTEGER PRIMARY KEY, work_rate TEXT, height TEXT, weight INTEGER)")
        conn.executemany("INSERT INTO players (work_rate, height, weight) VALUES (?, ?, ?)",
                         [("low", "180", 70), ("medium", "175.5", 80), ("high", "190", 90), ("high", "", 85)])
        conn.execute("CREATE TABLE ratings (player_id INTEGER, grade TEXT)")
        conn.executemany("INSERT INTO ratings VALUES (?, ?)", [(1, "A"), (2, "B"), (3, "A")])
        conn.commit()
        conn.close()
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
        yield dataset
        dataset.close_connections()

    @pytest.mark.parametrize("sql", [
        "SELECT AVG(work_rate) FROM players",
        "SELECT SUM(p.work_rate) AS total FROM players AS p WHERE p.weight > 60",
        "SELECT AVG(DISTINCT work_rate) FROM players",
    ])
    def test_an_average_or_sum_of_words_is_removed_with_the_column_named(self, store, sql):
        result = SQLExecutability(store).validate([answerable("What is the average work rate?", sql, db_id="store")])
        assert result.validities == [False]
        [event] = result.events
        assert event.event == EVENT_REFERENCE_SQL_FAILED and "players.work_rate" in event.detail

    @pytest.mark.parametrize("sql", [
        "SELECT AVG(height) FROM players",                       # numeric text: SQLite converts it
        "SELECT AVG(CAST(work_rate AS REAL)) FROM players",      # the query's own conversion
        "SELECT SUM(weight) FROM players",                       # a number column
        "SELECT COUNT(work_rate), MAX(work_rate) FROM players",  # not an average or a sum
    ])
    def test_other_aggregates_are_kept(self, store, sql):
        result = SQLExecutability(store).validate([answerable("What is it?", sql, db_id="store")])
        assert result.validities == [True]
        assert result.events == []

    def test_an_alias_reused_for_a_table_without_the_column_is_not_read_as_words(self, store):
        # T1 names players outside and ratings inside; only players has height, a numeric text.
        # A lookup of height in ratings, which lacks it, would remove this sound reference by mistake.
        sql = ("SELECT AVG(T1.height) FROM players AS T1 WHERE T1.id IN "
               "(SELECT T1.player_id FROM ratings AS T1 WHERE T1.grade = 'A')")
        result = SQLExecutability(store).validate([answerable("What is the average height?", sql, db_id="store")])
        assert result.validities == [True]
        assert result.events == []

    def test_an_alias_reused_for_two_tables_still_finds_the_column_of_words(self, store):
        # T1 names ratings outside and players inside; only ratings has grade, which holds words
        sql = ("SELECT AVG(T1.grade) FROM ratings AS T1 WHERE T1.player_id IN "
               "(SELECT T1.id FROM players AS T1 WHERE T1.weight > 60)")
        result = SQLExecutability(store).validate([answerable("What is the average grade?", sql, db_id="store")])
        assert result.validities == [False]
        [event] = result.events
        assert "ratings.grade" in event.detail


class TestReferenceWidth:
    """Stage 2 drops a reference that returns more than 25 columns."""

    @pytest.mark.parametrize("width, kept", [(25, True), (26, False)])
    def test_a_reference_may_return_at_most_25_columns(self, items_db, width, kept):
        sql = "SELECT " + ", ".join(f"name AS c{i}" for i in range(width)) + " FROM items"
        result = SQLExecutability(items_db).validate([answerable("Show every detail of the items.", sql)])
        assert result.validities == [kept]
        if not kept:
            [event] = result.events
            assert event.event == EVENT_REFERENCE_SQL_FAILED
            assert "returns 26 columns, more than the limit of 25" in event.detail


class TestRowsLeftOpen:
    """Stage 2 drops a reference whose SQL leaves open which rows it returns."""

    @pytest.fixture
    def team(self, tmp_path) -> DBDataset:
        """Four players: Ann 180, Bob 175, Cid 175, Dan 170. Bob and Cid tie."""
        db_dir = tmp_path / "root" / "team"
        db_dir.mkdir(parents=True)
        conn = sqlite3.connect(db_dir / "team.sqlite")
        conn.execute("CREATE TABLE players (name TEXT, height INTEGER)")
        conn.executemany("INSERT INTO players VALUES (?, ?)", [("Ann", 180), ("Bob", 175), ("Cid", 175), ("Dan", 170)])
        conn.commit()
        conn.close()
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
        yield dataset
        dataset.close_connections()

    def validate(self, team: DBDataset, *questions: Question):
        return SQLExecutability(team).validate(list(questions))

    def test_a_limit_that_cuts_through_a_tie_removes_the_reference(self, team):
        result = self.validate(team, answerable("Who are the two tallest players?",
                                                "SELECT name FROM players ORDER BY height DESC LIMIT 2", db_id="team"))
        assert result.validities == [False]
        [event] = result.events
        assert event.event == EVENT_REFERENCE_SQL_FAILED
        assert "LIMIT cuts through rows that tie on the ORDER BY" in event.detail

    def test_a_limit_through_keys_that_differ_only_by_float_noise_is_open(self, team):
        # Ann's key is 0.30000000000000004 and Bob's 0.3: equal for EX, so LIMIT 1 picks one of two
        sql = ("SELECT name FROM players ORDER BY CASE name WHEN 'Ann' THEN 0.1 + 0.2 WHEN 'Bob' THEN 0.3 "
               "ELSE 1 END LIMIT 1")
        result = self.validate(team, answerable("Which player comes first?", sql, db_id="team"))
        assert result.validities == [False]
        [event] = result.events
        assert "LIMIT cuts through rows that tie on the ORDER BY" in event.detail

    def test_a_limit_at_a_tie_of_identical_rows_is_kept(self, team):
        # Bob and Cid tie, but either one gives the same row, so the result is fixed
        result = self.validate(team, answerable("What are the two largest heights?",
                                                "SELECT height FROM players ORDER BY height DESC LIMIT 2", db_id="team"))
        assert result.validities == [True] and result.events == []

    @pytest.mark.parametrize("limit", [1, 3])
    def test_a_limit_outside_the_ties_is_kept(self, team, limit):
        result = self.validate(team, answerable("Who are the tallest players?",
                                                f"SELECT name FROM players ORDER BY height DESC LIMIT {limit}", db_id="team"))
        assert result.validities == [True] and result.events == []

    def test_a_key_that_sqlglot_renders_with_other_values_decides_no_tie(self, tmp_path):
        """sqlglot renders CAST(d AS DATE) as DATE(d), which gives NULL for these integers, so every row
        of the rewritten query ties. The rewritten query does not keep the reference's own row, so its
        keys decide nothing, and the reference, which has no tie at its cut, is kept."""
        db_dir = tmp_path / "root" / "events"
        db_dir.mkdir(parents=True)
        conn = sqlite3.connect(db_dir / "events.sqlite")
        conn.execute("CREATE TABLE events (name TEXT, d INTEGER)")
        conn.executemany("INSERT INTO events VALUES (?, ?)", [("a", 20200101), ("b", 20210101), ("c", 20190101)])
        conn.commit()
        conn.close()
        dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
        result = SQLExecutability(dataset).validate([answerable(
            "Which event is the latest?", "SELECT name FROM events ORDER BY CAST(d AS DATE) DESC LIMIT 1", db_id="events")])
        dataset.close_connections()
        assert result.validities == [True] and result.events == []

    def test_a_reference_that_depends_on_scan_order_is_removed(self, team):
        # Without ORDER BY, SQLite returns the first row it reads, and a backward scan reads another
        result = self.validate(team, answerable("Name one player.", "SELECT name FROM players LIMIT 1", db_id="team"))
        assert result.validities == [False]
        [event] = result.events
        assert "returns other rows when SQLite reads the tables in another order" in event.detail

    @pytest.mark.parametrize("sql", ["SELECT name FROM players", "SELECT name FROM players ORDER BY height DESC"])
    def test_an_unlimited_reference_is_kept_whatever_its_ties(self, team, sql):
        result = self.validate(team, answerable("List the players.", sql, db_id="team"))
        assert result.validities == [True] and result.events == []

    def test_a_pair_that_differs_only_inside_a_tie_is_removed(self, team):
        # The two rankings differ only in the order of Bob and Cid, which EX does not score
        by_height = meaning("Rank the players.", "By height.", "g_tie",
                                   "SELECT name FROM players ORDER BY height DESC", db_id="team")
        then_name = meaning("Rank the players.", "By height, then by name from Z to A.", "g_tie",
                                   "SELECT name FROM players ORDER BY height DESC, name DESC", db_id="team")
        tallest = meaning("Order the players.", "Tallest first.", "g_dir",
                                 "SELECT name FROM players ORDER BY height DESC, name", db_id="team")
        shortest = meaning("Order the players.", "Shortest first.", "g_dir",
                                  "SELECT name FROM players ORDER BY height, name", db_id="team")
        result = self.validate(team, by_height, then_name, tallest, shortest)
        assert result.validities == [False, False, True, True]
        assert [(e.event, e.ambiguity_group_id) for e in result.events] == [(EVENT_SAME_RESULTS, "g_tie")] * 2


class TestMeaningsDistinct:
    """Stage 2 ends by removing an ambiguous question whose two references EX cannot tell apart.

    The check uses only the references, so no model is asked about a pair that fails it.
    """

    def test_equivalent_references_drop_the_group_and_distinct_ones_are_kept(self, items_db):
        same_a = meaning("Which items are late?", "After the first.", "g_same", "SELECT name FROM items WHERE id > 1")
        same_b = meaning("Which items are late?", "From the second.", "g_same", "SELECT name FROM items WHERE id >= 2")
        diff_a = meaning("Which item is first?", "The lowest id.", "g_diff", "SELECT name FROM items WHERE id = 1")
        diff_b = meaning("Which item is first?", "The highest id.", "g_diff", "SELECT name FROM items WHERE id = 2")
        result = SQLExecutability(items_db).validate([same_a, same_b, diff_a, diff_b])
        assert result.validities == [False, False, True, True]
        assert [(e.event, e.ambiguity_group_id) for e in result.events] == [(EVENT_SAME_RESULTS, "g_same")] * 2

    def test_extra_column_in_one_interpretation_counts_as_not_distinct(self, items_db):
        # The comparator accepts extra predicted columns, so a system answering with the
        # wider query would be scored correct for the narrower one
        narrow = meaning("Which items exist?", "Names only.", "g1", "SELECT name FROM items")
        wide = meaning("Which items exist?", "Names and ids.", "g1", "SELECT name, id FROM items")
        result = SQLExecutability(items_db).validate([narrow, wide])
        assert result.validities == [False, False]
        assert [e.event for e in result.events] == [EVENT_SAME_RESULTS] * 2

    def test_pair_whose_comparison_has_no_result_is_removed(self, items_db, monkeypatch):
        # A pair that cannot be checked is removed
        comparison_without_result(items_db, monkeypatch)
        first = meaning("Which item is first?", "The lowest id.", "g1", "SELECT name FROM items WHERE id = 1")
        last = meaning("Which item is first?", "The highest id.", "g1", "SELECT name FROM items WHERE id = 2")
        result = SQLExecutability(items_db).validate([first, last])
        assert result.validities == [False, False]
        assert [e.event for e in result.events] == [EVENT_SAME_RESULTS] * 2

    def test_a_pair_with_a_failed_reference_is_left_to_the_pair_rule(self, items_db):
        # The generator's pair rule removes the other meaning, so the pair is reported once
        broken = meaning("Which item is first?", "The lowest id.", "g1", "SELECT nope FROM items")
        intact = meaning("Which item is first?", "The highest id.", "g1", "SELECT name FROM items WHERE id = 2")
        result = SQLExecutability(items_db).validate([broken, intact])
        assert result.validities == [False, True]
        assert [e.event for e in result.events] == [EVENT_REFERENCE_SQL_FAILED]


class TestDifficultyRules:
    """The level measured from a query follows the criteria that the generation prompt shows."""

    @pytest.mark.parametrize("level", list(DIFFICULTY_CRITERIA))
    def test_criteria_examples_get_their_own_level(self, level):
        # The example query of each level in the prompt's criteria gets that level
        sql = re.search(r"```sql\n(.*?)```", DIFFICULTY_CRITERIA[level], re.S).group(1)
        assert classify_sql_difficulty(sql) == level

    @pytest.mark.parametrize("operator", ["UNION", "UNION ALL", "INTERSECT", "EXCEPT"])
    def test_set_operations_are_highly_complex(self, operator):
        sql = f"SELECT name FROM items {operator} SELECT name FROM stock"
        assert classify_sql_difficulty(sql) == QuestionDifficulty.HIGHLY_COMPLEX

    def test_keywords_inside_literals_and_quoted_names_are_ignored(self):
        assert classify_sql_difficulty("SELECT SUM(\"Free Meal Count (K-12)\") FROM frpm") == QuestionDifficulty.SIMPLE
        assert classify_sql_difficulty("SELECT name FROM items WHERE note = 'a UNION b'") == QuestionDifficulty.SIMPLE

    def test_only_a_subquery_inside_a_subquery_is_nested(self):
        side_by_side = "SELECT a FROM t WHERE x IN (SELECT y FROM u) AND z IN (SELECT w FROM v)"
        nested = "SELECT a FROM t WHERE x IN (SELECT y FROM u WHERE z IN (SELECT w FROM v))"
        assert classify_sql_difficulty(side_by_side) == QuestionDifficulty.MODERATE
        assert classify_sql_difficulty(nested) == QuestionDifficulty.COMPLEX

    def test_joins_written_with_commas_or_quoted_self_joins_are_detected(self):
        assert classify_sql_difficulty("SELECT p.a FROM p, q WHERE p.id = q.id") == QuestionDifficulty.MODERATE
        self_join = 'SELECT a.x FROM "posts" a JOIN "posts" b ON a.id = b.parent_id'
        assert classify_sql_difficulty(self_join) == QuestionDifficulty.COMPLEX
