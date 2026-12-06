"""Tests for balanced sampling: whole pairs of meanings, an even count per subcategory and an even cap.

The two meanings of an ambiguous question are drawn together, so that both meanings of every
evaluated ambiguous question are present, and every subcategory keeps the same even count.
Within a subcategory the draw goes round the databases.
"""
from collections import Counter

import pytest

from categories import AnswerableWithoutEvidenceCategory, ImproperQuestionCategory, LexicalVaguenessCategory
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from utils.balancing import BALANCE_SEED, balance_questions, category_key_from_dataclass


def _single(category, index: int | str, db_id: str = "db") -> Question:
    if category.is_answerable():
        return Question(db_id, f"{category.get_name()} {index}", None, "SELECT 1", category,
                        QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE)
    return QuestionUnanswerable(db_id, f"{category.get_name()} {index}", None, None, category,
                                QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE,
                                hidden_knowledge="Not in the database.", is_solvable=False)


def _pair(index: int, db_id: str = "db") -> list[Question]:
    """The two meanings of one ambiguous question, which share an ambiguity group."""
    return [QuestionUnanswerable(db_id, f"big cities {index}", None, f"SELECT {meaning}", LexicalVaguenessCategory(),
                                 QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE, hidden_knowledge=f"meaning {meaning}",
                                 is_solvable=True, ambiguity_group_id=f"g{index}")
            for meaning in (1, 2)]


def _singles(counts: dict[str, int], category=None) -> list[Question]:
    """Single questions of one subcategory, counts[db] of them on each database."""
    category = category or AnswerableWithoutEvidenceCategory()
    return [_single(category, f"{db_id} {i}", db_id) for db_id, count in counts.items() for i in range(count)]


def _assert_pairs_are_whole(questions: list[Question]) -> None:
    sizes = Counter(q.ambiguity_group_id for q in questions if isinstance(q, QuestionUnanswerable) and q.ambiguity_group_id)
    assert set(sizes.values()) <= {2}


# ---------------------------------------------------------------------------
# The draw goes round the databases
# ---------------------------------------------------------------------------

def test_the_draw_takes_one_question_from_each_database_in_turn():
    balanced = balance_questions(_singles({"a": 10, "b": 10, "c": 10}), category_key_from_dataclass, cap=6)

    assert Counter(q.db_id for q in balanced) == {"a": 2, "b": 2, "c": 2}


def test_a_database_that_runs_out_does_not_shorten_the_group():
    balanced = balance_questions(_singles({"a": 1, "b": 2, "c": 10}), category_key_from_dataclass, cap=8)

    assert Counter(q.db_id for q in balanced) == {"a": 1, "b": 2, "c": 5}


def _mixed_pool() -> list[Question]:
    """Three subcategories on three databases: 16 answerable, 9 pairs (18 questions) and 13 unanswerable."""
    pairs = [question for db_id, first, count in (("a", 0, 4), ("b", 4, 3), ("c", 7, 2))
             for index in range(first, first + count) for question in _pair(index, db_id)]
    return (_singles({"a": 7, "b": 5, "c": 4})
            + pairs
            + _singles({"a": 5, "b": 5, "c": 3}, ImproperQuestionCategory()))


def test_the_protocol_seed_draws_the_pinned_set_from_a_fixed_pool():
    """The set that the protocol's seed draws is pinned, so that a change of the shuffle order or of the seed,
    which would give the benchmark another set of questions, fails here."""
    balanced = balance_questions(_mixed_pool(), category_key_from_dataclass, seed=BALANCE_SEED, cap=6)

    assert [question.question for question in balanced] == [
        "Answerable b 4", "Answerable c 1", "Answerable a 1", "Answerable b 3", "Answerable c 2", "Answerable a 3",
        "Improper Question b 2", "Improper Question c 0", "Improper Question a 4", "Improper Question b 1",
        "Improper Question c 1", "Improper Question a 3",
        "big cities 5", "big cities 5", "big cities 7", "big cities 7", "big cities 0", "big cities 0"]


@pytest.mark.parametrize("cap, count", [(None, 12), (6, 6)])
def test_every_subcategory_draws_an_even_count_of_whole_pairs_from_every_database(cap, count):
    # The smallest subcategory (13 questions) sets an even count, and the cap lowers it.
    # A pair is never split, and one seed gives the same set.
    balanced = balance_questions(_mixed_pool(), category_key_from_dataclass, seed=7, cap=cap)

    assert set(Counter(category_key_from_dataclass(q) for q in balanced).values()) == {count}
    _assert_pairs_are_whole(balanced)
    assert len({id(q) for q in balanced}) == len(balanced)
    assert balanced == balance_questions(_mixed_pool(), category_key_from_dataclass, seed=7, cap=cap)
    # Every subcategory draws from every database: 6 questions or 3 pairs cover three databases
    for key in {category_key_from_dataclass(q) for q in balanced}:
        assert {q.db_id for q in balanced if category_key_from_dataclass(q) == key} == {"a", "b", "c"}


def test_the_draw_refuses_a_broken_pair_an_odd_cap_a_mixed_group_and_a_group_below_one_pair():
    """A pair that lost a meaning cannot be drawn whole, a cap must keep whole pairs, a subcategory holds either
    pairs or single questions, and a subcategory needs at least one pair's worth of questions."""
    broken = [q for q in _mixed_pool() if (q.question, q.sql) != ("big cities 8", "SELECT 2")]
    with pytest.raises(ValueError, match="exactly 2"):
        balance_questions(broken, category_key_from_dataclass)
    for odd_or_empty_cap in (3, 0):
        with pytest.raises(ValueError, match="even"):
            balance_questions(_mixed_pool(), category_key_from_dataclass, cap=odd_or_empty_cap)
    with pytest.raises(ValueError, match="mixes 1 pairs with 1"):
        balance_questions(_pair(0) + [_single(LexicalVaguenessCategory(), "single")], category_key_from_dataclass)
    with pytest.raises(ValueError, match="fewer than one pair"):
        balance_questions(_singles({"a": 4}) + _singles({"a": 1}, ImproperQuestionCategory()), category_key_from_dataclass)


def test_balancing_an_empty_pool_names_the_cause():
    """An earlier filter (--db_ids, the clock rule) can leave no question; the error must say so."""
    with pytest.raises(ValueError, match="no questions to balance"):
        balance_questions([], category_key_from_dataclass, seed=42)
