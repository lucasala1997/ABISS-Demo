"""Tests for the SQL result comparison of EX and of the validation challengers.

Two results match when the predicted one holds the reference's columns, matched by their values
and not by their names, in any column order and with extra columns allowed. Rows count as a
multiset, unless the reference has a top-level ORDER BY, and then rows that tie on every ORDER BY
key may come in any order among themselves. Floats match after rounding away
floating-point noise. A column search that reaches its work limit gives no result, which every
caller counts as no match.
"""
import itertools
import logging
import math
import random
import sqlite3
from collections import Counter

import pytest

import db_datasets.db_dataset as db_module
from db_datasets.db_dataset import DBDataset, _canonical_rows, _has_top_level_order_by


@pytest.fixture
def unordered_db(tmp_path) -> DBDataset:
    """A dataset with one database 'shop' whose table has no natural row order."""
    db_dir = tmp_path / "root" / "shop"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "shop.sqlite")
    conn.execute("CREATE TABLE items (id INTEGER, name TEXT, price REAL)")
    conn.executemany("INSERT INTO items VALUES (?, ?, ?)",
                     [(1, "apple", 3.0), (2, "pear", 1.0), (3, "fig", 2.0)])
    conn.commit()
    conn.close()
    dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
    yield dataset
    dataset.close_connections()


def _brute_force(cols_gen, rows_gen, cols_gt, rows_gt, ordered: bool) -> bool:
    """The comparator's contract, checked over every one-to-one column mapping."""
    if len(rows_gen) != len(rows_gt) or len(cols_gen) < len(cols_gt):
        return False
    if not rows_gen:
        return True
    for mapping in itertools.permutations(range(len(cols_gen)), len(cols_gt)):
        projected = [tuple(row[j] for j in mapping) for row in rows_gen]
        if (projected == rows_gt) if ordered else (Counter(projected) == Counter(rows_gt)):
            return True
    return False


class TestRowOrder:
    """Row order counts only when the reference SQL has a top-level ORDER BY."""

    def test_reference_without_order_by_accepts_any_row_order(self, unordered_db):
        assert unordered_db.compare_query_results(
            "shop",
            predicted_sql="SELECT id, name FROM items ORDER BY price",
            ground_truth_sql="SELECT id, name FROM items",
        ) is True

    def test_reference_with_order_by_requires_its_order(self, unordered_db):
        gold = "SELECT name FROM items ORDER BY id DESC"
        assert unordered_db.compare_query_results("shop", "SELECT name FROM items ORDER BY id", gold) is False
        assert unordered_db.compare_query_results("shop", "SELECT name FROM items ORDER BY id DESC", gold) is True

    def test_column_rules_still_hold_without_order(self, unordered_db):
        # Aliases ignored, columns in another order, one extra column, rows shuffled
        assert unordered_db.compare_query_results(
            "shop",
            predicted_sql="SELECT price AS p, name AS n, id AS i FROM items ORDER BY name",
            ground_truth_sql="SELECT id, name FROM items",
        ) is True

    @pytest.mark.parametrize("rows_gen, rows_gt", [
        # Each column holds the right values, but the rows pair them differently
        ([(1, "b"), (2, "a")], [(1, "a"), (2, "b")]),
        # The same values, but another count of each row
        ([(1, "x"), (2, "x"), (2, "x")], [(1, "x"), (1, "x"), (2, "x")]),
    ], ids=["rows-paired-differently", "duplicate-rows-counted"])
    def test_multiset_comparison_keeps_rows_together(self, unordered_db, rows_gen, rows_gt):
        assert unordered_db._compare_results_relaxed(["id", "name"], rows_gen, ["id", "name"], rows_gt,
                                           row_order_matters=False) is False

    @pytest.mark.parametrize("sql, expected", [
        ("SELECT a FROM t ORDER BY a", True),
        ("SELECT a FROM t\nORDER\n  BY a DESC LIMIT 3", True),
        ("SELECT a FROM t UNION SELECT a FROM u ORDER BY 1", True),
        ("WITH c AS (SELECT a FROM t) SELECT a FROM c ORDER BY a", True),
        ("SELECT a FROM t", False),
        ("SELECT * FROM (SELECT a FROM t ORDER BY a LIMIT 2)", False),
        ("WITH c AS (SELECT a FROM t ORDER BY a LIMIT 2) SELECT a FROM c", False),
        ("SELECT a, ROW_NUMBER() OVER (ORDER BY a) FROM t", False),
        ("SELECT a FROM t WHERE b = 'x ORDER BY y'", False),
        ("SELECT a FROM t -- ORDER BY a", False),
        # A comment between ORDER and BY splits sqlglot's ORDER_BY token into two words
        ("SELECT a FROM t ORDER /* x */ BY a", True),
        ("SELECT a FROM t ORDER -- x\n BY a", True),
        # sqlglot's parser rejects this median query; the tokenizer still finds the outer ORDER BY
        ("SELECT a FROM t WHERE a > (SELECT AVG(a) FROM (SELECT a FROM t ORDER BY a "
         "LIMIT 2 - (SELECT COUNT(*) FROM t) % 2 OFFSET (SELECT (COUNT(*) - 1) / 2 FROM t))) ORDER BY a", True),
    ])
    def test_top_level_order_by_detection(self, sql, expected):
        assert _has_top_level_order_by(sql) is expected


@pytest.mark.parametrize("cols_gen, expected", [
    (["a"], False),            # an empty result still needs the reference's column count
    (["a", "b", "c"], True),
], ids=["fewer-columns", "enough-columns"])
def test_empty_results_still_need_the_reference_columns(unordered_db, cols_gen, expected):
    assert unordered_db._compare_results_relaxed(cols_gen, [], ["a", "b"], [], row_order_matters=False) is expected


@pytest.fixture
def players(tmp_path) -> DBDataset:
    """A dataset 'team' with four players: Ann 180, Bob 175, Cid 175, Dan 170. Bob and Cid tie."""
    db_dir = tmp_path / "tied" / "team"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "team.sqlite")
    conn.execute("CREATE TABLE players (name TEXT, height INTEGER)")
    conn.executemany("INSERT INTO players VALUES (?, ?)", [("Ann", 180), ("Bob", 175), ("Cid", 175), ("Dan", 170)])
    conn.commit()
    conn.close()
    dataset = DBDataset(db_root_path=str(tmp_path / "tied"), db_name="test")
    yield dataset
    dataset.close_connections()


def _brute_force_blocks(cols_gen, rows_gen, cols_gt, rows_gt, blocks) -> bool:
    """The block rule's contract: some column mapping gives every block the same multiset of rows."""
    if len(rows_gen) != len(rows_gt) or len(cols_gen) < len(cols_gt):
        return False
    if not rows_gen:
        return True
    for mapping in itertools.permutations(range(len(cols_gen)), len(cols_gt)):
        projected = [tuple(row[j] for j in mapping) for row in rows_gen]
        if all(Counter(r for r, b in zip(projected, blocks) if b == block)
               == Counter(r for r, b in zip(rows_gt, blocks) if b == block) for block in set(blocks)):
            return True
    return False


class TestTiedRows:
    """Rows that tie on every ORDER BY key may come in any order among themselves."""

    REFERENCE = "SELECT name FROM players ORDER BY height DESC"

    def test_tied_rows_may_come_in_any_order(self, players):
        swapped = "SELECT name FROM players ORDER BY height DESC, name DESC"  # Ann, Cid, Bob, Dan
        assert players.compare_query_results("team", swapped, self.REFERENCE) is True
        assert players.compare_query_results("team", self.REFERENCE, self.REFERENCE) is True

    def test_the_blocks_keep_their_order(self, players):
        shortest_first = "SELECT name FROM players ORDER BY height"
        bob_first = "SELECT name FROM players ORDER BY name = 'Bob' DESC, height DESC"  # Bob, Ann, Cid, Dan
        assert players.compare_query_results("team", shortest_first, self.REFERENCE) is False
        assert players.compare_query_results("team", bob_first, self.REFERENCE) is False

    def test_ties_allow_extra_columns_in_any_column_order(self, players):
        predicted = "SELECT height, name FROM players ORDER BY height DESC, name DESC"
        assert players.compare_query_results("team", predicted, self.REFERENCE) is True

    def test_a_reference_that_cannot_be_rewritten_reads_its_keys_from_its_own_result(self, players):
        # A compound query cannot be rewritten to return its keys, but its key is its second result
        # column, so the tied rows may come in any order
        reference = "SELECT name, height FROM players UNION ALL SELECT 'Eve', 160 ORDER BY 2 DESC"
        swapped = "SELECT name, height FROM players UNION ALL SELECT 'Eve', 160 ORDER BY 2 DESC, 1 DESC"
        assert players.compare_query_results("team", reference, reference) is True
        assert players.compare_query_results("team", swapped, reference) is True
        # DISTINCT ordered by a column that is not in the result: the keys cannot be read, so the order is strict
        distinct = "SELECT DISTINCT name FROM players ORDER BY height DESC"
        distinct_swapped = "SELECT DISTINCT name FROM players ORDER BY height DESC, name DESC"
        rows = players.execute_query("team", distinct)
        assert players.row_blocks("team", distinct, len(rows), rows, ["name"]) is None
        assert players.compare_query_results("team", distinct_swapped, distinct) is (
            rows == players.execute_query("team", distinct_swapped))

    def test_distinct_offset_and_star_references_tie_on_result_columns(self, players):
        """Each shape that keyed_query cannot rewrite gets its blocks when its key is a result column."""
        for reference in ("SELECT DISTINCT name, height FROM players ORDER BY height DESC",
                          "SELECT name, height FROM players ORDER BY height DESC LIMIT 4 OFFSET 0",
                          "SELECT * FROM players ORDER BY height DESC"):
            execution = players.execute_query_detailed("team", reference)
            blocks = players.row_blocks("team", reference, len(execution.rows), execution.rows, execution.columns)
            assert blocks == [0, 1, 1, 2], reference

    def test_keys_that_differ_only_by_float_noise_tie(self, players):
        # 0.1 + 0.2 is 0.30000000000000004, which EX reads as 0.3, so Ann and Bob tie
        reference = "SELECT name FROM players ORDER BY CASE name WHEN 'Ann' THEN 0.1 + 0.2 WHEN 'Bob' THEN 0.3 ELSE 1 END"
        swapped = "SELECT name FROM players ORDER BY CASE WHEN name IN ('Ann', 'Bob') THEN 0.3 ELSE 1 END, name"
        assert players.row_blocks("team", reference, 4)[:2] == [0, 0]
        assert players.compare_query_results("team", swapped, reference) is True

    def test_a_keyed_query_that_returns_other_rows_keeps_the_strict_order(self, players, monkeypatch):
        # If sqlglot's rendering sorted differently from the reference, its keys must not decide the blocks
        wrong = db_module.KeyedQuery(sql="SELECT name, height FROM players ORDER BY name DESC", width=1,
                                     key_positions=(1,), limit=None)
        monkeypatch.setattr(db_module, "keyed_query", lambda sql, extra_rows=0: wrong)
        rows = players.execute_query("team", self.REFERENCE)
        assert players.row_blocks("team", self.REFERENCE, 4, rows) is None
        swapped = "SELECT name FROM players ORDER BY height DESC, name DESC"
        assert players.compare_query_results("team", swapped, self.REFERENCE) is (rows == players.execute_query("team", swapped))

    def test_row_blocks_mark_rows_that_tie_on_every_key(self, players):
        assert players.row_blocks("team", self.REFERENCE, 4) == [0, 1, 1, 2]
        assert players.row_blocks("team", "SELECT name FROM players ORDER BY height DESC, name", 4) == [0, 1, 2, 3]
        assert players.row_blocks("team", "SELECT name AS n, height AS h FROM players ORDER BY 2 DESC", 4) == [0, 1, 1, 2]
        assert players.row_blocks("team", "SELECT name FROM players", 4) is None

    def test_blocks_agree_with_a_brute_force_check(self, unordered_db):
        rng = random.Random(1)
        for _ in range(3000):
            n_rows, n_gen, n_gt = rng.randint(1, 5), rng.randint(1, 4), rng.randint(1, 3)
            values = rng.choice([[0, 1], [0, 1, None, "a"]])
            rows_gt = [tuple(rng.choice(values) for _ in range(n_gt)) for _ in range(n_rows)]
            blocks = [0]
            for _ in range(n_rows - 1):
                blocks.append(blocks[-1] + rng.choice([0, 1]))
            if n_gt <= n_gen and rng.random() < 0.6:
                # A likely match: rows shuffled inside their blocks, columns permuted, random extras
                source = [row for block in sorted(set(blocks))
                          for row in rng.sample([r for r, b in zip(rows_gt, blocks) if b == block],
                                                blocks.count(block))]
                columns = list(range(n_gt)) + [-1] * (n_gen - n_gt)
                rng.shuffle(columns)
                rows_gen = [tuple(row[c] if c >= 0 else rng.choice(values) for c in columns) for row in source]
            else:
                rows_gen = [tuple(rng.choice(values) for _ in range(n_gen)) for _ in range(n_rows)]
            cols_gen, cols_gt = [f"g{j}" for j in range(n_gen)], [f"t{i}" for i in range(n_gt)]
            assert unordered_db._compare_results_relaxed(
                cols_gen, rows_gen, cols_gt, rows_gt, row_order_matters=True, row_blocks=blocks,
            ) == _brute_force_blocks(cols_gen, rows_gen, cols_gt, rows_gt, blocks)


class TestColumnSearch:
    """The column-mapping search stays exact and bounded."""

    @pytest.mark.parametrize("ordered", [True, False])
    def test_matches_brute_force_on_random_small_results(self, unordered_db, ordered):
        rng = random.Random(0)
        for _ in range(3000):
            n_rows, n_gen, n_gt = rng.randint(0, 4), rng.randint(0, 4), rng.randint(0, 3)
            values = rng.choice([[0, 1], [0, 1, None, 1.0, "a"]])
            rows_gt = [tuple(rng.choice(values) for _ in range(n_gt)) for _ in range(n_rows)]
            if n_gt <= n_gen and rng.random() < 0.5:
                # Build a likely match: shuffled rows, permuted columns, random extras
                source = rows_gt[:]
                rng.shuffle(source)
                columns = list(range(n_gt)) + [-1] * (n_gen - n_gt)
                rng.shuffle(columns)
                rows_gen = [tuple(row[c] if c >= 0 else rng.choice(values) for c in columns) for row in source]
            else:
                rows_gen = [tuple(rng.choice(values) for _ in range(n_gen)) for _ in range(n_rows)]
            cols_gen, cols_gt = [f"g{j}" for j in range(n_gen)], [f"t{i}" for i in range(n_gt)]
            assert unordered_db._compare_results_relaxed(
                cols_gen, rows_gen, cols_gt, rows_gt, row_order_matters=ordered,
            ) == _brute_force(cols_gen, rows_gen, cols_gt, rows_gt, ordered)

    def test_wide_result_with_repeated_columns_needs_no_wrong_guess(self, unordered_db, monkeypatch):
        # With twelve equal columns a search over every mapping would try 12! of them. Identical
        # columns are tried once, so the search makes no wrong guess: with a work limit of 0 it must still
        # find the match (a wrong guess would stop it and give None).
        monkeypatch.setattr(db_module, "COLUMN_MATCH_MAX_CELLS", 0)
        width = 12
        cols = [f"c{i}" for i in range(width)]
        rows_gen = [(0,) * width, (1,) * width]
        rows_gt = [(1,) * width, (0,) * width]
        assert unordered_db._compare_results_relaxed(cols, rows_gen, cols, rows_gt, row_order_matters=True) is False
        assert unordered_db._compare_results_relaxed(cols, rows_gen, cols, rows_gt, row_order_matters=False) is True

    def test_search_stops_at_budget_and_gives_no_result(self, unordered_db, monkeypatch, caplog):
        # At the work limit the result is unknown, with a warning.
        # Rows are all 4-bit vectors; generated columns are the 15 parity functions.
        # The last reference column is a negated parity, so only a full search can fail.
        points = list(itertools.product((0, 1), repeat=4))
        functions = [f for f in itertools.product((0, 1), repeat=4) if any(f)]
        parity = lambda f, p: sum(a & b for a, b in zip(f, p)) % 2
        rows_gen = [tuple(parity(f, p) for f in functions) for p in points]
        rows_gt = [p[:3] + (1 - sum(p[:3]) % 2,) for p in points]
        cols_gen, cols_gt = [""] * len(functions), [""] * 4
        monkeypatch.setattr(db_module, "COLUMN_MATCH_MAX_CELLS", 500)
        with caplog.at_level(logging.WARNING, logger="db_datasets.db_dataset"):
            assert unordered_db._compare_results_relaxed(cols_gen, rows_gen, cols_gt, rows_gt, row_order_matters=False) is None
        assert "Column matching stopped" in caplog.text

    def test_search_without_wrong_guesses_ignores_budget(self, unordered_db, monkeypatch):
        monkeypatch.setattr(db_module, "COLUMN_MATCH_MAX_CELLS", 0)
        rows_gt = [(i, i % 7, f"n{i}") for i in range(2000)]
        rows_gen = [(name, b, a) for a, b, name in reversed(rows_gt)]
        assert unordered_db._compare_results_relaxed(["x", "y", "z"], rows_gen, ["a", "b", "c"], rows_gt,
                                           row_order_matters=False) is True


class TestFloatTolerance:
    """Floats match after rounding to FLOAT_SIGNIFICANT_DIGITS significant digits, but never more coarsely than whole units."""

    @pytest.mark.parametrize("predicted, reference", [
        ("SELECT -1754.9299999999998", "SELECT -1754.93"),
        ("SELECT 0.1 + 0.2", "SELECT 0.3"),
        ("SELECT 1.00000000001", "SELECT 1.00000000002"),     # they differ beyond the tenth digit
    ])
    def test_float_noise_matches(self, unordered_db, predicted, reference):
        assert unordered_db.compare_query_results("shop", predicted, reference) is True

    @pytest.mark.parametrize("predicted, reference", [
        ("SELECT 1754.93", "SELECT 1754.94"),
        ("SELECT 1.000000001", "SELECT 1.000000002"),        # they differ at the tenth significant digit
        ("SELECT ROUND(1234.5678, 2)", "SELECT 1234.5678"),
    ])
    def test_real_differences_still_fail(self, unordered_db, predicted, reference):
        assert unordered_db.compare_query_results("shop", predicted, reference) is False

    @pytest.mark.parametrize("ordered", [True, False])
    def test_rounding_holds_in_both_column_searches(self, unordered_db, ordered):
        # Both searches match columns by hashing their values, so the rounding must come first
        rows_gt = [(1, 0.3, "a"), (2, -1754.93, "b")]
        rows_gen = [("a", 0.1 + 0.2, 1), ("b", -1754.9299999999998, 2)]
        if not ordered:
            rows_gen.reverse()
        assert unordered_db._compare_results_relaxed(["x", "y", "z"], rows_gen, ["i", "v", "n"], rows_gt,
                                           row_order_matters=ordered) is True

    def test_only_finite_floats_and_plain_number_texts_change(self):
        # Integers, other texts, NULL and infinity keep their values
        row = (12345678901, "0.30000000000000004", "007", None, math.inf, 0.1 + 0.2)
        assert _canonical_rows([row]) == [(12345678901, 0.3, "007", None, math.inf, 0.3)]

    @pytest.mark.parametrize("predicted, reference, expected", [
        ("SELECT 12345678901.000002", "SELECT 12345678901.0", True),   # noise above 10**10 is forgiven
        ("SELECT 12345678901.3", "SELECT 12345678904.9", False),        # a real difference there is not
        ("SELECT 12345678901", "SELECT 12345678902", False),            # integers stay exact
        # Ten significant digits would round 12345678901.0 to 12345678900.0, so the rounding
        # stops at whole units: it never turns an exact match into a failure
        ("SELECT 12345678901.0", "SELECT 12345678901", True),
    ])
    def test_large_floats_round_to_whole_units(self, unordered_db, predicted, reference, expected):
        assert unordered_db.compare_query_results("shop", predicted, reference) is expected

    def test_none_keeps_exact_equality(self, unordered_db, monkeypatch):
        monkeypatch.setattr(db_module, "FLOAT_SIGNIFICANT_DIGITS", None)
        assert unordered_db.compare_query_results("shop", "SELECT 0.1 + 0.2", "SELECT 0.3") is False


class TestNumberText:
    """A text that is exactly the plain decimal spelling of a number equals that number.

    Whether a column holds a number as text or as a number is a storage detail, so a reference
    that returns a stored text '2' and a system that casts it to 2.0 give the same answer.
    """

    @pytest.mark.parametrize("predicted, reference", [
        ("SELECT '2'", "SELECT 2"),
        ("SELECT 216.2", "SELECT '216.2'"),
        ("SELECT '2.50'", "SELECT 2.5"),
        ("SELECT '-3'", "SELECT -3"),
        ("SELECT '0.30000000000000004'", "SELECT 0.3"),       # the float rule applies after the conversion
    ])
    def test_a_plain_number_text_matches_its_number(self, unordered_db, predicted, reference):
        assert unordered_db.compare_query_results("shop", predicted, reference) is True

    @pytest.mark.parametrize("predicted, reference", [
        ("SELECT '007'", "SELECT 7"),          # a code with leading zeros is not the number
        ("SELECT '+2'", "SELECT 2"),
        ("SELECT ' 2'", "SELECT 2"),
        ("SELECT '1e3'", "SELECT 1000"),
        ("SELECT '2.'", "SELECT 2"),
    ])
    def test_other_texts_stay_text(self, unordered_db, predicted, reference):
        assert unordered_db.compare_query_results("shop", predicted, reference) is False

    def test_the_switch_keeps_text_and_numbers_apart(self, unordered_db, monkeypatch):
        monkeypatch.setattr(db_module, "NUMERIC_TEXT_MATCHES_NUMBER", False)
        assert unordered_db.compare_query_results("shop", "SELECT '2'", "SELECT 2") is False

    def test_a_number_text_too_long_for_int_compares_as_text(self, unordered_db):
        # int() refuses more than 4,300 digits; such a text must not stop the comparison
        long_number = "9" * 5000
        assert unordered_db.compare_query_results("shop", f"SELECT '{long_number}'", f"SELECT '{long_number}'") is True
        assert unordered_db.compare_query_results("shop", f"SELECT '{long_number}'", f"SELECT '8{long_number[1:]}'") is False
