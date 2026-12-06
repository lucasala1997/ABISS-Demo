"""Tests for analysis.results.intervals: the paired bootstrap and the bold rule of the result tables.

One bootstrap scores every system and mode on the same draws of questions, keeps the two meanings of an
ambiguous pair together, keeps the size of every subcategory, and gives intervals that hold the true rate
about as often as they claim. Bold goes to the best system and to every system whose difference from the
best has an interval that includes zero.
"""
import json

import numpy as np
import pytest

from analysis.results import __main__ as cli
from analysis.results.intervals import (
    Bootstrap, conversation_counts, holm, percentile_interval, stratified_weights,
)
from analysis.results.metrics import mode_metrics
from analysis.results.tables import build_summary
from tests.helpers.benchmark import make_conversation, make_run, make_turn, write_run


def conv(question_id: str, kind: str = "answerable", mode: str = "ground_truth", subname: str | None = None,
         **flags) -> dict:
    """A conversation whose question has an identifier, and optionally another answerable subcategory.
    A meaning of an ambiguous pair carries its group id, as in the benchmark's result files."""
    conversation = make_conversation(kind=kind, mode=mode, text=question_id, **flags)
    conversation["question"]["question_id"] = question_id
    if kind == "ambiguous":
        conversation["question"]["ambiguity_group_id"] = "amb_" + question_id.rsplit("_", 1)[0]
    if subname is not None:
        conversation["question"]["category"]["subname"] = subname
    return conversation


def test_rounds_draw_the_same_questions_for_every_system_and_mode():
    # A and B answer alike, and A answers alike in both modes: on shared draws every difference is exactly 0
    outcomes = [bool(i % 3) for i in range(40)]
    def run(model):
        return make_run(model, [conv(f"q_{i}_0", mode=mode, solved=solved)
                                for i, solved in enumerate(outcomes) for mode in ("ground_truth", "predicted")])
    intervals = build_summary([run("A"), run("B")], ["A", "B"], rounds=500)["intervals"]
    assert intervals["overall"]["bird_dev"]["ex_ground_truth"]["pairwise"][0]["interval"] == [0.0, 0.0]
    contrast = intervals["mode_contrasts"]["bird_dev"]["ex"]["ground_truth_minus_predicted"]["A"]
    assert contrast["interval"] == [0.0, 0.0]


def test_a_round_never_splits_an_ambiguous_pair():
    # Meaning 0 of every pair is right and meaning 1 wrong: drawn together, EX is 50% in every round
    conversations = [conv(f"q_{i}_{meaning}", kind="ambiguous", solved=meaning == 0)
                     for i in range(30) for meaning in (0, 1)]
    intervals = build_summary([make_run("A", conversations)], ["A"], rounds=500)["intervals"]
    assert intervals["runs"]["bird_dev"]["A"]["ground_truth"]["ex_ambiguous"] == [50.0, 50.0]


def test_each_round_keeps_the_size_of_every_subcategory():
    weights = stratified_weights([[0, 1, 2], [3, 4]], 5, rounds=200, rng=np.random.default_rng(0))
    assert (weights[:, [0, 1, 2]].sum(axis=1) == 3).all()
    assert (weights[:, [3, 4]].sum(axis=1) == 2).all()


def test_intervals_cover_the_true_rate_about_95_percent_of_the_time():
    # Two subcategories of 60 questions; each question has its own success rate, drawn from a Beta
    # distribution per subcategory. The true EX is the mean of the two subcategories' mean rates.
    rng = np.random.default_rng(1)
    shapes = {"Without Evidence": (2.0, 2.0), "With Evidence": (5.0, 2.0)}
    truth = 100 * np.mean([a / (a + b) for a, b in shapes.values()])
    covered = 0
    replications = 200
    for replication in range(replications):
        conversations = []
        for stratum, (subname, (a, b)) in enumerate(shapes.items()):
            for i in range(60):
                solved = bool(rng.random() < rng.beta(a, b))
                conversations.append(conv(f"q_{stratum}x{i}_0", subname=subname, solved=solved))
        boot = Bootstrap([make_run("A", conversations)], rounds=1000, seed=replication)
        low, high = percentile_interval(boot.cell("bird_dev", "A", "ground_truth", "ex"))
        covered += low <= truth <= high
    assert 0.90 <= covered / replications <= 0.99


def test_per_conversation_counts_add_up_to_every_table_value():
    # The bootstrap scores sums of per-question counts, so those sums must give the tables' values
    relevant = make_turn(question="which year?", relevance="Relevant")
    technical = make_turn(question="which table?", relevance="Technical")
    conversations = [
        conv("q_a_0", kind="ambiguous", turns=[relevant, make_turn(sql="SELECT 1")], solved=True, hedged=True,
             hedgeable=True),
        conv("q_a_1", kind="ambiguous", turns=[technical, relevant, make_turn(sql="SELECT 2")], solved=False,
             hedgeable=True),
        conv("q_b_0", kind="ambiguous", turns=[make_turn(sql="SELECT 3")], solved=True, hedged=False, hedgeable=False),
        conv("q_c_0", kind="answerable", solved=True),
        conv("q_d_0", kind="unanswerable", turns=[make_turn(feedback="no data")], explained=True),
        conv("q_e_0", kind="unanswerable", solved=False, explained=False),
    ]
    metrics = mode_metrics(conversations, "ground_truth")
    totals: dict[str, list[float]] = {}
    for conversation in conversations:
        for name, (numerator, denominator) in conversation_counts(conversation, "ground_truth").items():
            if name != "subcategory":
                totals.setdefault(name, [0, 0])
                totals[name][0] += numerator
                totals[name][1] += denominator
    for name, (numerator, denominator) in totals.items():
        block, _, inner = name.partition(".")
        entry = metrics[block][inner] if inner else metrics[block]
        assert (entry["numerator"], entry["denominator"]) == (numerator, denominator), name
    assert {"ex", "fb", "ex_ambiguous", "interaction.air", "interaction.ttr", "hedging.hedge_rate"} <= set(totals)


def test_bold_marks_the_best_and_every_system_whose_difference_includes_zero():
    # A solves 50 of 60 questions, B the same but one fewer, C only 10: A and B are bold, C is not
    def run(model, solved_count, flip=None):
        return make_run(model, [conv(f"q_{i}_0", solved=(i < solved_count) != (i == flip)) for i in range(60)])
    summary = build_summary([run("A", 50), run("B", 50, flip=0), run("C", 10)], ["A", "B", "C"], rounds=1000)
    column = summary["intervals"]["overall"]["bird_dev"]["ex_ground_truth"]
    assert column["best"] == "A"
    assert sorted(column["bold"]) == ["A", "B"]


def test_holm_adjusts_as_computed_by_hand():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([None, 0.5]) == [None, 0.5]


def test_the_same_seed_gives_the_same_intervals_and_the_summary_records_it(tmp_path):
    runs = [make_run("A", [conv(f"q_{i}_0", solved=bool(i % 2)) for i in range(30)])]
    first = build_summary(runs, ["A"], rounds=300, seed=7)["intervals"]
    second = build_summary(runs, ["A"], rounds=300, seed=7)["intervals"]
    assert first == second
    assert (first["method"]["rounds"], first["method"]["seed"]) == (300, 7)
    # The command line passes both on, and the summary file records them
    path = write_run(tmp_path / "a.json", "M")
    cli.main(["--inputs", str(path), "--average-models", "M", "--output-dir", str(tmp_path / "out"),
              "--bootstrap-rounds", "50", "--bootstrap-seed", "3"])
    method = json.loads((tmp_path / "out" / "summary.json").read_text())["intervals"]["method"]
    assert (method["rounds"], method["seed"]) == (50, 3)


def test_numbered_ids_of_unpaired_questions_stay_separate_units():
    """Only a meaning of an ambiguous pair loses its suffix: ids such as bird_1 ... bird_40 are 40 units."""
    conversations = [conv(f"bird_{i}", solved=bool(i % 2)) for i in range(1, 41)]
    intervals = build_summary([make_run("A", conversations)], ["A"], rounds=500)["intervals"]
    low, high = intervals["runs"]["bird_dev"]["A"]["ground_truth"]["ex"]
    assert low < 50.0 < high


def test_a_system_named_like_the_average_row_is_refused():
    with pytest.raises(ValueError, match="named 'average'"):
        build_summary([make_run("average", [conv("q_1_0")])], ["average"], rounds=0)


def test_an_unknown_metric_name_raises_instead_of_losing_its_interval():
    from analysis.results.intervals import Bootstrap
    boot = Bootstrap([make_run("A", [conv(f"q_{i}_0", solved=bool(i % 2)) for i in range(10)])], rounds=50)
    assert boot.cell("bird_dev", "A", "ground_truth", "ex") is not None
    with pytest.raises(KeyError, match="exx"):
        boot.cell("bird_dev", "A", "ground_truth", "exx")


def test_mean_metrics_are_exactly_the_metrics_that_mean_builds():
    """MEAN_METRICS, kept by hand, must list every metric whose value is its numerator over its denominator
    (metrics.mean); every other metric is a percentage (metrics.rate). A drift would scale an interval by 100."""
    from analysis.results.intervals import MEAN_METRICS
    from analysis.results.metrics import mode_metrics
    conversations = [conv(f"q_{i}_{m}", kind="ambiguous", solved=m == 0) for i in range(4) for m in (0, 1)]
    metrics = mode_metrics(conversations, "ground_truth")
    entries = {name: entry for name, entry in metrics.items() if isinstance(entry, dict) and "numerator" in entry}
    for block in ("interaction", "hedging"):
        entries.update({f"{block}.{inner}": value for inner, value in metrics[block].items()
                        if isinstance(value, dict) and "numerator" in value})
    checked = []
    for name, entry in entries.items():
        if entry["value"] is None or not entry["denominator"] or not entry["numerator"]:
            continue
        ratio = entry["numerator"] / entry["denominator"]
        expected = ratio if name in MEAN_METRICS else 100 * ratio
        assert entry["value"] == pytest.approx(expected), name
        checked.append(name)
    # At least one mean and one percentage are checked
    assert {"interaction.avg_turns", "ex"} <= set(checked)


def test_the_order_of_the_input_files_does_not_change_the_intervals():
    """The datasets draw in name order, so naming Spider's files before BIRD's gives the same intervals."""
    def runs(dataset):
        return [make_run(model, [conv(f"q_{i}_0", solved=bool((i + j) % 3)) for i in range(30)], dataset=dataset)
                for j, model in enumerate(("A", "B"))]
    bird, spider = runs("bird_dev"), runs("spider_test")
    first = build_summary(bird + spider, ["A", "B"], rounds=300)["intervals"]
    second = build_summary(spider + bird, ["A", "B"], rounds=300)["intervals"]
    for dataset in ("bird_dev", "spider_test"):
        assert first["runs"][dataset] == second["runs"][dataset]
        assert first["overall"][dataset] == second["overall"][dataset]
