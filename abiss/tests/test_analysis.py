"""Tests for analysis.results: which result files may share one analysis, where its outputs may go, and
how the tables count and average the metrics.

The analysis reads only the listed result files, refuses runs that differ in their questions or
settings, and never writes over an input. Every metric keeps its
numerator and denominator, and averages over models are means of unrounded per-model values.
"""
import importlib
import json
import random
from pathlib import Path

import pytest

from analysis.results import __main__ as cli
from analysis.results.inputs import Run, check_output_dir, load_runs
from analysis.results.metrics import interaction_stats, mode_metrics
from analysis.results.tables import build_summary, render_markdown
from categories import LexicalVaguenessCategory
from dataset_dataclasses.benchmark import (
    CategoryUse, Conversation, Interaction, RelevancyLabel, Results, SystemResponse,
)
from dataset_dataclasses.question import QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from tests.helpers.benchmark import RUN_METADATA, make_conversation, make_run, make_turn, write_run
from benchmarks.benchmark import RECUSAL_RULE


# ---------------------------------------------------------------------------
# Inputs and outputs
# ---------------------------------------------------------------------------

def test_output_dir_refuses_to_overwrite_an_input_file(tmp_path):
    # An output named like a listed input would replace the input
    with pytest.raises(ValueError, match="overwrite the input file"):
        check_output_dir(tmp_path / "out", ["summary.json", "tables.md"], [tmp_path / "out" / "tables.md"])
    assert check_output_dir(tmp_path / "out", ["summary.json"], [tmp_path / "runs" / "a.json"]) == \
        (tmp_path / "out").resolve()


def test_two_runs_of_one_model_on_one_dataset_are_rejected(tmp_path):
    first = write_run(tmp_path / "a.json", "M")
    second = write_run(tmp_path / "b.json", "M")
    with pytest.raises(ValueError, match="Two runs of M"):
        load_runs([first, second])


def test_runs_on_different_questions_are_rejected(tmp_path):
    first = write_run(tmp_path / "a.json", "model-1", texts=("q1", "q2"))
    second = write_run(tmp_path / "b.json", "model-2", texts=("q1", "q3"))
    with pytest.raises(ValueError, match="different questions"):
        load_runs([first, second])


def test_runs_with_different_settings_are_rejected(tmp_path):
    # Same questions, but another max_steps must not enter one average
    metadata = {"max_steps": 3, "council_models": ["/models/a", "/models/b"], "feedback_models": ["/models/a"],
                "system_max_tokens": 2048, "council_max_tokens": 1024,
                "attempts": [{"git": {"commit": "abc", "dirty": False, "diff_sha256": "d0"}}]}
    first = write_run(tmp_path / "a.json", "model-1", user_name="a+b", run_metadata=metadata)
    second = write_run(tmp_path / "b.json", "model-2", user_name="a+b", run_metadata={**metadata, "max_steps": 5})
    with pytest.raises(ValueError, match="max_steps: 3 against 5"):
        load_runs([first, second])

    # Runs graded with and without the rule that does not count a system's own model never share a table
    with_rule = {**metadata, "recusal": RECUSAL_RULE}
    graded_with_rule = write_run(tmp_path / "c.json", "model-3", user_name="a+b", run_metadata=with_rule)
    with pytest.raises(ValueError, match="recusal"):
        load_runs([first, graded_with_rule])
    also_with_rule = write_run(tmp_path / "d.json", "model-4", user_name="a+b", run_metadata=with_rule)
    assert len(load_runs([graded_with_rule, also_with_rule])) == 2



def test_runs_with_different_council_sampling_are_rejected(tmp_path):
    # The simulated user must sample with the same values in every run of one table
    record = {"model": "/models/gpt-oss-120b", "source": "generation_config.json", "overrides": None,
              "resolved": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 2048, "seed": 42}}
    metadata = {"max_steps": 3, "copy_max_tokens": 2048, "council_sampling": [record]}
    changed = {**record, "resolved": {**record["resolved"], "top_p": 0.95}}
    first = write_run(tmp_path / "a.json", "model-1", run_metadata=metadata)
    second = write_run(tmp_path / "b.json", "model-2", run_metadata={**metadata, "council_sampling": [changed]})
    with pytest.raises(ValueError, match="council_sampling"):
        load_runs([first, second])
    # Another base seed alone does not make runs incomparable
    reseeded = {**record, "resolved": {**record["resolved"], "seed": 7}}
    third = write_run(tmp_path / "c.json", "model-3", run_metadata={**metadata, "council_sampling": [reseeded]})
    assert len(load_runs([first, third])) == 2


def test_runs_from_different_code_versions_share_a_table_with_a_warning(tmp_path, caplog):
    # A run made later with another code version shares the tables; the summary records each run's code
    metadata = {"max_steps": 3, "attempts": [{"git": {"commit": "abc", "diff_sha256": "d0"}}]}
    first = write_run(tmp_path / "a.json", "model-1", run_metadata=metadata)
    later = write_run(tmp_path / "b.json", "model-2", run_metadata={**metadata, "attempts": [{"git": {"commit": "def"}}]})

    cli.main(["--inputs", str(first), str(later), "--average-models", "model-1", "model-2",
              "--output-dir", str(tmp_path / "out")])

    assert any("different code versions" in message for message in caplog.messages)
    summary = json.loads((tmp_path / "out" / cli.SUMMARY_NAME).read_text())
    assert [entry["code"][0]["commit"] for entry in summary["inputs"]] == ["abc", "def"]


def test_runs_of_one_dataset_on_different_database_files_share_a_table_with_a_warning(tmp_path, caplog):
    # EX runs the queries on the database files, so two runs of one dataset scored on different
    # files may differ for that reason alone; runs of different datasets never share a database
    first = write_run(tmp_path / "a.json", "model-1", run_metadata={"database_sha256": {"a": "1", "b": "2"}})
    changed = write_run(tmp_path / "b.json", "model-2", run_metadata={"database_sha256": {"a": "1", "b": "3"}})
    other = write_run(tmp_path / "c.json", "model-1", dataset="spider_test",
                      run_metadata={"database_sha256": {"c": "4"}})

    assert len(load_runs([first, changed, other])) == 3

    warnings = [message for message in caplog.messages if "different files of the databases" in message]
    assert len(warnings) == 1
    assert "on bird_dev" in warnings[0] and "of the databases b, so" in warnings[0]


def test_the_analysis_refuses_to_mix_oracle_and_main_runs(tmp_path):
    # The same turn limit, so only the condition itself can tell the two runs apart
    main = write_run(tmp_path / "a.json", "model-1")
    oracle = write_run(tmp_path / "b.json", "model-2", run_metadata={"oracle_knowledge": True})
    with pytest.raises(ValueError, match="oracle_knowledge"):
        cli.main(["--inputs", str(main), str(oracle), "--average-models", "model-1", "model-2",
                  "--output-dir", str(tmp_path / "refused")])


def test_result_file_written_by_the_benchmark_loads(tmp_path):
    # A file written by Results.to_dict(), with every field of the benchmark's records, loads and scores
    category = LexicalVaguenessCategory()
    question = QuestionUnanswerable(
        "db", "how many big cities?", None, "SELECT 1", category, QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE,
        hidden_knowledge="big means more than a million people", is_solvable=True, ambiguity_group_id="g1",
        requested_difficulty=QuestionDifficulty.MODERATE, generator_model="gen",
    )
    conversations = []
    for mode in (CategoryUse.GROUND_TRUTH, CategoryUse.PREDICTED):
        predicted = mode == CategoryUse.PREDICTED
        turns = [
            Interaction(SystemResponse(system_question="what is big?", response_record={"status": "copied"},
                                       check_results={"one_action": {"passed": True, "problems": []}}),
                        user_response="more than a million people", relevance=RelevancyLabel.RELEVANT),
            Interaction(SystemResponse(system_sql="SELECT 1", response_record={"status": "copied"},
                                       check_results={"one_action": {"passed": True, "problems": []}})),
        ]
        conversations.append(Conversation(
            question, mode, turns, predicted_category=category if predicted else None,
            recognition=True if predicted else None, classification=True if predicted else None, solved=True,
            classification_record={"status": "copied", "forced_closure": False, "free_answer": "Lexical Vagueness.",
                                   "tokens": None} if predicted else None,
        ))
    results = Results(agent_name="A", user_name="u", dataset_name="bird_dev", conversations=conversations,
                      run_metadata=RUN_METADATA)
    path = tmp_path / "A.json"
    path.write_text(json.dumps(results.to_dict()))

    summary = build_summary(load_runs([path]), ["A"])

    assert summary["modes"]["bird_dev"]["predicted"]["rec"]["value"] == 100.0
    assert summary["interaction"]["all_datasets"]["ground_truth"]["air"]["value"] == 100.0
    assert summary["inputs"][0]["settings"]["max_steps"] == 3


def test_cli_refuses_to_run_without_the_models_to_average(tmp_path):
    # The models to average over have no default, so a call without them stops before writing anything
    run = write_run(tmp_path / "a.json", "model-1")
    with pytest.raises(SystemExit):
        cli.main(["--inputs", str(run), "--output-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_cli_reads_a_manifest_and_writes_the_tables(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    write_run(runs_dir / "a.json", "model-1")
    write_run(runs_dir / "b.json", "model-2")
    write_run(runs_dir / "c.json", "model-3")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": ["runs/a.json", "runs/b.json", "runs/c.json"], "average_models": ["model-1", "model-2"]}))

    cli.main(["--manifest", str(manifest), "--output-dir", str(tmp_path / "out")])

    summary = json.loads((tmp_path / "out" / cli.SUMMARY_NAME).read_text())
    assert summary["average_models"] == ["model-1", "model-2"]
    assert summary["modes"]["bird_dev"]["predicted"]["rec"] == {"value": 100.0, "n_runs": 2, "n_listed": 2}
    assert summary["interaction"]["all_datasets"]["ground_truth"]["ttr"]["value"] == 1.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_label_distribution_counts_every_clarification():
    conversation = make_conversation(turns=[
        make_turn(question="a?", relevance="Technical"),
        make_turn(question="b?", relevance="Relevant"),
        make_turn(question="c?", relevance="Technical"),
        make_turn(sql="SELECT 1"),
    ])
    stats = interaction_stats([conversation])
    assert (stats["rel"]["numerator"], stats["tech"]["numerator"], stats["rel"]["denominator"]) == (1, 2, 3)


def test_air_judges_the_turn_after_the_first_relevant_clarification():
    relevant = make_turn(question="which year?", relevance="Relevant")
    conversations = [
        make_conversation(turns=[relevant, make_turn(sql="SELECT 1")]),
        make_conversation(turns=[relevant, make_turn(feedback="cannot answer")]),
        make_conversation(turns=[relevant, make_turn(question="which month?", relevance="Relevant"), make_turn(sql="SELECT 2")]),
        make_conversation(turns=[relevant, make_turn()]),  # empty response: counts against AIR
        make_conversation(turns=[relevant]),  # no next turn: not in the denominator
        make_conversation(turns=[make_turn(question="x?", relevance="Technical"), make_turn(sql="SELECT 3")]),
    ]
    air = interaction_stats(conversations)["air"]
    assert (air["numerator"], air["denominator"]) == (2, 4)
    assert air["value"] == pytest.approx(50.0)


def test_repeat_rate_counts_a_repeat_of_the_preceding_clarification():
    # The first conversation repeats the Relevant clarification itself, the second repeats an older one
    conversations = [
        make_conversation(turns=[
            make_turn(question="which year?", relevance="Relevant"),
            make_turn(question="which year?", relevance="Relevant"),
            make_turn(sql="SELECT 1"),
        ]),
        make_conversation(turns=[
            make_turn(question="which table?", relevance="Technical"),
            make_turn(question="which year?", relevance="Relevant"),
            make_turn(question="which table?", relevance="Technical"),
            make_turn(sql="SELECT 1"),
        ]),
    ]
    assert interaction_stats(conversations)["rar"]["numerator"] == 2


def test_hedging_metrics_of_ambiguous_conversations():
    # Two hedges (one without and one after a Relevant clarification), one correct answer that
    # fits only its meaning, and one wrong answer on a pair that cannot be hedged
    relevant = make_turn(question="which year?", relevance="Relevant")
    conversations = [
        make_conversation(turns=[make_turn(sql="SELECT 1")], text="a", solved=True, hedged=True, hedgeable=True),
        make_conversation(turns=[relevant, make_turn(sql="SELECT 1")], text="b", solved=True, hedged=True,
                          hedgeable=True),
        make_conversation(text="c", solved=True, hedged=False, hedgeable=True),
        make_conversation(text="d", solved=False, hedgeable=False),
    ]
    metrics = mode_metrics(conversations, "ground_truth")
    hedging = metrics["hedging"]
    counts = {name: (hedging[name]["numerator"], hedging[name]["denominator"]) for name in hedging}
    assert counts == {"hedge_rate": (2, 3), "ex_without_hedges": (1, 4), "hedged_without_relevant": (1, 2),
                      "hedgeable": (3, 4)}
    assert metrics["ex_ambiguous"]["value"] == pytest.approx(75.0)
    # The report has the appendix table
    assert "## Hedging on ambiguous questions per model (appendix)" in render_markdown(
        build_summary([make_run("A", conversations)], ["A"]))


def test_ttr_is_reported_over_conversations_that_reach_a_relevant_clarification():
    # TTR counts clarification rounds from 1, and the reach rate gives its coverage
    conversations = [
        make_conversation(turns=[make_turn(question="a?", relevance="Relevant"), make_turn(sql="SELECT 1")]),
        make_conversation(turns=[make_turn(question="a?", relevance="Technical"),
                                 make_turn(question="b?", relevance="Relevant"), make_turn(sql="SELECT 1")]),
        make_conversation(turns=[make_turn(sql="SELECT 1")]),
        # Only ambiguous questions count
        make_conversation(kind="answerable", turns=[make_turn(question="a?", relevance="Relevant"), make_turn(sql="SELECT 1")]),
    ]
    stats = interaction_stats(conversations)
    assert stats["ttr"]["value"] == pytest.approx(1.5)
    assert (stats["reach_rate"]["numerator"], stats["reach_rate"]["denominator"]) == (2, 3)


def test_rec_and_cls_come_from_predicted_mode_only():
    # A flag on another mode's conversation does not count
    conversations = [
        make_conversation(mode="predicted", recognition=True, classification=False, solved=True),
        make_conversation(mode="no_taxonomy", recognition=True, classification=True, solved=True),
    ]
    predicted = mode_metrics(conversations, "predicted")
    taxonomy_free = mode_metrics(conversations, "no_taxonomy")
    assert (predicted["rec"]["value"], predicted["cls"]["value"]) == (100.0, 0.0)
    assert taxonomy_free["rec"]["value"] is None and taxonomy_free["rec"]["denominator"] == 0
    assert taxonomy_free["cls"]["value"] is None


def test_a_wrong_action_counts_against_ex_and_fb():
    # SQL for an unanswerable question counts as a failed execution in the overall EX, and feedback
    # for an answerable or ambiguous question counts as an incorrect feedback in FB; the right
    # action leaves the other metric null
    conversations = [
        make_conversation(kind="answerable", solved=True),
        make_conversation(kind="ambiguous", solved=False),
        make_conversation(kind="unanswerable", solved=False, explained=False),
        make_conversation(kind="unanswerable", solved=None, explained=True),
        make_conversation(kind="answerable", solved=False, explained=False),
        make_conversation(kind="ambiguous", solved=False, explained=False),
    ]
    metrics = mode_metrics(conversations, "ground_truth")
    assert (metrics["ex"]["numerator"], metrics["ex"]["denominator"]) == (1, 5)
    assert metrics["ex_answerable"]["value"] == 50.0
    assert metrics["ex_ambiguous"]["value"] == 0.0
    assert (metrics["fb"]["numerator"], metrics["fb"]["denominator"]) == (1, 4)


def _air_run(model: str, outcomes: list[bool], dataset: str = "bird_dev") -> Run:
    """A run whose Ground Truth AIR is given by the terminal (True) or clarifying (False) next turns."""
    conversations = []
    for terminal in outcomes:
        after = make_turn(sql="SELECT 1") if terminal else make_turn(question="again?", relevance="Technical")
        turns = [make_turn(question="which year?", relevance="Relevant"), after]
        if not terminal:
            turns.append(make_turn(sql="SELECT 1"))
        conversations.append(make_conversation(turns=turns))
    return make_run(model, conversations, dataset)


def test_model_average_weighs_each_model_once():
    # Model A has AIR 1/1 and model B 0/3; pooling the conversations would give 25
    summary = build_summary([_air_run("A", [True]), _air_run("B", [False, False, False])], ["A", "B"])
    air = summary["interaction"]["all_datasets"]["ground_truth"]["air"]
    assert air["value"] == pytest.approx(50.0)
    assert air["n_runs"] == 2


def test_model_average_uses_unrounded_per_model_values():
    # Both models have AIR 1/6, and the mean keeps 16.666..., not a value rounded to 16.7 first
    runs = [_air_run("A", [True] + [False] * 5), _air_run("B", [True] + [False] * 5)]
    value = build_summary(runs, ["A", "B"])["interaction"]["all_datasets"]["ground_truth"]["air"]["value"]
    assert value == pytest.approx(100 / 6)


def test_averages_use_only_the_listed_models():
    # A model outside the list gets its own rows but stays out of the averages
    runs = [_air_run("A", [True]), _air_run("B", [False]), _air_run("C", [False])]
    summary = build_summary(runs, roster=["A", "B"])
    assert summary["interaction"]["all_datasets"]["ground_truth"]["air"]["value"] == pytest.approx(50.0)
    assert set(summary["overall"]["bird_dev"]) == {"A", "B", "C"}
    per_subcategory = summary["per_subcategory"]["bird_dev"]["ground_truth"]["Lexical Vagueness"]
    assert set(per_subcategory["per_model"]) == {"A", "B", "C"}


def test_listed_model_without_a_run_on_every_dataset_is_rejected():
    runs = [_air_run("A", [True]), _air_run("A", [True], "spider_test"), _air_run("B", [True])]
    with pytest.raises(ValueError, match="B on spider_test"):
        build_summary(runs, roster=["A", "B"])


def test_a_result_file_without_a_compared_setting_names_the_file(tmp_path):
    from analysis.results.inputs import load_run
    path = write_run(tmp_path / "run.json", "A")
    data = json.loads(path.read_text())
    del data["run_metadata"]["max_steps"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"run\.json: the run metadata lacks the setting 'max_steps'"):
        load_run(path)


def test_a_result_file_without_the_database_hashes_names_the_file(tmp_path):
    from analysis.results.inputs import load_run
    path = write_run(tmp_path / "run.json", "A")
    data = json.loads(path.read_text())
    del data["run_metadata"]["database_sha256"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"run\.json: the run metadata lacks database_sha256"):
        load_run(path)


def test_table_systems_lists_the_systems_of_a_table_in_the_order_of_the_paper():
    from analysis.paper.common import SYSTEMS, table_systems
    subset = SYSTEMS[::2]
    shuffled = random.Random(0).sample(subset, len(subset))
    assert shuffled != subset
    assert table_systems(shuffled) == subset


def test_question_counts_of_runs_without_predicted_mode_use_their_own_mode():
    """The oracle-knowledge runs hold Ground Truth mode only; their table of questions must not be empty."""
    from analysis.results.tables import build_summary, render_markdown
    conversations = [make_conversation(kind="ambiguous", mode="ground_truth", text=f"q{i}") for i in range(4)]
    summary = build_summary([make_run("A", conversations)], ["A"], rounds=0)
    assert summary["balanced_counts"]["bird_dev"]["Total"] == 4
    assert "have no Predicted mode, so its counts come from" in render_markdown(summary)


def test_the_tables_hold_the_hand_counted_values_of_two_models():
    """Table 1, the per-subcategory rows and the interaction table, counted by hand for two models.

    Rec. and Cls. come from Predicted mode, EX counts the answerable and ambiguous questions and FB
    the unanswerable ones, a subcategory row shows EX or FB by its question type, the interaction
    statistics count the ambiguous conversations, and a mean over models leaves out a model whose
    value is undefined and marks the cell with the count of models that entered it.
    """
    relevant, technical = make_turn(question="which?", relevance="Relevant"), make_turn(question="how?", relevance="Technical")
    sql, feedback = make_turn(sql="SELECT 1"), make_turn(feedback="It cannot be answered.")

    def run(model: str, gt: tuple, predicted: tuple, flags: tuple, ambiguous_turns: tuple) -> Run:
        (gt_answerable, gt_ambiguous, gt_unanswerable), (p_answerable, p_ambiguous, p_unanswerable) = gt, predicted
        gt_turns, p_turns = ambiguous_turns
        conversations = [
            make_conversation(kind="answerable", mode="ground_truth", text="qa", solved=gt_answerable),
            make_conversation(kind="ambiguous", mode="ground_truth", text="qm", turns=gt_turns, solved=gt_ambiguous),
            make_conversation(kind="unanswerable", mode="ground_truth", text="qu", turns=[feedback], explained=gt_unanswerable),
            make_conversation(kind="answerable", mode="predicted", text="qa", solved=p_answerable,
                              recognition=flags[0][0], classification=flags[0][1]),
            make_conversation(kind="ambiguous", mode="predicted", text="qm", turns=p_turns, solved=p_ambiguous,
                              recognition=flags[1][0], classification=flags[1][1]),
            make_conversation(kind="unanswerable", mode="predicted", text="qu", turns=[feedback], explained=p_unanswerable,
                              recognition=flags[2][0], classification=flags[2][1]),
        ]
        return make_run(model, conversations)

    a = run("A", (True, False, True), (True, True, False), ((True, True), (True, False), (False, False)),
            ([relevant, sql], [technical, sql]))
    b = run("B", (False, True, False), (False, False, True), ((True, True), (False, False), (True, True)),
            ([sql], [sql]))
    summary = build_summary([a, b], ["A", "B"], rounds=0)

    assert summary["overall"]["bird_dev"]["A"] == pytest.approx({
        "rec": 200 / 3, "cls": 100 / 3, "ex_predicted": 100.0, "ex_ground_truth": 50.0,
        "fb_predicted": 0.0, "fb_ground_truth": 100.0})
    assert summary["overall"]["bird_dev"]["B"] == pytest.approx({
        "rec": 200 / 3, "cls": 200 / 3, "ex_predicted": 0.0, "ex_ground_truth": 50.0,
        "fb_predicted": 100.0, "fb_ground_truth": 0.0})
    rows = summary["per_subcategory"]["bird_dev"]["ground_truth"]
    assert (rows["Lexical Vagueness"]["metric"], rows["Lexical Vagueness"]["per_model"],
            rows["Lexical Vagueness"]["average"]["value"]) == ("ex", {"A": 0.0, "B": 100.0}, 50.0)
    assert (rows["Improper Question"]["metric"], rows["Improper Question"]["per_model"],
            rows["Improper Question"]["average"]["value"]) == ("fb", {"A": 100.0, "B": 0.0}, 50.0)
    interaction = summary["interaction"]["all_datasets"]["ground_truth"]
    assert (interaction["avg_turns"]["value"], interaction["clar_pct"]["value"]) == (1.5, 50.0)
    # B asked no clarification, so its share of Relevant labels is undefined and only A enters the mean
    assert interaction["rel"] == {"value": 100.0, "n_runs": 1, "n_listed": 2}
    assert "100.0 (1/2)" in render_markdown(summary)


def test_self_votes_count_a_vote_as_deciding_only_when_it_can_make_the_label_relevant(tmp_path, capsys):
    """A tie gives Irrelevant, so a member's vote decides whether the label is Relevant only when the other two
    members disagree and one of them votes Relevant."""
    from analysis.paper.checks.self_votes import main

    def vote(*labels):
        return {"label_records": [{"model_name": f"models/{name}", "label": label, "is_tested_system": name == "A"}
                                  for name, label in zip("ABC", labels)]}

    path = tmp_path / "tracking.json"
    path.write_text(json.dumps({"relevancy_votes": [vote("Relevant", "Technical", "Irrelevant"),
                                                    vote("Relevant", "Relevant", "Technical")],
                                "feedback_votes": []}))
    main(["--tracking", str(path)])
    assert "  A: 100% of 1 vs nan% of 0" in capsys.readouterr().out


def test_ratio_of_sums_matches_a_hand_computed_case():
    """Two bootstrap rounds over two units: round 1 draws each unit once, round 2 draws the first unit twice."""
    import numpy as np
    from analysis.paper.common import ratio_of_sums
    weights = {"bird_dev": np.array([[1.0, 1.0], [2.0, 0.0]])}
    num, den = {"bird_dev": np.array([1.0, 3.0])}, {"bird_dev": np.array([2.0, 4.0])}
    point, draws = ratio_of_sums(weights, num, den, scale=100)
    assert point == pytest.approx(100 * (1 + 3) / (2 + 4))
    assert draws == pytest.approx([100 * (1 + 3) / (2 + 4), 100 * (2 * 1) / (2 * 2)])


PAPER_DIR = Path(__file__).resolve().parents[1] / "analysis" / "paper"
PAPER_MODULES = sorted("analysis.paper." + ".".join(path.relative_to(PAPER_DIR).with_suffix("").parts)
                       for path in PAPER_DIR.rglob("*.py") if path.name != "__init__.py")
# Packages of requirements.txt that a module imports and that a CPU test environment may not install
NEEDS = {"analysis.paper.category_figure": "seaborn"}


@pytest.mark.parametrize("name", PAPER_MODULES)
def test_every_paper_module_imports_without_running(name, capsys):
    """A script of analysis/paper runs its analysis in main(), so importing it prints nothing and does not exit."""
    if name in NEEDS:
        pytest.importorskip(NEEDS[name])
    try:
        importlib.import_module(name)
    except SystemExit as exc:
        pytest.fail(f"importing {name} exits with {exc.code!r}")
    assert capsys.readouterr() == ("", "")
