"""The Qwen-only comparison (Appendix L, Table "Qwen-only comparison" and the checks after the result).

The test: for each council model M (GPT-OSS, Qwen3.5,
Nemotron), metric (EX, FB) and mode (Ground Truth, Predicted), change(M) is M's score in the Qwen-only
setting minus its score in the main benchmark, on ABISS-BIRD. The test reports change(Qwen3.5) - change(M)
for M = GPT-OSS and Nemotron, each with a 95% bootstrap interval, and holds for a metric and mode when both
intervals lie above zero. Any other outcome is undecided.

Scores are those of the main analysis (analysis.results.metrics), and the bootstrap is its paired one
(analysis.results.intervals): questions are drawn again inside each subcategory, the two meanings of a
pair together. The two settings hold different questions, so they are drawn independently; within a
setting the three systems are scored on the same draw. 10,000 rounds, seed 20261114.

The checks after the result, which were not part of the test, are printed below the table: the Ground
Truth EX intervals at the level that a Bonferroni correction for the test's eight intervals gives
(99.375%), EX on answerable questions in Ground Truth mode, the part of Qwen3.5's Ground Truth EX change
that comes from ambiguous questions, and the share of clarifications on ambiguous questions that the
simulated user labels Relevant in Ground Truth mode.

Usage, from the root of the code:
    python -m analysis.paper.qwen_only.qwen_only_test --main MAIN_BIRD_FILES(3) --qwen-only QWEN_ONLY_FILES(3) \
        --output-dir OUT
where MAIN_BIRD_FILES are the main benchmark's BIRD result files of the three council models and
QWEN_ONLY_FILES the Qwen-only benchmark's result files of the same models.
"""
import argparse
import json

from analysis.paper.qwen_only.common import CELLS, OTHERS, QWEN, holds, load_setting, qwen_minus_others
from analysis.results.inputs import check_listed_once, check_output_dir
from analysis.results.intervals import ROUNDS, SEED, Bootstrap, percentile_interval
from analysis.results.metrics import mode_metrics, question_type

# The bootstrap draws its sets in name order: the main benchmark first, as in the published analysis
MAIN, QWEN_ONLY = "main", "qwen_only"
# Bonferroni level for the test's eight intervals: 1 - 0.05 / 8
BONFERRONI_LEVEL = 100 * (1 - 0.05 / 8)
OUTPUT_NAMES = ["qwen_only_test.json", "qwen_only_test.md"]


def solved_share_by_type(conversations: list[dict], mode: str, kind: str) -> float:
    """Points of EX in a mode that the questions of one type contribute: their solved conversations over all
    conversations that EX counts in that mode, in percent."""
    counted = [c for c in conversations if c["category_use"] == mode and c["solved"] is not None]
    solved = [c for c in counted if c["solved"] and question_type(c["question"]) == kind]
    return 100 * len(solved) / len(counted)


def relevant_share(runs: list, mode: str) -> tuple[int, int]:
    """Clarifications on ambiguous questions in a mode, the only questions where a clarification can be
    Relevant, and how many of them the simulated user labelled Relevant."""
    total = relevant = 0
    for run in runs:
        for conversation in run.conversations:
            if conversation["category_use"] != mode or question_type(conversation["question"]) != "ambiguous":
                continue
            for interaction in conversation["interactions"]:
                if (interaction.get("system_response") or {}).get("system_question") is None:
                    continue
                total += 1
                relevant += interaction.get("relevance") == "Relevant"
    return relevant, total


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--main", nargs=3, required=True, help="The main benchmark's BIRD result files of the council models")
    parser.add_argument("--qwen-only", nargs=3, required=True, help="The Qwen-only benchmark's result files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    check_listed_once(args.main + args.qwen_only)
    out = check_output_dir(args.output_dir, OUTPUT_NAMES, args.main + args.qwen_only)

    main_runs, qwen_runs = load_setting(args.main, MAIN), load_setting(args.qwen_only, QWEN_ONLY)
    runs = list(main_runs.values()) + list(qwen_runs.values())
    boot = Bootstrap(runs, rounds=args.rounds, seed=args.seed)
    models = sorted({run.system for run in runs})
    point = {(run.dataset, run.system, mode, name): mode_metrics(run.conversations, mode)[name]["value"]
             for run in runs for name, mode in CELLS + [("ex_answerable", "ground_truth")]}
    result: dict = {"rounds": args.rounds, "seed": args.seed,
                    "inputs": {f"{run.dataset}|{run.system}": {"path": str(run.path), "sha256": run.sha256} for run in runs},
                    "cells": {}}
    lines = ["# The Qwen-only comparison", "",
             "| Metric | Mode | Model | Main | Qwen-only | Change | Qwen3.5's change minus this model's [95%] |",
             "|---|---|---|---|---|---|---|"]
    bonferroni: dict = {}
    for name, mode in CELLS:
        change = {m: point[(QWEN_ONLY, m, mode, name)] - point[(MAIN, m, mode, name)] for m in models}
        drawn = {m: boot.cell(QWEN_ONLY, m, mode, name) - boot.cell(MAIN, m, mode, name) for m in models}
        comparisons = qwen_minus_others(change, drawn)
        test_holds = holds(comparisons)
        result["cells"][f"{name}|{mode}"] = {
            "scores": {m: {"main": point[(MAIN, m, mode, name)], "qwen_only": point[(QWEN_ONLY, m, mode, name)],
                           "change": change[m]} for m in models},
            "qwen_minus_other": comparisons, "test_holds": test_holds}
        for m in models:
            cell = ""
            if m in comparisons:
                c = comparisons[m]
                cell = f"{c['difference']:+.1f} [{c['interval'][0]:+.1f}, {c['interval'][1]:+.1f}]"
            lines.append(f"| {name.upper()} | {mode} | {m} | {point[(MAIN, m, mode, name)]:.1f} | "
                         f"{point[(QWEN_ONLY, m, mode, name)]:.1f} | {change[m]:+.1f} | {cell} |")
        lines.append(f"| {name.upper()} | {mode} | test | | | | {'holds' if test_holds else 'undecided'} |")
        if (name, mode) == ("ex", "ground_truth"):
            for other in OTHERS:
                bonferroni[other] = percentile_interval(drawn[QWEN] - drawn[other], level=BONFERRONI_LEVEL)

    lines += ["", "## Checks after the result (not part of the test)", "",
              f"Ground Truth EX, Qwen3.5's change minus each other model's, at the Bonferroni level "
              f"{BONFERRONI_LEVEL:g}%: " + "; ".join(f"{other}: [{low:+.1f}, {high:+.1f}]"
                                                    for other, (low, high) in bonferroni.items()), ""]
    lines += ["EX on answerable questions, Ground Truth mode (main -> Qwen-only): " + "; ".join(
        f"{m}: {point[(MAIN, m, 'ground_truth', 'ex_answerable')]:.1f} -> "
        f"{point[(QWEN_ONLY, m, 'ground_truth', 'ex_answerable')]:.1f}" for m in models), ""]
    parts = {kind: solved_share_by_type(qwen_runs[QWEN].conversations, "ground_truth", kind)
             - solved_share_by_type(main_runs[QWEN].conversations, "ground_truth", kind) for kind in ("answerable", "ambiguous")}
    lines += [f"Qwen3.5's Ground Truth EX change of {sum(parts.values()):+.2f} points: answerable questions "
              f"{parts['answerable']:+.2f}, ambiguous questions {parts['ambiguous']:+.2f}", ""]
    for label, setting_runs in (("main benchmark, three-model user", main_runs), ("Qwen-only, Qwen3.5 as the user", qwen_runs)):
        relevant, total = relevant_share(list(setting_runs.values()), "ground_truth")
        lines.append(f"Clarifications on ambiguous questions labelled Relevant in Ground Truth mode, {label}: "
                     f"{relevant} of {total} "
                     f"({100 * relevant / total:.1f}%)")
    result["checks"] = {"bonferroni_level": BONFERRONI_LEVEL, "bonferroni_ex_ground_truth": bonferroni,
                        "ex_ground_truth_change_by_type": parts}
    out.mkdir(parents=True, exist_ok=True)
    (out / "qwen_only_test.json").write_text(json.dumps(result, indent=1))
    (out / "qwen_only_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
