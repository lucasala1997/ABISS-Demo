"""The Qwen-only change in two steps (Appendix L, Table "Qwen-only change ... in two steps").

Three settings, each with GPT-OSS, Qwen3.5 and Nemotron on ABISS-BIRD:
    main       the three-model questions with the three-model simulated user (the main benchmark)
    cell       the Qwen-only questions with the three-model simulated user
    qwen_only  the Qwen-only questions with Qwen3.5 alone as the simulated user
For each metric (EX, FB) and mode (Ground Truth, Predicted), the data step is cell - main and the user step
qwen_only - cell. For each step, Qwen3.5's change minus each other council model's change, with a 95%
interval of the main analysis's paired bootstrap (analysis.results.intervals). The main benchmark and
the cell hold different questions, so they are drawn independently; the cell and the Qwen-only setting hold
the same questions, so they are drawn together. A step explains Qwen3.5's gain in a cell when both of its
intervals lie above zero; every other outcome is undecided.

Usage, from the root of the code:
    python -m analysis.paper.qwen_only.data_and_user_steps --main MAIN_BIRD_FILES(3) --cell CELL_FILES(3) \
        --qwen-only QWEN_ONLY_FILES(3) --output-dir OUT
"""
import argparse
import json

from analysis.paper.qwen_only.common import CELLS, OTHERS, QWEN, holds, load_setting, qwen_minus_others
from analysis.results.inputs import check_listed_once, check_output_dir
from analysis.results.intervals import ROUNDS, SEED, Bootstrap
from analysis.results.metrics import mode_metrics

# The bootstrap draws its question sets in name order: the main benchmark's first, as in the published analysis.
# The cell and the Qwen-only setting share one set, so that they are drawn together.
SETS = {"main": "main", "cell": "qwen_data", "qwen_only": "qwen_data"}
OUTPUT_NAMES = ["data_and_user_steps.json", "data_and_user_steps.md"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("main", "cell", "qwen-only"):
        parser.add_argument(f"--{name}", nargs=3, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    inputs = args.main + args.cell + args.qwen_only
    check_listed_once(inputs)
    out = check_output_dir(args.output_dir, OUTPUT_NAMES, inputs)

    settings = {}
    for setting, paths in (("main", args.main), ("cell", args.cell), ("qwen_only", args.qwen_only)):
        for model, run in load_setting(paths, SETS[setting]).items():
            # The cell and the Qwen-only setting share a dataset label, so the setting names the system
            run.system = f"{model}@{setting}"
            settings[(setting, model)] = run
    runs = list(settings.values())
    boot = Bootstrap(runs, rounds=args.rounds, seed=args.seed)

    def series(setting, model, mode, name):
        run = settings[(setting, model)]
        return boot.cell(run.dataset, run.system, mode, name), mode_metrics(run.conversations, mode)[name]["value"]

    result = {"rounds": args.rounds, "seed": args.seed,
              "inputs": {f"{s}|{m}": {"path": str(r.path), "sha256": r.sha256} for (s, m), r in settings.items()},
              "cells": {}}
    lines = ["# The Qwen-only change in two steps", "",
             "| Metric | Mode | Step | Qwen3.5's change | GPT-OSS's | Nemotron's | Qwen minus GPT-OSS [95%] | Qwen minus Nemotron [95%] | Explains the gain |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, mode in CELLS:
        for step, (before, after) in (("data", ("main", "cell")), ("user", ("cell", "qwen_only"))):
            change, drawn = {}, {}
            for m in [QWEN] + OTHERS:
                (b_draw, b_point), (a_draw, a_point) = series(before, m, mode, name), series(after, m, mode, name)
                change[m], drawn[m] = a_point - b_point, a_draw - b_draw
            comparisons = qwen_minus_others(change, drawn)
            explains = holds(comparisons)
            result["cells"][f"{name}|{mode}|{step}"] = {"changes": change, "qwen_minus_other": comparisons, "explains": explains}
            g, n = comparisons[OTHERS[0]], comparisons[OTHERS[1]]
            lines.append(f"| {name.upper()} | {mode} | {step} | {change[QWEN]:+.1f} | {change[OTHERS[0]]:+.1f} | {change[OTHERS[1]]:+.1f} | "
                         f"{g['difference']:+.1f} [{g['interval'][0]:+.1f}, {g['interval'][1]:+.1f}] | "
                         f"{n['difference']:+.1f} [{n['interval'][0]:+.1f}, {n['interval'][1]:+.1f}] | {'yes' if explains else 'undecided'} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_and_user_steps.json").write_text(json.dumps(result, indent=1))
    (out / "data_and_user_steps.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
