"""Paired comparison of two systems over every score of Table 1 and Table 2 (Appendix J).

For two systems A and B on the main part, the script compares, on each dataset, Rec. and
Cls. (Predicted mode) and answerable EX, ambiguous EX and FB in each of the four modes:
14 comparisons per dataset, 28 in all. Each difference A - B gets a 95% interval and a
two-sided p-value from the paper's paired bootstrap (analysis.paper.common.bootstrap_draws, the draws of
analysis.results.intervals: units are questions without their meaning suffix, strata are subcategories, the same
draws for both systems), and Holm's correction runs over the 28 comparisons. Appendix J compares
Qwen2.5-Coder-32B with its base model Qwen2.5-32B this way.

Usage, from the root of the code:
    python -m analysis.paper.paired_comparison --flat FLAT --questions-dir QUESTIONS_DIR \
        --system-a Qwen2.5-Coder-32B-Instruct --system-b Qwen2.5-32B-Instruct
FLAT is the folder that analysis.paper.flatten writes and QUESTIONS_DIR holds the generated question files
{dataset}_three_models.json.
"""
import argparse
from collections import defaultdict

import numpy as np

from analysis.paper.common import (DATASETS, MODES, bootstrap_draws, question_type, ratio_of_sums, read_conversations,
                                   read_flat_questions)
from analysis.results.intervals import holm, percentile_interval, two_sided_p

ALPHA = 0.05


def cells_of(c: dict, qtype: str) -> list[tuple[str, bool]]:
    """The scores that one conversation counts in: (cell name, success)."""
    out = []
    mode = c["mode"]
    if mode == "predicted":
        if c["recognition"] is not None:
            out.append(("Rec.", bool(c["recognition"])))
        if c["classification"] is not None:
            out.append(("Cls.", bool(c["classification"])))
    if qtype in ("answerable", "ambiguous") and c["solved"] is not None:
        out.append((f"EX {qtype} {mode}", bool(c["solved"])))
    if c["explained"] is not None:
        out.append((f"FB {mode}", bool(c["explained"])))
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    parser.add_argument("--questions-dir", required=True, help="folder of the generated question files")
    parser.add_argument("--system-a", required=True)
    parser.add_argument("--system-b", required=True)
    args = parser.parse_args(argv)
    questions = read_flat_questions(args.flat)
    systems = [args.system_a, args.system_b]
    convs = [c for c in read_conversations(args.flat, "main") if c["system"] in systems]
    columns, weights = bootstrap_draws(args.flat, args.questions_dir)

    counts = defaultdict(lambda: None)  # (dataset, cell, system) -> [successes per unit, conversations per unit]
    for c in convs:
        ds = c["dataset"]
        qtype = question_type(questions[ds + "|" + c["qid"]]["category"])
        u = columns[ds][c["qid"]]
        for cell, ok in cells_of(c, qtype):
            key = (ds, cell, c["system"])
            if counts[key] is None:
                counts[key] = [np.zeros(weights[ds].shape[1]), np.zeros(weights[ds].shape[1])]
            counts[key][0][u] += ok
            counts[key][1][u] += 1

    names, points, draws = [], [], []
    for ds in DATASETS:
        cells = ["Rec.", "Cls."] + [f"{m} {mode}" for mode in MODES for m in ("EX answerable", "EX ambiguous", "FB")]
        for cell in cells:
            values = []
            for system in systems:
                num, den = counts[(ds, cell, system)]
                values.append(ratio_of_sums({ds: weights[ds]}, {ds: num}, {ds: den}, scale=100))
            names.append(f"{ds} {cell}")
            points.append(values[0][0] - values[1][0])
            draws.append(values[0][1] - values[1][1])
    p_values = [two_sided_p(d) for d in draws]
    adjusted = holm(p_values)
    significant = 0
    for name, point, drawn, p, p_holm in zip(names, points, draws, p_values, adjusted):
        low, high = percentile_interval(drawn)
        mark = "significant" if p_holm is not None and p_holm < ALPHA else ""
        significant += bool(mark)
        print(f"{name:40s} {point:+6.1f} [{low:+6.1f}, {high:+6.1f}]  p {p:.4f}  Holm {p_holm:.4f}  {mark}")
    print(f"{args.system_a} minus {args.system_b}: significant in {significant} of {len(names)} comparisons")


if __name__ == "__main__":
    main()
