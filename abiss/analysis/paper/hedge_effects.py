"""How much hedged answers add to EX on ambiguous questions (Appendix I).

A hedged answer returns the rows of both interpretations of an ambiguous question. From the
main analysis's summary.json, the script prints, per dataset and mode, the mean over the
systems that the summary averages (its average_models) of ambiguous EX with and without
hedged answers and their difference, the gain of the correct label (Ground Truth minus
Predicted mode) with and without hedges, and the share of hedged answers that come from
conversations without a Relevant reply, pooled over the runs of those systems.

Usage, from the root of the code:
    python -m analysis.paper.hedge_effects --summary ANALYSIS/summary.json
"""
import argparse
import json

MODES = ["ground_truth", "predicted", "no_category", "no_taxonomy"]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary", required=True, help="summary.json of the released analysis")
    args = parser.parse_args()
    summary = json.load(open(args.summary))
    hedged = without_relevant = 0
    for ds, by_system in summary["runs"].items():
        by_system = {system: by_system[system] for system in summary["average_models"]}
        with_h, without_h = {}, {}
        for mode in MODES:
            with_h[mode] = mean([r[mode]["ex_ambiguous"]["value"] for r in by_system.values()])
            without_h[mode] = mean([r[mode]["hedging"]["ex_without_hedges"]["value"] for r in by_system.values()])
            print(f"{ds:12s} {mode:13s} ambiguous EX {with_h[mode]:.1f}, without hedges {without_h[mode]:.1f}, "
                  f"hedges add {with_h[mode] - without_h[mode]:.1f} points")
            for r in by_system.values():
                hedged += r[mode]["hedging"]["hedged_without_relevant"]["denominator"]
                without_relevant += r[mode]["hedging"]["hedged_without_relevant"]["numerator"]
        gain = with_h["ground_truth"] - with_h["predicted"]
        gain_without = without_h["ground_truth"] - without_h["predicted"]
        print(f"{ds:12s} gain of the correct label (Ground Truth minus Predicted): {gain:.1f} with hedges, "
              f"{gain_without:.1f} without")
    print(f"hedged answers from conversations without a Relevant reply: {without_relevant} of {hedged} "
          f"({100 * without_relevant / hedged:.1f}%)")


if __name__ == "__main__":
    main()
