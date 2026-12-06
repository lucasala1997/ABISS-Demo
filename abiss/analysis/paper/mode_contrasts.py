"""How many systems gain significantly from the Ground Truth mode (Section 6.3).

The main analysis's summary.json holds, per dataset, metric and system, the difference
between the Ground Truth mode and each other mode, with a paired bootstrap p-value and its
Holm correction over the systems of the summary. This script counts, for each dataset,
metric and contrast, the systems that the summary averages (its average_models) whose
difference is positive with a Holm-corrected p-value below 0.05, and those whose difference
is negative with one (Section 6.3 reports these counts for ambiguous EX, FB and answerable EX).

Usage, from the root of the code:
    python -m analysis.paper.mode_contrasts --summary ANALYSIS/summary.json
"""
import argparse
import json

ALPHA = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary", required=True, help="summary.json of the released analysis")
    args = parser.parse_args()
    summary = json.load(open(args.summary))
    for ds, by_metric in summary["intervals"]["mode_contrasts"].items():
        for metric, by_contrast in by_metric.items():
            for contrast, by_system in by_contrast.items():
                systems = {s: by_system[s] for s in summary["average_models"] if s in by_system}
                gains = sorted(s for s, v in systems.items()
                               if v["p_holm"] is not None and v["p_holm"] < ALPHA and v["difference"] > 0)
                losses = sorted(s for s, v in systems.items()
                                if v["p_holm"] is not None and v["p_holm"] < ALPHA and v["difference"] < 0)
                print(f"{ds:12s} {metric:14s} {contrast:32s} significant gains {len(gains)} of {len(systems)}, "
                      f"losses {len(losses)}")


if __name__ == "__main__":
    main()
