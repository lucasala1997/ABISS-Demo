"""Command line: compute the paper tables from an explicit list of result files.

Examples (from the repository root):

    python -m analysis.results --inputs bird_A.json spider_A.json bird_B.json spider_B.json \
        --average-models A B --output-dir outputs/tables
    python -m analysis.results --manifest runs.json --output-dir outputs/tables

Result files from different code versions share the tables with a warning, and the summary
lists each run's code version. Result files of one dataset scored on different database
files share the tables with a warning too.

The models to average over have no default: pass
`--average-models`, or list them as `average_models` in the manifest.
"""
import argparse
import json
from pathlib import Path

from analysis.results.inputs import check_output_dir, load_runs, read_manifest
from analysis.results.intervals import ROUNDS, SEED
from analysis.results.tables import ROSTER_REQUIRED, build_summary, render_markdown


SUMMARY_NAME = "summary.json"
TABLES_NAME = "tables.md"
FIGURE_NAME = "per_subcategory.png"


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments, compute the tables and write them to the output folder."""
    parser = argparse.ArgumentParser(description="Compute the ABISS paper tables from explicit result files.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=str, nargs="+", help="Result files, one per system and dataset")
    source.add_argument("--manifest", type=str, help="JSON manifest with 'runs' and optional 'average_models'")
    parser.add_argument("--output-dir", type=str, required=True, help="Folder for the outputs")
    parser.add_argument("--average-models", type=str, nargs="+", default=None,
                        help="Models to average over (agent names). Required unless the manifest lists "
                             "'average_models'. It replaces the manifest's list")
    parser.add_argument("--figure", action="store_true", help="Also draw the per-subcategory figure (needs matplotlib)")
    parser.add_argument("--bootstrap-rounds", type=int, default=ROUNDS,
                        help=f"Rounds of the paired bootstrap of the intervals and bold marks (default "
                             f"{ROUNDS}); 0 leaves the intervals out")
    parser.add_argument("--bootstrap-seed", type=int, default=SEED,
                        help=f"Seed of the bootstrap (default {SEED}); the summary records it")
    args = parser.parse_args(argv)
    if args.bootstrap_rounds < 0:
        parser.error("--bootstrap-rounds must be 0 or more")

    if args.manifest:
        paths, roster = read_manifest(args.manifest)
    else:
        paths, roster = [Path(path) for path in args.inputs], None
    if args.average_models:
        roster = args.average_models
    # No default roster: the caller lists the models to average over.
    if roster is None:
        parser.error(ROSTER_REQUIRED)

    output_names = [SUMMARY_NAME, TABLES_NAME] + ([FIGURE_NAME] if args.figure else [])
    # Check the destination before the slow part, so a wrong path fails at once.
    output_dir = check_output_dir(args.output_dir, output_names, paths)
    runs = load_runs(paths)
    summary = build_summary(runs, roster, rounds=args.bootstrap_rounds, seed=args.bootstrap_seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / SUMMARY_NAME, "w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    (output_dir / TABLES_NAME).write_text(render_markdown(summary))
    if args.figure:
        from analysis.results.figures import plot_per_subcategory

        plot_per_subcategory(summary["per_subcategory"], output_dir / FIGURE_NAME)
    print(f"Wrote {', '.join(output_names)} to {output_dir}")


if __name__ == "__main__":
    main()
