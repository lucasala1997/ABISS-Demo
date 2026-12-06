"""The controls of the feedback grading (Appendix I): how often the graders accept feedback that does not
explain the question.

The generic control grades one fixed sentence that names no reason (`GENERIC_FEEDBACK` of
`analysis.feedback_negative_control`, which the output records as `generic_feedback`), once per
unanswerable question; the donor control grades each unanswerable question with another question's
feedback. Both are outputs of
`python -m analysis.feedback_negative_control` on the main benchmark run's result files, with its graders and databases.
This script prints their acceptance rates: per subcategory for the generic control, and overall for the
donor control.

Usage, from the root of the code:
    python -m analysis.paper.checks.controls --generic CONTROLS/generic_*.json --donor CONTROLS/donor_bird_dev.json CONTROLS/donor_spider_test.json
"""
import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--generic", nargs="+", required=True, help="Outputs of the generic control, one per dataset")
    parser.add_argument("--donor", nargs="+", required=True, help="Outputs of the donor control, one per dataset")
    args = parser.parse_args(argv)
    print("Generic sentence accepted, by subcategory of the unanswerable question:")
    for path in args.generic:
        summary = json.loads(Path(path).read_text())["summary"]
        print(f"  {Path(path).stem}: all {100 * summary['acceptance_rate']:.1f}% of {summary['questions']}")
        for label, entry in summary["by_category"].items():
            print(f"    {label}: {100 * entry['acceptance_rate']:.1f}% of {entry['questions']}")
    print("Another question's feedback accepted (donor control):")
    for path in args.donor:
        summary = json.loads(Path(path).read_text())["summary"]
        print(f"  {Path(path).stem}: {100 * summary['acceptance_rate']:.1f}% of {summary['pairs']:,} pairs")


if __name__ == "__main__":
    main()
