"""The validation funnel of the generation (Section 4 and Table 3 of Appendix B).

For each step of the validation pipeline (the placeholder check, then Stages 1 to 10), the
script counts the questions that the step removes: the questions that it rejects plus the
partners of rejected ambiguous interpretations, because the two interpretations of an
ambiguous question are kept or removed together. It prints each step's removals as a share
of the questions that enter the step (Table 3, "Of entering") and of the questions that the
step checks (Table 3, "Of checked"; a step checks only some question types), the share of
the candidates that the whole cascade retains, and the share of Stage 2's removals that
are references returning no rows, interpretations returning the same result, or partners.

Percentages are exact fractions rounded half up to one decimal.

Usage, from the root of the code:
    python -m analysis.paper.stage_funnel --tracking TRACKING_DIR --output stage_funnel.json
TRACKING_DIR holds the generation's council tracking files {dataset}_three_models_council_tracking.json.
"""
import argparse
import collections
import json
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

# The paper's names of the validation stages; a stage that the map does not name keeps its own name
NAMES = {
    "placeholder_check": "placeholder check", "duplicate_removal": "1 duplicate removal",
    "sql_executability": "2 SQL executability", "category_conformance": "3 category conformance",
    "gt_satisfaction": "4 ground-truth satisfaction", "evidence_necessity": "5 evidence necessity",
    "information_sufficiency": "6 information sufficiency", "unsolvability_verification": "7 unsolvability verification",
    "feedback_quality_check": "8 feedback quality", "category_consistency": "9 category consistency",
    "style_conformance": "10 style conformance",
}


def pct(a: int, b: int) -> str | None:
    """a / b in percent, rounded half up to one decimal; None when b is zero (a share of nothing)."""
    if b == 0:
        return None
    f = Fraction(a, b) * 100
    return str((Decimal(f.numerator) / Decimal(f.denominator)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def shown(share: str | None) -> str:
    """A share as printed: with a percent sign, or n/a when it is undefined."""
    return "n/a" if share is None else f"{share}%"


def funnel(tracking_path: str) -> dict:
    stages = json.load(open(tracking_path))["stages"]
    written = len(stages[0]["validities"])  # every generated question enters the placeholder check
    entering, rows, stage2_reasons = written, [], None
    for stage in stages:
        events = collections.Counter(e["event"] for e in stage["events"])
        rejected = sum(1 for v in stage["validities"] if v is False)
        removed = rejected + events.get("group_partner_removed", 0)
        checked = len(stage["validities"])
        rows.append({"step": NAMES.get(stage["stage_name"], stage["stage_name"]), "entering": entering, "checked": checked, "removed": removed,
                     "share_of_entering": pct(removed, entering), "share_of_checked": pct(removed, checked)})
        if stage["stage_name"] == "sql_executability":
            no_rows = sum(1 for e in stage["events"] if e["event"] == "reference_sql_failed"
                          and e.get("detail", "").startswith("reference SQL returned no rows"))
            main = no_rows + events.get("interpretations_not_distinct", 0) + events.get("group_partner_removed", 0)
            stage2_reasons = {"no_rows": no_rows, "same_result": events.get("interpretations_not_distinct", 0),
                              "partners": events.get("group_partner_removed", 0), "removed": removed,
                              "share_of_removed": pct(main, removed)}
        entering -= removed
    return {"written": written, "retained": entering, "retained_share": pct(entering, written),
            "steps": rows, "stage2_main_reasons": stage2_reasons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tracking", required=True, help="folder of the generation's council tracking files")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args()
    result = {ds: funnel(f"{args.tracking}/{ds}_three_models_council_tracking.json")
              for ds in ["bird_dev", "spider_test"]}
    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=1)
    for ds, f in result.items():
        print(f"{ds}: {f['written']} written, {f['retained']} retained ({shown(f['retained_share'])})")
        for row in f["steps"]:
            print(f"  {row['step']:30s} removed {row['removed']:5d}  of entering {shown(row['share_of_entering']):>6}"
                  f"  of checked {shown(row['share_of_checked']):>6}")
        s2 = f["stage2_main_reasons"]
        print(f"  Stage 2: no rows {s2['no_rows']}, same result {s2['same_result']}, partners {s2['partners']}: "
              f"{shown(s2['share_of_removed'])} of its {s2['removed']} removals")


if __name__ == "__main__":
    main()
