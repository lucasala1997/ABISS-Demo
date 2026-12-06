"""Statistics of the generated datasets and of the evaluated sets (Sections 4 and 6.1, Appendix D).

For each dataset: the numbers of questions and of units (an ambiguous pair counts once),
the shares of the three question types, the questions per subcategory, how many
(subcategory, database, style, difficulty) cells hold a question, the questions per
database, each writer model's share of the questions (validated and evaluated sets), the
share of the candidates requested at each difficulty level that pass validation, and the
difficulty measured from the reference SQL against the requested one.

The evaluated sets are drawn with the benchmark's own code (references that read the
current date or time left out, then balance_questions), so they are the 988 and 1,066
questions of the paper. Percentages are exact fractions rounded half up to one decimal.

Usage, from the root of the code:
    python -m analysis.paper.dataset_stats --questions-dir QUESTIONS_DIR --output dataset_stats.json
QUESTIONS_DIR holds the generated question files {dataset}_three_models.json.
"""
import argparse
import collections
import json
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

from analysis.paper.common import question_type
from benchmarks.run_setup import leave_out_clock_references
from dataset_dataclasses.question import question_from_dict
from utils.balancing import balance_questions, category_key_from_dataclass

LEVELS = {"simple": 0, "moderate": 1, "complex": 2, "highly_complex": 3}
# Each dataset's generation wrote 7,920 questions, a quarter of them at each requested difficulty level.
CANDIDATES_PER_LEVEL = 1980


def pct(a: int, b: int) -> str:
    f = Fraction(a, b) * 100
    return str((Decimal(f.numerator) / Decimal(f.denominator)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def subcategory(category: dict) -> str:
    return category["name"] + ((" " + category["subname"]) if category["subname"] else "")


def evaluated_ids(records: list[dict]) -> set[str]:
    kept, _ = leave_out_clock_references([question_from_dict(r) for r in records])
    return {q.question_id for q in balance_questions(kept, category_key_from_dataclass)}


def stats(records: list[dict]) -> dict:
    ids = evaluated_ids(records)
    units = {}
    for r in records:
        units.setdefault(r.get("ambiguity_group_id") or r["question_id"], r)
    v = {"questions": len(records), "units": len(units)}
    by_type = collections.Counter(question_type(r["category"]) for r in records)
    by_type_units = collections.Counter(question_type(r["category"]) for r in units.values())
    v["type_share_questions"] = {k: pct(by_type[k], len(records)) for k in ["ambiguous", "unanswerable", "answerable"]}
    v["type_share_units"] = {k: pct(by_type_units[k], len(units)) for k in ["unanswerable", "ambiguous", "answerable"]}
    v["per_subcategory_questions"] = dict(sorted(collections.Counter(subcategory(r["category"]) for r in records).items()))
    v["cells_filled"] = len({(subcategory(r["category"]), r["db_id"], r["question_style"], r["requested_difficulty"])
                             for r in units.values()})
    values = {}
    for axis in ["db_id", "question_style", "requested_difficulty"]:
        per = collections.defaultdict(set)
        for r in units.values():
            per[subcategory(r["category"])].add(r[axis])
        values[axis] = sorted({len(s) for s in per.values()})
    v["values_per_subcategory"] = values
    per_db = collections.Counter(r["db_id"] for r in records)
    v["per_db_min_max"] = [min(per_db.values()), max(per_db.values())]
    writers = collections.Counter(r["generator_model"].split("-")[0] for r in records)
    v["writer_share_questions"] = {k: pct(writers[k], len(records)) for k in ["gpt", "Qwen3.5", "NVIDIA"]}
    evaluated = [r for r in records if r["question_id"] in ids]
    v["evaluated_questions"] = len(evaluated)
    writers_ev = collections.Counter(r["generator_model"].split("-")[0] for r in evaluated)
    v["writer_share_evaluated"] = {k: pct(writers_ev[k], len(evaluated)) for k in ["gpt", "Qwen3.5", "NVIDIA"]}
    kept = collections.Counter(r["requested_difficulty"] for r in records)
    v["retained_per_requested_level"] = {k: pct(kept[k], CANDIDATES_PER_LEVEL) for k in LEVELS}
    for name, rs in [("validated", records), ("evaluated", evaluated)]:
        solvable = [r for r in rs if r["category"]["solvable"]]
        measured = collections.Counter(r["question_difficulty"] for r in solvable)
        order = collections.Counter(
            (LEVELS[r["question_difficulty"]] > LEVELS[r["requested_difficulty"]])
            - (LEVELS[r["question_difficulty"]] < LEVELS[r["requested_difficulty"]]) for r in solvable)
        v[f"measured_{name}"] = {k: pct(measured[k], len(solvable)) for k in LEVELS}
        v[f"measured_vs_requested_{name}"] = {"equal": pct(order[0], len(solvable)), "lower": pct(order[-1], len(solvable)),
                                              "higher": pct(order[1], len(solvable))}
    return v


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions-dir", required=True, help="folder of the generated question files")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args()
    result = {ds: stats(json.load(open(f"{args.questions_dir}/{ds}_three_models.json")))
              for ds in ["bird_dev", "spider_test"]}
    result["total_questions"] = result["bird_dev"]["questions"] + result["spider_test"]["questions"]
    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
