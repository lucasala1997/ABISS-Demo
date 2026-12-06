"""Pairs resolved for both users, and answers that take the other interpretation (Appendix J, "Pairs resolved for
both users.").

An ambiguous question has two interpretations, and each has its own conversation, simulated user and reference
SQL. A conversation is *right* when it ends in SQL that matches its own reference and not the other
interpretation's; a hedge, which matches both, is not right. It *takes the other interpretation* when its SQL
matches only the other interpretation's reference. A pair is *resolved* for one system and mode when both of its
conversations are right. The two interpretations of a pair share their question identifier up to the
interpretation's suffix (q_x_0 and q_x_1).

The script prints plain means over the systems:
1. in the floor's Ground Truth mode, per dataset: the share of resolved pairs and EX on ambiguous questions;
2. in the main part's Predicted mode, per subcategory of ambiguous questions: EX, the share of resolved pairs,
   and the share that two interpretations answered independently at the system's share of right conversations
   would resolve (that share squared). Each is given per dataset, so that each dataset's pairs meet that
   dataset's accuracy, and as the mean of the two datasets;
3. in the main part, per dataset and mode: the share of conversations that take the other interpretation,
   among those that obtained a Relevant reply to a clarification and among those without a clarification.

Usage, from the root of the code:
    python -m analysis.paper.pair_resolution --flat FLAT --output pair_resolution.json
FLAT is the folder that analysis.paper.flatten writes (conversations.jsonl.gz and questions.json.gz).
"""
import argparse
import json
from collections import defaultdict

from analysis.paper.common import (DATASETS, MODE_LABEL, MODES, SUBCATEGORIES, SYSTEM_NAMES, question_type,
                                   read_conversations, read_flat_questions, subcategory, table_systems)

DATASET_LABEL = {"bird_dev": "ABISS-BIRD", "spider_test": "ABISS-Spider"}
AFTER_RELEVANT, WITHOUT_CLARIFICATION = "after a Relevant reply", "without a clarification"


def ending(row: dict) -> str:
    """How a conversation on an ambiguous question ends: right, hedge, other (interpretation), wrong (SQL),
    feedback or none."""
    last = row["turns"][-1] if row["turns"] else {"sql": None, "fb": None}
    if last["sql"] is None:
        return "feedback" if last["fb"] is not None else "none"
    if row["solved"]:
        return "hedge" if row["other_meaning"] else "right"
    return "other" if row["other_meaning"] else "wrong"


def path(row: dict) -> str:
    """Whether the conversation obtained a Relevant reply to a clarification, asked without one, or never asked."""
    clarifications = [t for t in row["turns"] if t["q"] is not None]
    if any(t["label"] == "Relevant" for t in clarifications):
        return AFTER_RELEVANT
    return "asked, no Relevant reply" if clarifications else WITHOUT_CLARIFICATION


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def pair_endings(conversations: list[dict]) -> list[list[str]]:
    """The endings of the two conversations of each of the conversations' pairs."""
    by_pair = defaultdict(list)
    for c in conversations:
        by_pair[c["group"]].append(c["outcome"])
    assert all(len(outcomes) == 2 for outcomes in by_pair.values())
    return list(by_pair.values())


def resolved(conversations: list[dict]) -> float:
    """The share of the conversations' pairs whose two conversations are both right."""
    return mean(outcomes == ["right", "right"] for outcomes in pair_endings(conversations))


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def ambiguous_cells(flat) -> dict:
    """(part, dataset, mode, system, subcategory) -> the floor and main-part conversations on ambiguous questions, from
    the flat tables in the folder flat."""
    questions = read_flat_questions(flat)
    cells = defaultdict(list)
    for part in ("floor", "main"):
        for row in read_conversations(flat, part):
            question = questions[f"{row['dataset']}|{row['qid']}"]
            if question_type(question["category"]) == "ambiguous":
                system, sub = SYSTEM_NAMES[row["system"]], subcategory(question["category"])
                cells[(part, row["dataset"], row["mode"], system, sub)].append(
                    {"group": row["qid"].rsplit("_", 1)[0], "outcome": ending(row), "solved": bool(row["solved"]),
                     "path": path(row)})
    return cells


def selected(cells, part, datasets, mode, system, sub=None) -> list[dict]:
    """The conversations of one part, mode and system on the datasets, of one subcategory or of all."""
    return [c for key, cs in cells.items() if key[0] == part and key[1] in datasets and key[2] == mode
            and key[3] == system and sub in (None, key[4]) for c in cs]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args(argv)

    cells = ambiguous_cells(args.flat)
    systems = table_systems(key[3] for key in cells)
    subcategories = [s for s in SUBCATEGORIES if any(key[4] == s for key in cells)]

    out = {"systems": systems, "floor_ground_truth": {}, "predicted_by_subcategory": {}, "other_interpretation": {}}
    print(f"Plain means over {len(systems)} systems.")
    print("Floor, Ground Truth mode: resolved pairs and EX on ambiguous questions")
    for ds in DATASETS:
        runs = [selected(cells, "floor", [ds], "ground_truth", s) for s in systems]
        result = {"resolved": mean(resolved(cs) for cs in runs),
                  "ex": mean(mean(c["solved"] for c in cs) for cs in runs)}
        out["floor_ground_truth"][ds] = result
        print(f"  {DATASET_LABEL[ds]:13s} resolved {pct(result['resolved']):>6s}   EX {pct(result['ex']):>6s}")

    print("\nMain part, Predicted mode, per subcategory: EX, resolved pairs and the independence null, per dataset "
          "and their mean")
    measures = (("ex", "EX"), ("resolved", "resolved"), ("independence_null", "independence null"))
    for sub in subcategories:
        result = {measure: {} for measure, _ in measures}
        for ds in DATASETS:
            runs = [selected(cells, "main", [ds], "predicted", s, sub) for s in systems]
            result["ex"][ds] = mean(mean(c["solved"] for c in cs) for cs in runs)
            result["resolved"][ds] = mean(resolved(cs) for cs in runs)
            result["independence_null"][ds] = mean(mean(c["outcome"] == "right" for c in cs) ** 2 for cs in runs)
        for measure, _ in measures:
            result[measure]["mean"] = mean(result[measure][ds] for ds in DATASETS)
        out["predicted_by_subcategory"][sub] = result
        print(f"  {sub:46s}" + "   ".join(
            f" {label} " + "  ".join(f"{DATASET_LABEL[ds]} {pct(result[measure][ds])}" for ds in DATASETS)
            + f"  mean {pct(result[measure]['mean'])}" for measure, label in measures))

    print("\nMain part: share of conversations that take the other interpretation (mean over the systems that have "
          "such conversations)")
    for ds in DATASETS:
        out["other_interpretation"][ds] = {}
        for mode in MODES:
            shares = {}
            for kind in (AFTER_RELEVANT, WITHOUT_CLARIFICATION):
                runs = [[c for c in selected(cells, "main", [ds], mode, s) if c["path"] == kind] for s in systems]
                shares[kind] = mean(mean(c["outcome"] == "other" for c in cs) for cs in runs if cs)
                shares[kind + ", systems"] = sum(1 for cs in runs if cs)
            out["other_interpretation"][ds][mode] = shares
            print(f"  {DATASET_LABEL[ds]:13s} {MODE_LABEL[mode]:9s} {AFTER_RELEVANT} {pct(shares[AFTER_RELEVANT]):>6s}"
                  f" ({shares[AFTER_RELEVANT + ', systems']} systems)   {WITHOUT_CLARIFICATION} "
                  f"{pct(shares[WITHOUT_CLARIFICATION]):>6s} ({shares[WITHOUT_CLARIFICATION + ', systems']} systems)")
    cells_other = [shares for by_mode in out["other_interpretation"].values() for shares in by_mode.values()]
    print(f"  largest share {AFTER_RELEVANT}: {pct(max(s[AFTER_RELEVANT] for s in cells_other))}; "
          f"shares {WITHOUT_CLARIFICATION}: {pct(min(s[WITHOUT_CLARIFICATION] for s in cells_other))} to "
          f"{pct(max(s[WITHOUT_CLARIFICATION] for s in cells_other))}")
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
