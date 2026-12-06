"""Systems that write SQL for unanswerable questions that their own classifier misreads (Appendix J).

For each system on the main part: the share of unanswerable questions that its own
classification phase (Predicted mode) calls answerable or ambiguous ("misread"), and the
share of those on which its Ground Truth conversation still ends in SQL ("override"),
although the Ground Truth mode names the question's unanswerable subcategory. The gap is
the accepted feedback on unanswerable questions, Ground Truth minus Predicted, both
datasets pooled; r is the correlation, over every system of the inputs, between
that gap and the share of misread questions that the label corrects.

With --exclude, the questions that an annotation judged answerable are left out: the
Missing Relationships sweep (a JSON list of records with "key" and "outcome", where
"answerable" marks a question to leave out). The paper reports the override with and
without them.

Usage, from the root of the code:
    python -m analysis.paper.label_overrule --flat FLAT [--exclude summary_mr_sweep.json]
FLAT is the folder that analysis.paper.flatten writes (conversations.jsonl.gz and questions.json.gz).
"""
import argparse
import collections
import json

import numpy as np

from analysis.paper.common import question_type, read_conversations, read_flat_questions


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    parser.add_argument("--exclude", help="annotation sweep; records with outcome 'answerable' are left out")
    args = parser.parse_args(argv)

    questions = read_flat_questions(args.flat)
    excluded = set()
    if args.exclude:
        excluded = {r["key"] for r in json.load(open(args.exclude)) if r["outcome"] == "answerable"}
    print("questions left out in the second pass:", len(excluded))

    rows = collections.defaultdict(dict)  # (system, dataset|qid) -> mode -> summary of the conversation
    for c in read_conversations(args.flat, "main"):
        key = c["dataset"] + "|" + c["qid"]
        if question_type(questions[key]["category"]) != "unanswerable":
            continue
        predicted = c.get("predicted_category")
        rows[(c["system"], key)][c["mode"]] = {
            "sql": c["predicted_sql"] is not None, "acc": bool(c["explained"]),
            "pred_type": question_type(predicted) if predicted else None}

    for label, drop in [("all questions", set()), ("without the left-out questions", excluded)]:
        print("==", label)
        xs, ys = [], []
        for system in sorted({s for s, _ in rows}):
            items = [(k, m) for (s, k), m in rows.items() if s == system and k not in drop]
            misread = [m for _, m in items if m["predicted"]["pred_type"] in ("answerable", "ambiguous")]
            override = np.mean([m["ground_truth"]["sql"] for m in misread])
            gap = 100 * (np.mean([m["ground_truth"]["acc"] for _, m in items])
                         - np.mean([m["predicted"]["acc"] for _, m in items]))
            share = len(misread) / len(items)
            xs.append(share * (1 - override))
            ys.append(gap)
            print(f"{system[:28]:28s} n={len(items)} misread={len(misread)} ({100 * share:.1f}%) "
                  f"override={100 * override:.1f}% gap={gap:.1f}")
        print("r =", round(float(np.corrcoef(xs, ys)[0, 1]), 3))


if __name__ == "__main__":
    main()
