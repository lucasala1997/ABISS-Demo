"""Conversations that ran the same prompt twice (Appendix I, "Repeated prompts.", and the answerable questions of
Appendix L).

The Predicted mode gives a system the category that its own classification chose, and the Ground Truth mode the
question's category. When the classification names the question's category and subcategory, the two modes give
the system the same prompt, so its two conversations on that question in the main part are two runs of one prompt.
Both runs of an open system use the same sampling seed, so their differences are a lower bound on those of an
independent rerun. A system that answers through an API takes no seed, so its pairs measure another quantity.
A conversation's score is EX on answerable and ambiguous questions and FB on unanswerable ones.

The script prints, for these pairs of conversations in the main part:
1. how many there are, and in how many the two scores differ, in each direction, pooled over the systems of
   common.OPEN_SYSTEMS;
2. per open system and dataset, the score of the Ground Truth run minus that of the Predicted run on its pairs, in
   points, and the largest such difference;
3. per system and dataset, how many of the answerable questions ran one prompt twice, and EX of each run on them.
The rows of the systems that answer through an API follow, apart from the pooled count and the largest difference.

Usage, from the root of the code:
    python -m analysis.paper.repeated_prompts --flat FLAT --output repeated_prompts.json
FLAT is the folder that analysis.paper.flatten writes (conversations.jsonl.gz and questions.json.gz).
"""
import argparse
import json
from collections import defaultdict

from analysis.paper.common import (DATASETS, OPEN_SYSTEMS, SYSTEM_NAMES, question_type, read_conversations,
                                   read_flat_questions, table_systems)

DATASET_LABEL = {"bird_dev": "ABISS-BIRD", "spider_test": "ABISS-Spider"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args()

    questions = read_flat_questions(args.flat)
    # (system, dataset, qid) -> mode -> the conversation's score, the question's type, and whether the category that
    # the conversation's classification chose is the question's own (in the Predicted mode: the prompts are the same)
    runs = defaultdict(dict)
    for row in read_conversations(args.flat, "main"):
        if row["mode"] in ("ground_truth", "predicted"):
            category = questions[f"{row['dataset']}|{row['qid']}"]["category"]
            score = row["explained"] if question_type(category) == "unanswerable" else row["solved"]
            predicted = row["predicted_category"]
            runs[(SYSTEM_NAMES[row["system"]], row["dataset"], row["qid"])][row["mode"]] = {
                "score": score, "type": question_type(category),
                "same_prompt": predicted is not None and (predicted["name"], predicted.get("subname"))
                == (category["name"], category.get("subname"))}

    pairs = defaultdict(list)  # (system, dataset) -> (type, Ground Truth score, Predicted score) of each pair
    answerable = defaultdict(int)  # (system, dataset) -> answerable questions
    for (system, ds, _), by_mode in runs.items():
        truth, predicted = by_mode["ground_truth"], by_mode["predicted"]
        answerable[(system, ds)] += truth["type"] == "answerable"
        if predicted["same_prompt"]:
            assert truth["score"] is not None and predicted["score"] is not None
            pairs[(system, ds)].append((truth["type"], bool(truth["score"]), bool(predicted["score"])))

    systems = table_systems(system for system, _ in pairs)
    every = [p for (system, _), ps in pairs.items() if system in OPEN_SYSTEMS for p in ps]
    truth_only = sum(t and not p for _, t, p in every)
    predicted_only = sum(p and not t for _, t, p in every)
    out = {"pairs": len(every), "differ": truth_only + predicted_only, "ground_truth_run_only": truth_only,
           "predicted_run_only": predicted_only, "by_system": {}}
    print(f"Main part: {len(every):,d} pairs of conversations that ran the same prompt; their scores differ in "
          f"{truth_only + predicted_only} ({100 * (truth_only + predicted_only) / len(every):.1f}%): "
          f"{truth_only} only the Ground Truth run scores, {predicted_only} only the Predicted run")

    for system in systems:
        for ds in DATASETS:
            ps = pairs[(system, ds)]
            on_answerable = [(t, p) for kind, t, p in ps if kind == "answerable"]
            out["by_system"][f"{system}|{ds}"] = {
                "pairs": len(ps), "difference": 100 * (sum(t for _, t, _ in ps) - sum(p for _, _, p in ps)) / len(ps),
                "answerable": answerable[(system, ds)], "answerable_pairs": len(on_answerable),
                "answerable_ex_ground_truth_run": 100 * sum(t for t, _ in on_answerable) / len(on_answerable),
                "answerable_ex_predicted_run": 100 * sum(p for _, p in on_answerable) / len(on_answerable)}
    open_systems = [s for s in systems if s in OPEN_SYSTEMS]
    api = [s for s in systems if s not in OPEN_SYSTEMS]
    largest = max(abs(out["by_system"][f"{s}|{ds}"]["difference"]) for s in open_systems for ds in DATASETS)
    out["largest_difference"] = largest

    def print_rows(group) -> None:
        for system in group:
            for ds in DATASETS:
                row = out["by_system"][f"{system}|{ds}"]
                print(f"  {system:18s} {DATASET_LABEL[ds]:13s} {row['pairs']:4d} pairs, difference "
                      f"{row['difference']:+.1f}; answerable: {row['answerable_pairs']} of {row['answerable']} "
                      f"questions, EX {row['answerable_ex_ground_truth_run']:.1f} (Ground Truth run) and "
                      f"{row['answerable_ex_predicted_run']:.1f} (Predicted run)")

    print("\nPer system and dataset: Ground Truth run minus Predicted run on the pairs (points); answerable questions")
    print_rows(open_systems)
    print(f"  largest difference between the two runs of a system on a dataset: {largest:.1f} points")
    if api:
        print("\nThe same for the systems that answer through an API, which take no sampling seed, apart from the "
              "pooled count and the largest difference")
        print_rows(api)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
