"""EX on ambiguous questions in the floor, the dialogue and the oracle (Section 6.4).

The benchmark has three parts: the main benchmark (the dialogue), the floor, where the system must
answer at once without a clarification, and the oracle, where each ambiguous question
starts with a completed clarification that states the user's interpretation. For each
part, dataset and mode, the script prints EX on ambiguous questions as a plain mean over
the systems of each system's share of correct answers, as the paper's tables average runs.
The mean covers every system of the inputs.

Usage, from the root of the code:
    python -m analysis.paper.floor_dialogue_oracle --flat FLAT
FLAT is the folder that analysis.paper.flatten writes (conversations.jsonl.gz and questions.json.gz).
"""
import argparse
import collections

from analysis.paper.common import DATASETS, MODES, question_type, read_conversations, read_flat_questions


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    args = parser.parse_args(argv)
    questions = read_flat_questions(args.flat)
    counts = collections.defaultdict(lambda: [0, 0])  # (part, dataset, mode, system) -> [correct, scored]
    for c in read_conversations(args.flat):
        if question_type(questions[c["dataset"] + "|" + c["qid"]]["category"]) != "ambiguous" or c["solved"] is None:
            continue  # ambiguous questions with a scored answer only
        cell = counts[(c["part"], c["dataset"], c["mode"], c["system"])]
        cell[0] += bool(c["solved"])
        cell[1] += 1
    for part in ["floor", "main", "oracle"]:
        for ds in DATASETS:
            for mode in MODES:
                runs = [100 * a / n for (p, d, m, _), (a, n) in counts.items() if (p, d, m) == (part, ds, mode)]
                if runs:
                    print(f"{part:6s} {ds:12s} {mode:13s} ambiguous EX {sum(runs) / len(runs):.1f} "
                          f"(mean over {len(runs)} systems)")


if __name__ == "__main__":
    main()
