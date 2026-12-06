"""Questions kept by one Stage 6 witness, and whether being a witness helps a council system (Appendix I).

Stage 6 of the generation keeps a solvable question when at least one council model other
than the writer reaches its reference with the withheld information. A witness is such a
model. The reproduction count of a reference is the number of council models, the writer
included, whose Stage 6 query reached it (their Stage 6 vote is true).

The script prints:
1. the share of the kept solvable questions that a single witness kept, per dataset;
2. EX in the Ground Truth mode of the main part on ABISS-BIRD by reproduction count, for
   the three council systems and for the systems outside the council;
3. for each council system S: its EX on the questions whose reference it reached in Stage 6
   minus its EX on those that it missed (questions that S's model wrote left out), minus
   the same difference for the systems outside the council on the same split, with a
   95% interval from the released bootstrap scheme (analysis.results.intervals: units are
   questions without their meaning suffix, strata are subcategories), and the mean over S.

Steps 2 and 3 use the conversations of every system of the inputs. The paper calls this a
check made after the results.

Usage, from the root of the code:
    python -m analysis.paper.witness_check --flat FLAT --questions-dir QUESTIONS_DIR --tracking TRACKING_DIR \
        --output witness_check.json
FLAT is the folder that analysis.paper.flatten writes, QUESTIONS_DIR holds the generated question files {dataset}_three_models.json and
TRACKING_DIR the generation's council tracking files {dataset}_three_models_council_tracking.json.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from analysis.paper.common import question_type, read_conversations
from analysis.results.intervals import ROUNDS, SEED, percentile_interval, stratified_weights, unit_of

COUNCIL = ["gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]


def stage6_votes(tracking_path: str) -> dict:
    """question_id -> {model folder name: (reached the reference, wrote the question)}."""
    stages = json.load(open(tracking_path))["stages"]
    stage6 = next(s for s in stages if s["stage_name"] == "information_sufficiency")
    return {qv["question_id"]: {v["model_name"].rsplit("/", 1)[-1]: (bool(v["vote"]), v["wrote_question"])
                                for v in qv["votes"]}
            for qv in stage6["question_votes"]}


def scored_bird_ground_truth(conversations, final: dict) -> list[dict]:
    """The main-part conversations of the Ground Truth mode on ABISS-BIRD's solvable questions that have an EX flag;
    final holds ABISS-BIRD's question records by question_id."""
    return [c for c in conversations if c["part"] == "main" and c["dataset"] == "bird_dev" and c["mode"] == "ground_truth"
            and c["solved"] is not None and question_type(final[c["qid"]]["category"]) != "unanswerable"]


def ex_by_reproduction(convs: list[dict], final: dict, votes: dict, group_of) -> dict:
    """[solved, conversations] per (group of the conversation's system, question type, reproduction count)."""
    cells = defaultdict(lambda: [0, 0])
    for c in convs:
        reproduced = sum(1 for ok, _ in votes[c["qid"]].values() if ok)
        cell = cells[(group_of(c["system"]), question_type(final[c["qid"]]["category"]), reproduced)]
        cell[0] += bool(c["solved"])
        cell[1] += 1
    return cells


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    parser.add_argument("--questions-dir", required=True, help="folder of the generated question files")
    parser.add_argument("--tracking", required=True, help="folder of the generation's council tracking files")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args(argv)
    out = {}

    # 1. One-witness shares of the kept solvable questions.
    votes = {}
    for ds in ["bird_dev", "spider_test"]:
        votes[ds] = stage6_votes(f"{args.tracking}/{ds}_three_models_council_tracking.json")
        final = json.load(open(f"{args.questions_dir}/{ds}_three_models.json"))
        solvable = [r for r in final if question_type(r["category"]) != "unanswerable"]
        witnesses = [sum(1 for ok, wrote in votes[ds][r["question_id"]].values() if ok and not wrote) for r in solvable]
        out[f"{ds}_kept_solvable"] = len(solvable)
        out[f"{ds}_one_witness"] = witnesses.count(1)
        print(f"{ds}: one witness kept {witnesses.count(1)} of {len(solvable)} solvable questions "
              f"({100 * witnesses.count(1) / len(solvable):.1f}%)")

    # Conversations: ABISS-BIRD, main part, Ground Truth mode, solvable questions.
    final = {r["question_id"]: r for r in json.load(open(f"{args.questions_dir}/bird_dev_three_models.json"))}
    convs = scored_bird_ground_truth(read_conversations(args.flat, "main"), final)
    systems = sorted({c["system"] for c in convs})
    outside = [s for s in systems if s not in COUNCIL]
    assert outside, systems
    bird_votes = votes["bird_dev"]

    # 2. EX by reproduction count, council and outside systems.
    cells = ex_by_reproduction(convs, final, bird_votes, lambda system: "council" if system in COUNCIL else "outside")
    out["ex_by_reproduction"] = {"|".join(map(str, k)): [s, n, round(100 * s / n, 1)] for k, (s, n) in sorted(cells.items())}
    for k, v in out["ex_by_reproduction"].items():
        print(f"EX, {k}: {v[2]}% ({v[0]} of {v[1]})")

    # 3. Witness advantage net of difficulty, with the released bootstrap scheme.
    stratum = {}
    for q in {c["qid"] for c in convs}:
        cat = final[q]["category"]
        stratum.setdefault(unit_of(final[q]), (cat["name"], cat.get("subname")))
    units = sorted(stratum)
    index = {u: i for i, u in enumerate(units)}
    members = defaultdict(list)
    for u in units:
        members[stratum[u]].append(index[u])
    weights = stratified_weights(list(members.values()), len(units), ROUNDS, np.random.default_rng(SEED))
    split = defaultdict(lambda: [np.zeros(len(units)), np.zeros(len(units))])
    for c in convs:
        v = bird_votes[c["qid"]]
        u = index[unit_of(final[c["qid"]])]
        for s in COUNCIL:
            if v[s][1]:
                continue  # S's model wrote this question
            side = "reached" if v[s][0] else "missed"
            split[(s, side, c["system"])][0][u] += bool(c["solved"])
            split[(s, side, c["system"])][1][u] += 1

    def rate(s, side, system):
        num, den = split[(s, side, system)]
        return 100 * num.sum() / den.sum(), 100 * (weights @ num) / (weights @ den)

    def gap(s, system):
        a, a_drawn = rate(s, "reached", system)
        b, b_drawn = rate(s, "missed", system)
        return a - b, a_drawn - b_drawn

    out["witness_advantage_vs_outside"], points, draws = {}, [], []
    for s in COUNCIL:
        own, own_drawn = gap(s, s)
        base = [gap(s, x) for x in outside]
        diff = own - np.mean([b[0] for b in base])
        diff_drawn = own_drawn - np.mean([b[1] for b in base], axis=0)
        out["witness_advantage_vs_outside"][s] = {
            "own_gap": round(own, 1), "outside_gap": round(float(np.mean([b[0] for b in base])), 1),
            "advantage": round(float(diff), 1), "interval": [round(x, 1) for x in percentile_interval(diff_drawn)]}
        points.append(diff)
        draws.append(diff_drawn)
        print(f"{s}: own gap {own:.1f}, outside gap {np.mean([b[0] for b in base]):.1f}, advantage {diff:+.1f} "
              f"{out['witness_advantage_vs_outside'][s]['interval']}")
    out["mean_of_three_vs_outside"] = [round(float(np.mean(points)), 1),
                                       [round(x, 1) for x in percentile_interval(np.mean(draws, axis=0))]]
    print("mean over the three council systems:", out["mean_of_three_vs_outside"])
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
