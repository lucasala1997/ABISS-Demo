"""Do council systems score higher on the questions that their own model wrote? (Appendix I)

The council models also write the questions. For each council system S whose model wrote
questions (GPT-OSS, Qwen3.5, Nemotron):
    own(S)  = score of S on its own model's questions - score of S on the other writers' questions
    base(S) = the same difference for a baseline system, averaged over the baseline
    adv(S)  = own(S) - base(S)
The score is the per-conversation success of the per-subcategory score (EX on answerable
and ambiguous questions, FB on unanswerable ones), pooled over the four modes and both
datasets as a ratio of sums, over the conversations of every system of the inputs.
Baselines: the systems outside the council (the paper's numbers) and the other three large
systems (a robustness check). A family check compares Qwen3.8-Flash on Qwen3.5's questions
with the other systems outside the council.

The intervals use the paper's bootstrap draws (analysis.paper.common.bootstrap_draws, the draws of the released
analysis code, analysis.results.intervals: same units, strata, rounds and seed, datasets drawn in the order bird_dev,
spider_test). The script first checks that the draws reproduce the released intervals of Table 1, so that the
check uses the paper's bootstrap and no other. The paper reports this comparison as a check
made after the results.

Usage, from the root of the code:
    python -m analysis.paper.own_question_check --flat FLAT --questions-dir QUESTIONS_DIR \
        --summary ANALYSIS/summary.json --output own_question_check.json
FLAT is the folder that analysis.paper.flatten writes; QUESTIONS_DIR holds the generated question files
{dataset}_three_models.json, whose records name their writer in "generator_model"; ANALYSIS/summary.json is the
output of `python -m analysis.results` for the main part.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from analysis.paper.common import (DATASETS, bootstrap_draws, question_type, ratio_of_sums, read_conversations,
                                   read_question_files)
from analysis.results.intervals import percentile_interval

COUNCIL = ["gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]
Q38 = "Qwen3.8-Flash-Next-FP8"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--flat", required=True, help="folder with the tables that analysis.paper.flatten writes")
    parser.add_argument("--questions-dir", required=True, help="folder of the generated question files")
    parser.add_argument("--summary", required=True, help="summary.json of the released analysis")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args(argv)

    writer, qtype = {}, {}
    for key, r in read_question_files(args.questions_dir).items():
        ds, qid = key.split("|", 1)
        writer[(ds, qid)] = r["generator_model"]
        qtype[(ds, qid)] = question_type(r["category"])
    writers = sorted(set(writer.values()))
    assert set(COUNCIL) <= set(writers), writers

    convs = list(read_conversations(args.flat, "main"))
    systems = sorted({c["system"] for c in convs})
    outside = [s for s in systems if s not in COUNCIL]
    assert Q38 in outside, outside

    # The paper's draws: units are questions without their meaning suffix, strata are subcategories.
    columns, weights = bootstrap_draws(args.flat, args.questions_dir)

    # Check: the draws reproduce the released intervals of Table 1 (overall EX, both modes, every system and dataset).
    released = json.load(open(args.summary))
    worst = 0.0
    for ds in DATASETS:
        for system in systems:
            for mode, column in [("predicted", "ex_predicted"), ("ground_truth", "ex_ground_truth")]:
                num = np.zeros(weights[ds].shape[1])
                den = np.zeros(weights[ds].shape[1])
                for c in convs:
                    if c["dataset"] == ds and c["system"] == system and c["mode"] == mode and c["solved"] is not None:
                        u = columns[ds][c["qid"]]
                        num[u] += bool(c["solved"])
                        den[u] += 1
                low, high = percentile_interval(ratio_of_sums({ds: weights[ds]}, {ds: num}, {ds: den}, scale=100)[1])
                s_low, s_high = released["intervals"]["overall"][ds][column]["intervals"][system]
                worst = max(worst, abs(low - s_low), abs(high - s_high))
    assert worst < 1e-9, ("the draws differ from the released bootstrap", worst)

    # Success counts per (system, writer, own or other side), per unit, pooled over modes.
    cells = defaultdict(lambda: {ds: [np.zeros(weights[ds].shape[1]), np.zeros(weights[ds].shape[1])] for ds in DATASETS})
    for c in convs:
        ds = c["dataset"]
        key = (ds, c["qid"])
        flag = c["explained"] if qtype[key] == "unanswerable" else c["solved"]
        if flag is None:
            continue
        u = columns[ds][c["qid"]]
        for w in writers:
            cell = cells[(c["system"], w, "own" if writer[key] == w else "other")][ds]
            cell[0][u] += bool(flag)
            cell[1][u] += 1

    def rate(system, w, side):
        cell = cells[(system, w, side)]
        point, drawn = ratio_of_sums(weights, {ds: cell[ds][0] for ds in DATASETS}, {ds: cell[ds][1] for ds in DATASETS})
        return 100 * point, 100 * drawn

    def gap(system, w):
        a, a_drawn = rate(system, w, "own")
        b, b_drawn = rate(system, w, "other")
        return a - b, a_drawn - b_drawn

    def advantage(system, w, baseline):
        p, drawn = gap(system, w)
        base = np.mean([gap(x, w)[0] for x in baseline])
        base_drawn = np.mean([gap(x, w)[1] for x in baseline], axis=0)
        return p - base, drawn - base_drawn

    def summarize(point, drawn):
        low, high = percentile_interval(drawn)
        return {"difference": float(point), "interval": [low, high]}

    out = {"check_against_released_draws_max_abs_diff": worst}
    large = COUNCIL + [Q38]
    for name, baseline_of in [("non_council_baseline", lambda s: outside),
                              ("strong_peer_baseline", lambda s: [x for x in large if x != s])]:
        out[name], points, draws = {}, [], []
        for s in COUNCIL:
            p, drawn = advantage(s, s, baseline_of(s))
            out[name][s] = summarize(p, drawn)
            points.append(p)
            draws.append(drawn)
        out[name]["mean_of_three"] = summarize(np.mean(points), np.mean(draws, axis=0))
    p, drawn = advantage(Q38, "Qwen3.5-122B-A10B-FP8", [x for x in outside if x != Q38])
    out["qwen38_on_qwen35_questions"] = summarize(p, drawn)
    out["writer_shares"] = {w: sum(1 for v in writer.values() if v == w) for w in writers}
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)

    for name in ["non_council_baseline", "strong_peer_baseline"]:
        for s, v in out[name].items():
            print(name, s[:16], "%+.1f [%+.1f, %+.1f]" % (v["difference"], *v["interval"]))
    v = out["qwen38_on_qwen35_questions"]
    print("Qwen3.8-Flash on Qwen3.5's questions %+.1f [%+.1f, %+.1f]" % (v["difference"], *v["interval"]))
    print("draws match the released Table 1 intervals: largest difference", worst)


if __name__ == "__main__":
    main()
