"""Does validation selection bias the own-question comparison?

Stage 6 keeps a solvable question only if a council model other than the writer reaches
its reference. So on the other writers' questions a council system S passed through a
filter that its own success can satisfy, while on its own questions it did not. This
script measures how different S's Stage-6 success is on own and other questions, how
strongly Stage-6 success predicts S's benchmark EX, and the own-question advantage among
questions where S succeeded at Stage 6 (the same validation outcome on both sides).

Run, from the root of the code: python -m analysis.paper.crosscuts.writer_selection --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
OUT is the folder where crosscuts.extract_validation_votes wrote validation_votes.json, which this script reads; it
writes nothing.
"""

import json
import os

import numpy as np

from ..common import COUNCIL, MODES, bootstrap_draws, parse_args, table_systems
from .common import fmt_ci, load, mean_draws, row_weights


def reached_and_known(votes):
    """The number of Stage-6 votes that reached the reference, and the number of votes."""
    return np.array([x is True for x in votes]).sum(), np.array([x is not None for x in votes]).sum()


def stage6_success(s6, writer, solvable):
    """The Stage-6 success of each council model on its own and on the other writers' questions."""
    print("# Stage-6 success (reached the reference with evidence and hidden knowledge) of each council model, evaluated solvable questions\n")
    for s in COUNCIL:
        own = solvable & (writer == s)
        oth = solvable & (writer != s)
        a, b = reached_and_known(s6[s][own])
        c, d = reached_and_known(s6[s][oth])
        print(f"{s}: own questions {a}/{b} = {100*a/b:.1f}%, other writers' questions {c}/{d} = {100*c/d:.1f}%")
    print()


def ex_by_stage6(s6, wide, writer, solvable):
    """The benchmark EX of each council system by its own Stage-6 outcome."""
    print("# Benchmark EX (GT mode and all modes) of each council system by its own Stage-6 outcome\n")
    for s in COUNCIL:
        for side, m0 in [("own", writer == s), ("other", writer != s)]:
            for outcome in [True, False]:
                m = solvable & m0 & np.array([x is outcome for x in s6[s]])
                if m.sum() == 0:
                    continue
                print(f"{s} {side} questions, Stage-6 {'reached' if outcome else 'missed'}: n={m.sum()}, "
                      f"GT EX {wide['ground_truth'][s].values[m].mean()*100:.1f}, all-mode EX {wide['all'][s].values[m].mean()*100:.1f}")
    print()


def matched_advantage(weights, s6, wide, writer, solvable, non_council):
    """The own-question advantage, unmatched and matched on Stage-6 success."""
    print(f"# Own-question advantage (rel to the {len(non_council)} non-council systems, all modes) on solvable questions, unmatched and matched on Stage-6 success\n")
    for s in COUNCIL:
        base = (wide["all"][s] - wide["all"][non_council].mean(axis=1)).values * 100
        reached = np.array([x is True for x in s6[s]])
        for label, scope in [("all solvable", solvable), ("S reached the reference at Stage 6", solvable & reached)]:
            a = scope & (writer == s)
            b = scope & (writer != s)
            dist = mean_draws(weights, base, a) - mean_draws(weights, base, b)
            print(f"{s}, {label}: own {a.sum()} / other {b.sum()}, advantage {fmt_ci(base[a].mean() - base[b].mean(), dist)}")
    print()


def own_unanswerable(votes, Q, wide, writer, solvable):
    """Unanswerable questions: the writer's own Stage-7 SQL accepted, and its FB there."""
    print("# Unanswerable: writer's own Stage-7 SQL accepted (its own question looked answerable to it), and its benchmark FB there\n")
    for s in COUNCIL:
        m_own = (~solvable) & (writer == s)
        acc = np.array([any(a["model"] == s and a["accepted"] for a in votes[f"{d}|{q}"].get("unsolvability_attempts", []))
                        for d, q in Q.index])
        k = m_own & acc
        print(f"{s}: own unanswerable {m_own.sum()}, own SQL accepted at Stage 7 in {k.sum()}; "
              f"FB there {wide['all'][s].values[k].mean()*100 if k.sum() else float('nan'):.1f} vs {wide['all'][s].values[m_own & ~acc].mean()*100:.1f} elsewhere")


def main(argv=None):
    args = parse_args(argv)
    df = load(args.flat, args.questions_dir)
    systems = table_systems(df["system"])
    non_council = [s for s in systems if s not in COUNCIL]  # the systems of the table outside the council
    Q = df.drop_duplicates(["dataset", "qid"]).set_index(["dataset", "qid"]).sort_index()
    wide = {m: df[df["mode"] == m].pivot_table(index=["dataset", "qid"], columns="system", values="score").reindex(Q.index)[systems]
            for m in MODES}
    wide["all"] = sum(wide[m] for m in MODES) / 4
    with open(os.path.join(args.output_dir, "validation_votes.json")) as fh:
        votes = json.load(fh)
    writer = Q["writer"].values
    weights = row_weights(bootstrap_draws(args.flat, args.questions_dir), Q.index)
    solvable = (Q["type"] != "unanswerable").values
    s6 = {s: np.array([(votes[f"{d}|{q}"].get("information_sufficiency", {}).get(s, {}) or {}).get("vote")
                       for d, q in Q.index], dtype=object) for s in COUNCIL}
    stage6_success(s6, writer, solvable)
    ex_by_stage6(s6, wide, writer, solvable)
    matched_advantage(weights, s6, wide, writer, solvable, non_council)
    own_unanswerable(votes, Q, wide, writer, solvable)


if __name__ == "__main__":
    main()
