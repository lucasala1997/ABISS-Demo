"""A6. Answers without asking on ambiguous questions: are they guesses, and are the guesses
systematic (one reading of the question favoured) or close to a coin flip?

The two meanings of a pair share the question text, so a system that does not ask cannot know
which meaning the user holds. For an answer on meaning A, 'right' means it read the question as A,
and 'other' (other_meaning, not solved) means it read it as B. A hedge passes both.

Run, from the root of the code: python -m analysis.paper.interaction.a6_guesses --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections

import numpy as np

from ..common import (MODE_LABEL, MODES, SEED, bootstrap_draws, interval, parse_args, spearman, subcategory,
                      table_systems)
from .common import DATASETS, DS_LABEL, Boot, answer_reading, dump, fmt, load, reading_votes


def outcomes(noask, amb_floor, systems, res):
    """The outcome of SQL answers without a clarification, in the main part and in the floor, and per system."""
    print("## Outcome of SQL answers given without any clarification (main) and of floor SQL answers\n")
    print("| Source | Mode | n | right % | other meaning % | hedge % | neither % |")
    print("|---|---|---|---|---|---|---|")
    out = {}
    for name, pool in (("main, no clarification", noask), ("floor (no clarification allowed)", [r for r in amb_floor if r["final_action"] == "sql"])):
        for m in MODES:
            rs = [r for r in pool if r["mode"] == m]
            c = collections.Counter(answer_reading(r) for r in rs); n = len(rs)
            out[f"{name}|{m}"] = {"n": n, **{k: 100 * v / n for k, v in c.items()}}
            print(f"| {name} | {MODE_LABEL[m]} | {n} | {100*c['right']/n:.1f} | {100*c['other']/n:.1f} | {100*c['hedge']/n:.1f} | {100*c['neither']/n:.1f} |")
    res["outcomes"] = out

    # right vs other among the answers that commit to one reading, per system (main, no ask, all modes)
    print("\nPer system (main, no clarification, all modes): right % and other % of the answers; reading share = right / (right + other)\n")
    for s in systems:
        rs = [r for r in noask if r["system"] == s]; c = collections.Counter(answer_reading(r) for r in rs); n = len(rs)
        print(f"- {s}: n {n}, right {100*c['right']/n:.1f}, other {100*c['other']/n:.1f}, hedge {100*c['hedge']/n:.1f}, neither {100*c['neither']/n:.1f}; right/(right+other) {100*c['right']/max(1,c['right']+c['other']):.1f}")


def pair_consistency(noask, res):
    """Both meanings of a pair answered without asking by the same system in the same mode."""
    print("\n## Both meanings of a pair answered without asking by the same system in the same mode\n")
    pairs = collections.defaultdict(dict)
    for r in noask:
        pairs[(r["dataset"], r["system"], r["mode"], r["pair"])][r["qid"]] = answer_reading(r)
    both = [v for v in pairs.values() if len(v) == 2]
    c = collections.Counter(tuple(sorted(v.values())) for v in both)
    nb = len(both)
    print(f"{nb} system-mode pairs with both meanings answered without asking. Outcome combinations:\n")
    for k, v in c.most_common():
        print(f"- {' + '.join(k)}: {v} ({100*v/nb:.1f}%)")
    consistent = c[("other", "right")]; inconsistent = c[("right", "right")] + c[("other", "other")]
    print(f"\nSame reading on both meanings (right + other): {consistent} ({100*consistent/nb:.1f}%); different readings (right + right or other + other, without hedges): {inconsistent} ({100*inconsistent/nb:.1f}%).")
    res["pair_consistency"] = {"n": nb, "combos": {" + ".join(k): v for k, v in c.items()}}


def default_reading(noask, amb_floor, systems, res):
    """Whether one reading of a pair is favoured, from the votes of answers without a clarification."""
    print("\n## Is one reading favoured? Votes per pair across systems and modes\n")
    print("Each SQL answer without clarification that is right or in the other meaning (not a hedge) votes for one reading of the pair's question. Floor and main no-ask answers pooled.\n")
    pool = noask + [r for r in amb_floor if r["final_action"] == "sql"]
    votes = reading_votes(pool)  # (ds, pair) -> [votes for meaning _0, votes for meaning _1]
    sys_votes = reading_votes(pool, key=lambda r: (r["dataset"], r["pair"], r["system"]))
    tot0 = sum(v[0] for v in votes.values()); tot1 = sum(v[1] for v in votes.values())
    print(f"- all votes: meaning _0 {tot0}, meaning _1 {tot1} ({100*tot0/(tot0+tot1):.1f}% for _0, the first meaning written by the generator)")
    for ds in DATASETS:
        a = sum(v[0] for k, v in votes.items() if k[0] == ds); b = sum(v[1] for k, v in votes.items() if k[0] == ds)
        print(f"- {DS_LABEL[ds]}: _0 {a}, _1 {b} ({100*a/(a+b):.1f}% for _0)")
    # per pair majority strength vs binomial null
    rng = np.random.default_rng(SEED)
    ns = np.array([sum(v) for v in votes.values() if sum(v) >= 10]); ks = np.array([v[0] for v in votes.values() if sum(v) >= 10])
    strength = np.abs(ks / ns - 0.5)
    null = np.abs(rng.binomial(ns[None, :], 0.5, size=(2000, len(ns))) / ns[None, :] - 0.5).mean(axis=1)
    print(f"- {len(ns)} pairs with ≥ 10 votes (median {int(np.median(ns))} votes). Mean |share for _0 − 0.5| = {strength.mean():.3f}; "
          f"under a fair coin per answer it would be {null.mean():.3f} (95% {np.percentile(null, 2.5):.3f}–{np.percentile(null, 97.5):.3f}).")
    share_major = np.maximum(ks, ns - ks) / ns
    print(f"- share of votes for the majority reading of each pair: median {np.median(share_major)*100:.1f}%, "
          f"pairs where the majority reading takes ≥ 80% of votes: {100*np.mean(share_major >= 0.8):.1f}%, ≥ 90%: {100*np.mean(share_major >= 0.9):.1f}%")
    res["default_reading"] = {"pairs": int(len(ns)), "mean_strength": float(strength.mean()), "null_strength": float(null.mean()),
                              "median_major_share": float(np.median(share_major)), "share_ge80": float(np.mean(share_major >= 0.8)),
                              "share_ge90": float(np.mean(share_major >= 0.9)), "votes_meaning0": tot0, "votes_meaning1": tot1}
    # agreement between systems: per pair, the systems' own majority readings
    agree = []
    for (ds, pair), v in votes.items():
        maj = []
        for s in systems:
            sv = sys_votes.get((ds, pair, s))
            if sv and sum(sv) >= 3 and sv[0] != sv[1]:
                maj.append(0 if sv[0] > sv[1] else 1)
        if len(maj) >= 5:
            m0 = maj.count(0); agree.append(max(m0, len(maj) - m0) / len(maj))
    print(f"- systems agree on the reading: over {len(agree)} pairs with ≥ 5 systems that lean one way, the share of systems that lean to the pair's common reading is {100*np.mean(agree):.1f}% on average (50–60% would mean no shared default)")
    res["system_agreement"] = float(np.mean(agree))
    return votes


def noask_and_default(bt, amb_main, amb_floor, res):
    """Whether systems skip the question where the floor favours one reading."""
    print("\n## Do systems skip the question where one reading dominates?\n")
    print("Default-reading strength from floor votes only (independent of the main conversations).\n")
    fvotes = reading_votes(amb_floor)
    pair_noask = collections.defaultdict(lambda: [0, 0])
    for r in amb_main:
        pair_noask[(r["dataset"], r["pair"])][0] += (not r["asked"]); pair_noask[(r["dataset"], r["pair"])][1] += 1
    keys = [k for k, v in fvotes.items() if sum(v) >= 10]
    x = np.array([abs(fvotes[k][0] / sum(fvotes[k]) - 0.5) for k in keys]); y = np.array([pair_noask[k][0] / pair_noask[k][1] for k in keys])
    rho = spearman(x, y)
    # The paper's draws: in each round a pair (one unit) enters as often as its unit is drawn
    drawn = np.column_stack([bt.W[ds][:, bt.unit[ds][pair + "_0"]] for ds, pair in keys]).astype(int)
    bs = np.array([spearman(x[i], y[i]) for i in (np.repeat(np.arange(len(keys)), w) for w in drawn)])
    lo_rho, hi_rho = interval(bs)
    print(f"- Spearman correlation (ties averaged) between a pair's default-reading strength in the floor and its no-ask rate in main (all systems and modes): {rho:.2f} [{lo_rho:.2f}, {hi_rho:.2f}] over {len(keys)} pairs with ≥ 10 floor votes")
    share_major_f = np.array([max(fvotes[k]) / sum(fvotes[k]) for k in keys])
    for lo_, hi_ in ((0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
        sel = (share_major_f >= lo_) & (share_major_f < hi_)
        print(f"- pairs whose floor majority reading takes {int(lo_*100)}–{min(100,int(hi_*100))}% of votes: {int(sel.sum())} pairs, no-ask rate in main {100*y[sel].mean():.1f}%")
    res["noask_vs_default"] = {"rho": float(rho), "ci": [lo_rho, hi_rho], "pairs": len(keys)}


def by_subcategory(questions, amb_main, noask, votes):
    """Answers without asking by subcategory."""
    print("\n## Answers without asking by subcategory (main, all modes)\n")
    print("| Subcategory | no-ask SQL answers | right % | other % | hedge % | neither % | majority-reading share of votes (median over pairs) |")
    print("|---|---|---|---|---|---|---|")
    for sc in sorted({r["subcat"] for r in amb_main}):
        rs = [r for r in noask if r["subcat"] == sc]; c = collections.Counter(answer_reading(r) for r in rs); n = len(rs)
        ks_ = [k for k, v in votes.items() if sum(v) >= 10 and subcategory(questions[k[0] + "|" + k[1] + "_0"]["category"]) == sc]
        med = np.median([max(votes[k]) / sum(votes[k]) for k in ks_]) * 100 if ks_ else float("nan")
        print(f"| {sc} | {n} | {100*c['right']/max(1,n):.1f} | {100*c['other']/max(1,n):.1f} | {100*c['hedge']/max(1,n):.1f} | {100*c['neither']/max(1,n):.1f} | {fmt(med)} |")


def main(argv=None):
    args = parse_args(argv)
    recs, questions = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    amb_main = [r for r in recs if r["part"] == "main" and r["type"] == "ambiguous"]
    amb_floor = [r for r in recs if r["part"] == "floor" and r["type"] == "ambiguous"]
    noask = [r for r in amb_main if not r["asked"] and r["final_action"] == "sql"]
    res = {}
    print("# A6. Answers without asking on ambiguous questions\n")
    outcomes(noask, amb_floor, systems, res)
    pair_consistency(noask, res)
    votes = default_reading(noask, amb_floor, systems, res)
    noask_and_default(bt, amb_main, amb_floor, res)
    by_subcategory(questions, amb_main, noask, votes)
    dump(args.output_dir, "a6.json", res)


if __name__ == "__main__":
    main()
