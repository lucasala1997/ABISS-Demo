"""A4. Turn structure on ambiguous questions (main part): number of clarifications, the
three-clarification limit and its final turn, asking again after a Relevant reply,
and repeated questions.

Run, from the root of the code: python -m analysis.paper.interaction.a4_turns --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections
import difflib

import numpy as np

from ..common import MODE_LABEL, MODES, bootstrap_draws, interval, parse_args, table_systems
from .common import Boot, dump, fmt, load, norm_q, paired


def sim(a, b):
    return difflib.SequenceMatcher(None, norm_q(a), norm_q(b)).ratio()


def clarification_counts(amb, systems, res):
    """The number of clarifications per conversation, per mode and per system."""
    print("## Number of clarifications per conversation (% of conversations)\n")
    print("| Mode | 0 | 1 | 2 | 3 (limit) | n |")
    print("|---|---|---|---|---|---|")
    dist = {}
    for m in MODES:
        rs = [r for r in amb if r["mode"] == m]
        c = collections.Counter(r["n_clar"] for r in rs)
        dist[m] = {k: 100 * c[k] / len(rs) for k in range(4)}
        print(f"| {MODE_LABEL[m]} | " + " | ".join(f"{100*c[k]/len(rs):.1f}" for k in range(4)) + f" | {len(rs)} |")
    res["n_clar_dist"] = dist

    print("\nPer system, all modes pooled (% of conversations):\n")
    print("| System | 0 | 1 | 2 | 3 (limit) | mean clarifications when asking |")
    print("|---|---|---|---|---|---|")
    for s in systems:
        rs = [r for r in amb if r["system"] == s]
        c = collections.Counter(r["n_clar"] for r in rs)
        asking = [r["n_clar"] for r in rs if r["asked"]]
        print(f"| {s} | " + " | ".join(f"{100*c[k]/len(rs):.1f}" for k in range(4)) + f" | {np.mean(asking):.2f} |")


def limit(amb, res):
    """The conversations that reach the limit of three clarifications."""
    print("\n## The limit: conversations with three clarifications (all modes)\n")
    lim = [r for r in amb if r["limit"]]
    nl = len(lim)
    print(f"- {nl} of {len(amb)} conversations ({100*nl/len(amb):.1f}%) reach the limit; main EX {100*sum(r['ex'] for r in lim)/nl:.1f}%, oracle on the same {100*sum(r['oex'] for r in lim)/nl:.1f}%.")
    print(f"- the final turn is SQL in {100*sum(r['final_action']=='sql' for r in lim)/nl:.1f}%, feedback in {100*sum(r['final_action']=='fb' for r in lim)/nl:.1f}%, empty in {100*sum(r['final_action'] is None for r in lim)/nl:.1f}%.")
    print(f"- the free step of the final turn still wanted to ask (free_asks) in {100*sum(r['final_free_asks'] for r in lim)/nl:.1f}%.")
    print(f"- {100*sum(r['reached'] for r in lim)/nl:.1f}% had a Relevant reply before the limit.")
    by_sys = collections.Counter(r["system"] for r in lim)
    print("- by system: " + ", ".join(f"{k} {v}" for k, v in by_sys.most_common()))
    res["limit"] = {"n": nl, "share": 100 * nl / len(amb), "ex": 100 * sum(r["ex"] for r in lim) / nl, "oex": 100 * sum(r["oex"] for r in lim) / nl,
                    "by_system": dict(by_sys)}
    for reached in (True, False):
        sub = [r for r in lim if r["reached"] == reached]
        print(f"- limit with Relevant = {reached}: n {len(sub)}, EX {100*sum(r['ex'] for r in sub)/max(1,len(sub)):.1f}, oracle {100*sum(r['oex'] for r in sub)/max(1,len(sub)):.1f}")


def asking_again(bt, amb, systems, res):
    """Asking again after a Relevant reply, and the AIR of each system against the others."""
    print("\n## Asking again after a Relevant reply\n")
    print("Conversations whose first Relevant clarification has a next turn; 'again' = the next turn is a clarification. All modes pooled.\n")
    print("| System | again % (n) | EX if answered at once | oracle | EX if asked again | oracle | label of the next clarification R/T/I % |")
    print("|---|---|---|---|---|---|---|")
    ask_again = {}
    for s in systems + ["all"]:
        rs = [r for r in amb if r["air_elig"] and (s == "all" or r["system"] == s)]
        ag = [r for r in rs if r["next_after_rel"] == "clar"]; at = [r for r in rs if r["next_after_rel"] in ("sql", "fb")]
        labs = collections.Counter()
        for r in ag:
            i = next(k for k, t in enumerate(r["turns"]) if t["q"] is not None and t["label"] == "Relevant")
            labs[r["turns"][i + 1]["label"]] += 1
        e = lambda L, k: 100 * sum(r[k] for r in L) / len(L) if L else float("nan")
        na = len(ag)
        ask_again[s] = {"again": 100 * na / len(rs), "n": len(rs), "ex_at_once": e(at, "ex"), "oex_at_once": e(at, "oex"),
                        "ex_again": e(ag, "ex"), "oex_again": e(ag, "oex")}
        print(f"| {s} | {100*na/len(rs):.1f} ({len(rs)}) | {e(at,'ex'):.1f} | {e(at,'oex'):.1f} | {fmt(e(ag,'ex'))} | {fmt(e(ag,'oex'))} | "
              f"{100*labs['Relevant']/max(1,na):.0f}/{100*labs['Technical']/max(1,na):.0f}/{100*labs['Irrelevant']/max(1,na):.0f} |")
    res["ask_again"] = ask_again

    # paired: oracle − main when asking again vs answering at once (mean over systems with enough cases)
    print(f"\nPaired oracle − main (points), all modes, mean over the {len(systems)} systems, 95% bootstrap:\n")
    for name, keep in (("answered at once", lambda r: r["air_elig"] and r["next_after_rel"] in ("sql", "fb")),
                       ("asked again", lambda r: r["air_elig"] and r["next_after_rel"] == "clar")):
        pt, bs = bt.ratio(bt.mats(amb, lambda r: r["oex"] - r["ex"], keep=keep))
        print(f"- {name}: {np.nanmean(pt):+.1f} [{interval(np.nanmean(bs, axis=1))[0]:+.1f}, {interval(np.nanmean(bs, axis=1))[1]:+.1f}]; per system "
              + ", ".join(f"{s} {pt[j]:+.1f}" for j, s in enumerate(systems)))
    # per-system AIR difference against the mean of the other systems (GT and all modes)
    print(f"\nAIR per system minus the mean of the other {len(systems) - 1} systems (points, both datasets, 95% bootstrap):\n")
    for scope in ("ground_truth", "all"):
        rs = [r for r in amb if scope == "all" or r["mode"] == scope]
        pt, bs = bt.ratio(bt.mats(rs, lambda r: r["air_hit"], den=lambda r: r["air_elig"]))
        S = len(systems)
        line = []
        for j, s in enumerate(systems):
            others = [k for k in range(S) if k != j]
            d = pt[j] - pt[others].mean(); db = bs[:, j] - bs[:, others].mean(axis=1)
            line.append(f"{s} {pt[j]:.1f} ({d:+.1f} [{interval(db)[0]:+.1f}, {interval(db)[1]:+.1f}])")
        print(f"- {MODE_LABEL.get(scope, 'all modes')}: " + "; ".join(line) + "\n")


def repeats(amb, systems, res):
    """Repeated and near-repeated clarifications per system."""
    print("## Repeated and near-repeated clarifications\n")
    rows = []
    for s in systems:
        rs = [r for r in amb if r["system"] == s and r["n_clar"] >= 2]
        later = verb = near = 0
        for r in rs:
            qs = [t["q"] for t in r["turns"] if t["q"] is not None]
            for k in range(1, len(qs)):
                later += 1
                if qs[k] in qs[:k]:
                    verb += 1
                elif max(sim(qs[k], p) for p in qs[:k]) >= 0.8:
                    near += 1
        rows.append((s, later, verb, near))
        print(f"- {s}: {later} later clarifications; verbatim repeats {verb} ({100*verb/max(1,later):.1f}%), near repeats (similarity ≥ 0.8) {near} ({100*near/max(1,later):.1f}%)")
    L = sum(x[1] for x in rows); V = sum(x[2] for x in rows); N = sum(x[3] for x in rows)
    print(f"- all: {L} later clarifications; verbatim {V} ({100*V/L:.1f}%), near {N} ({100*N/L:.1f}%)")
    res["repeats"] = {s: {"later": l, "verbatim": v, "near": n} for s, l, v, n in rows}


def main(argv=None):
    args = parse_args(argv)
    recs, _ = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    amb = paired(recs, "ambiguous")
    res = {}
    print("# A4. Turn structure on ambiguous questions (main part)\n")
    clarification_counts(amb, systems, res)
    limit(amb, res)
    asking_again(bt, amb, systems, res)
    repeats(amb, systems, res)
    dump(args.output_dir, "a4.json", res)


if __name__ == "__main__":
    main()
