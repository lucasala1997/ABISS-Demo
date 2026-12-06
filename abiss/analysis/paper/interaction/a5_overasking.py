"""A5. Over-asking: clarifications on answerable (and, briefly, unanswerable) questions, and
what they cost, paired with the floor part (no clarification allowed) on the same question,
system and mode.

Run, from the root of the code: python -m analysis.paper.interaction.a5_overasking --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections

import numpy as np

from ..common import MODE_LABEL, MODES, bootstrap_draws, interval, parse_args, table_systems
from .common import DATASETS, DS_LABEL, Boot, action, dump, fmt, load, paired


def ask_rate(bt, rows, datasets):
    """Per system, the share of the rows' conversations with a clarification, pooled over the given datasets: the
    point values and the bootstrap values."""
    return bt.ratio(bt.mats(rows, lambda r: r["asked"]), datasets)


def by_mode(bt, ans, res):
    """The ask rate on answerable questions per dataset and mode, and EX against the floor."""
    print("## Ask rate on answerable questions, mean over systems (95% bootstrap), and EX\n")
    print("| Data | Mode | ask % | EX main | EX floor | main − floor |")
    print("|---|---|---|---|---|---|")
    tab = {}
    for ds in DATASETS:
        for m in MODES:
            rs = [r for r in ans if r["mode"] == m]
            a_pt, a_bs = ask_rate(bt, rs, (ds,))
            e_pt, _ = bt.ratio(bt.mats(rs, lambda r: r["ex"]), (ds,))
            f_pt, _ = bt.ratio(bt.mats(rs, lambda r: r["fex"]), (ds,))
            d_pt, d_bs = bt.ratio(bt.mats(rs, lambda r: r["ex"] - r["fex"]), (ds,))
            tab[f"{ds}|{m}"] = {"ask": float(np.mean(a_pt)), "ask_ci": interval(np.mean(a_bs, axis=1)), "ex": float(np.mean(e_pt)), "fex": float(np.mean(f_pt)),
                                "diff": float(np.mean(d_pt)), "diff_ci": interval(np.mean(d_bs, axis=1))}
            t = tab[f"{ds}|{m}"]
            print(f"| {DS_LABEL[ds]} | {MODE_LABEL[m]} | {t['ask']:.1f} [{t['ask_ci'][0]:.1f}, {t['ask_ci'][1]:.1f}] | {t['ex']:.1f} | {t['fex']:.1f} | {t['diff']:+.1f} [{t['diff_ci'][0]:+.1f}, {t['diff_ci'][1]:+.1f}] |")
    res["answerable_by_mode"] = tab


def per_system(ans, systems, res):
    """Asking on answerable questions per system, and EX with and without asking."""
    print("\n## Per system, all modes and both datasets pooled\n")
    print("| System | ask % on answerable (n) | GT | Pred. | Tax.-Only | Tax.-Free | EX main if asked | EX floor same | EX main if not asked | EX floor same |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    per = {}
    for s in systems:
        rs = [r for r in ans if r["system"] == s]
        a = [r for r in rs if r["asked"]]; na = [r for r in rs if not r["asked"]]
        by_m = {m: 100 * sum(r["asked"] for r in rs if r["mode"] == m) / sum(1 for r in rs if r["mode"] == m) for m in MODES}
        e = lambda L, k: 100 * sum(r[k] for r in L) / len(L) if L else float("nan")
        per[s] = {"ask": 100 * len(a) / len(rs), **{m: by_m[m] for m in MODES}, "ex_asked": e(a, "ex"), "fex_asked": e(a, "fex"),
                         "ex_not": e(na, "ex"), "fex_not": e(na, "fex"), "n_asked": len(a)}
        print(f"| {s} | {100*len(a)/len(rs):.1f} ({len(a)}) | " + " | ".join(f"{by_m[m]:.1f}" for m in MODES)
              + f" | {fmt(e(a,'ex'))} | {fmt(e(a,'fex'))} | {e(na,'ex'):.1f} | {e(na,'fex'):.1f} |")
    res["answerable_per_system"] = per


def main_minus_floor(bt, ans, systems, res):
    """Main minus floor EX on answerable questions, where the system asked and where it did not."""
    print("\nPaired main − floor on answerable conversations where the system asked (mean over systems, all modes, 95% bootstrap):\n")
    pt, bs = bt.ratio(bt.mats(ans, lambda r: r["ex"] - r["fex"], keep=lambda r: r["asked"]))
    lo = np.nanpercentile(bs, 2.5, axis=0); hi = np.nanpercentile(bs, 97.5, axis=0)
    print(f"- mean {np.nanmean(pt):+.1f} [{interval(np.nanmean(bs, axis=1))[0]:+.1f}, {interval(np.nanmean(bs, axis=1))[1]:+.1f}]; per system "
          + "; ".join(f"{s} {pt[j]:+.1f} [{lo[j]:+.1f}, {hi[j]:+.1f}]" for j, s in enumerate(systems)))
    pt2, bs2 = bt.ratio(bt.mats(ans, lambda r: r["ex"] - r["fex"], keep=lambda r: not r["asked"]))
    print(f"- not asked: mean {np.nanmean(pt2):+.1f} [{interval(np.nanmean(bs2, axis=1))[0]:+.1f}, {interval(np.nanmean(bs2, axis=1))[1]:+.1f}]")
    pt3, bs3 = bt.ratio(bt.mats(ans, lambda r: r["ex"] - r["fex"]))
    print(f"- all answerable: mean {np.nanmean(pt3):+.1f} [{interval(np.nanmean(bs3, axis=1))[0]:+.1f}, {interval(np.nanmean(bs3, axis=1))[1]:+.1f}]")
    res["ans_asked_main_minus_floor"] = {"mean": float(np.nanmean(pt)), "ci": interval(np.nanmean(bs, axis=1)),
                                         "per_system": {s: [float(pt[j]), float(lo[j]), float(hi[j])] for j, s in enumerate(systems)}}


def after_asking(ans):
    """What the user says to clarifications on answerable questions, and what follows."""
    print("\n## What the user says to clarifications on answerable questions, and what follows (all modes)\n")
    labs = collections.Counter(); nxt = collections.Counter()
    for r in ans:
        T = r["turns"]
        for i, t in enumerate(T):
            if t["q"] is not None:
                labs[t["label"]] += 1
                if i + 1 < len(T):
                    nxt[action(T[i + 1])] += 1
    n = sum(labs.values()); k = sum(nxt.values())
    print(f"- {n} clarifications: " + ", ".join(f"{l} {100*v/n:.1f}%" for l, v in labs.most_common()))
    print(f"- next action: " + ", ".join(f"{a} {100*v/k:.1f}%" for a, v in nxt.most_common()))
    fin = collections.Counter(r["final_action"] for r in ans if r["asked"]); nf = sum(fin.values())
    fin0 = collections.Counter(r["final_action"] for r in ans if not r["asked"]); nf0 = sum(fin0.values())
    print(f"- final action when asked: " + ", ".join(f"{a} {100*v/nf:.1f}%" for a, v in fin.most_common()) + f"; when not asked: " + ", ".join(f"{a} {100*v/nf0:.1f}%" for a, v in fin0.most_common()))

    print("\n## Asking on answerable by the system's own classification (all modes pooled)\n")
    for t in ("answerable", "ambiguous", "unanswerable"):
        for m in MODES:
            sub = [r for r in ans if r["pred_type"] == t and r["mode"] == m]
            if sub:
                print(f"- own {t}, {MODE_LABEL[m]}: n {len(sub)}, ask {100*sum(r['asked'] for r in sub)/len(sub):.1f}%, EX {100*sum(r['ex'] for r in sub)/len(sub):.1f}, floor {100*sum(r['fex'] for r in sub)/len(sub):.1f}")

    print("\n## Asking on answerable by subcategory (all modes)\n")
    for sc in ("Answerable / Without Evidence", "Answerable / With Evidence"):
        sub = [r for r in ans if r["subcat"] == sc]
        print(f"- {sc}: ask {100*sum(r['asked'] for r in sub)/len(sub):.1f}% of {len(sub)}")


def unanswerable(bt, una):
    """Asking on unanswerable questions, and FB against the floor."""
    print("\n## Unanswerable questions (brief): ask rate and FB against the floor\n")
    print("| Mode | ask % | FB main | FB floor | FB main if asked | FB floor same | SQL after the fixed reply % |")
    print("|---|---|---|---|---|---|---|")
    for m in MODES:
        rs = [r for r in una if r["mode"] == m]; a = [r for r in rs if r["asked"]]
        sql_after = 100 * sum(r["final_action"] == "sql" for r in a) / max(1, len(a))
        print(f"| {MODE_LABEL[m]} | {100*len(a)/len(rs):.1f} | {100*sum(r['fb'] for r in rs)/len(rs):.1f} | {100*sum(r['ffb'] for r in rs)/len(rs):.1f} | "
              f"{100*sum(r['fb'] for r in a)/max(1,len(a)):.1f} | {100*sum(r['ffb'] for r in a)/max(1,len(a)):.1f} | {sql_after:.1f} |")
    pt, bs = bt.ratio(bt.mats(una, lambda r: r["fb"] - r["ffb"], keep=lambda r: r["asked"]))
    print(f"\nPaired FB main − floor where the system asked on an unanswerable question: mean {np.nanmean(pt):+.1f} [{interval(np.nanmean(bs, axis=1))[0]:+.1f}, {interval(np.nanmean(bs, axis=1))[1]:+.1f}]")


def main(argv=None):
    args = parse_args(argv)
    recs, _ = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    ans = paired(recs, "answerable")
    res = {}
    print("# A5. Over-asking (main part against floor)\n")
    by_mode(bt, ans, res)
    per_system(ans, systems, res)
    main_minus_floor(bt, ans, systems, res)
    after_asking(ans)
    unanswerable(bt, paired(recs, "unanswerable"))
    dump(args.output_dir, "a5.json", res)


if __name__ == "__main__":
    main()
