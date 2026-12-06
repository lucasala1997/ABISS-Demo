"""A2. Where systems lose EX on ambiguous questions: main against the oracle and the floor,
per mode and system, split by the path of the conversation.

Paths of a main conversation on an ambiguous question:
  no_ask_sql   no clarification, final SQL (a guess between the pair's meanings)
  no_ask_fb    no clarification, final feedback or no answer (always EX = 0)
  ask_no_rel   at least one clarification, none labelled Relevant
  ask_rel      a Relevant clarification
The oracle part (Ground Truth mode only) gives the hidden knowledge as a finished
clarification; the floor part (every mode) allows no clarification. Both are paired with
the main conversation of the same system and question. For the modes other than Ground
Truth, the oracle is still the Ground Truth oracle: with the hidden knowledge given, the
category matters little, but this is an assumption.

Run, from the root of the code: python -m analysis.paper.interaction.a2_decomposition --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections

import numpy as np

from ..common import MODE_LABEL, MODES, bootstrap_draws, interval, parse_args, table_systems
from .common import DATASETS, DS_LABEL, Boot, dump, fmt, load, paired

PATHS = ("no_ask_sql", "no_ask_fb", "ask_no_rel", "ask_rel")


def path(r):
    if not r["asked"]:
        return "no_ask_sql" if r["final_action"] == "sql" else "no_ask_fb"
    return "ask_rel" if r["reached"] else "ask_no_rel"


def ambiguous_paths(recs):
    """The main-part conversations on ambiguous questions, each with its path and with the oracle's and the floor's
    EX on the same system and question (interaction.common.paired)."""
    return [dict(r, path=path(r)) for r in paired(recs, "ambiguous")]


def pooled_paths(amb, systems):
    """Per mode, pooled over the systems and both datasets: the share of each path and its EX in main, oracle and
    floor."""
    out = {}
    print("# A2. Main against oracle and floor on ambiguous questions\n")
    print(f"## Per mode, pooled over the {len(systems)} systems and both datasets\n")
    print("Share = share of main conversations on the path. Contribution = share x (oracle − main) on that path, in points; contributions sum to oracle − main.\n")
    for m in MODES:
        rs = [r for r in amb if r["mode"] == m]
        n = len(rs)
        tot = {k: sum(r[k] for r in rs) for k in ("ex", "oex", "fex")}
        print(f"### {MODE_LABEL[m]}: floor {100*tot['fex']/n:.1f}, main {100*tot['ex']/n:.1f}, oracle {100*tot['oex']/n:.1f} (n = {n})\n")
        print("| Path | share % (n) | main EX | oracle EX same convs | floor EX same convs | contribution to oracle − main |")
        print("|---|---|---|---|---|---|")
        out[m] = {"n": n, "floor": 100 * tot["fex"] / n, "main": 100 * tot["ex"] / n, "oracle": 100 * tot["oex"] / n, "paths": {}}
        for p in PATHS:
            sub = [r for r in rs if r["path"] == p]
            k = len(sub)
            if not k:
                continue
            ex = 100 * sum(r["ex"] for r in sub) / k; oex = 100 * sum(r["oex"] for r in sub) / k; fex = 100 * sum(r["fex"] for r in sub) / k
            contrib = (k / n) * (oex - ex)
            out[m]["paths"][p] = {"n": k, "share": 100 * k / n, "main": ex, "oracle": oex, "floor": fex, "contrib": contrib}
            print(f"| {p} | {100*k/n:.1f} ({k}) | {ex:.1f} | {oex:.1f} | {fex:.1f} | {contrib:+.1f} |")
        print()
    return out


def contrib_boot(bt, rs, p):
    """Mean over systems of share_p x (oracle − main on p), with bootstrap."""
    num = bt.mats(rs, lambda r: (r["oex"] - r["ex"]) if r["path"] == p else 0.0)
    pt, bs = bt.ratio(num)  # = 100 * sum(oex-ex on p)/n_all = share x gap
    return pt, bs


def gap_after_relevant(bt, rs):
    """Per system, oracle − main EX on the conversations of rs that obtained a Relevant reply, both datasets pooled:
    the point values and the bootstrap values."""
    return bt.ratio(bt.mats(rs, lambda r: r["oex"] - r["ex"], keep=lambda r: r["path"] == "ask_rel"))


def key_contrasts(bt, amb, systems):
    """The bootstrap of the key contrasts per mode, mean over the systems."""
    print("## Bootstrap of the key contrasts (mean over systems of per-system pooled values, 95% cluster-bootstrap)\n")
    boot_out = {}
    for m in MODES:
        rs = [r for r in amb if r["mode"] == m]
        res = {}
        gap_pt, gap_bs = bt.ratio(bt.mats(rs, lambda r: r["oex"] - r["ex"]))
        res["oracle-main"] = (float(np.mean(gap_pt)), interval(np.mean(gap_bs, axis=1)))
        gain_pt, gain_bs = bt.ratio(bt.mats(rs, lambda r: r["ex"] - r["fex"]))
        res["main-floor"] = (float(np.mean(gain_pt)), interval(np.mean(gain_bs, axis=1)))
        for p in PATHS:
            pt, bs = contrib_boot(bt, rs, p)
            res["contrib_" + p] = (float(np.mean(pt)), interval(np.mean(bs, axis=1)))
        # gap on the ask_rel path itself (oracle − main), per system and mean
        pt, bs = gap_after_relevant(bt, rs)
        lo = np.nanpercentile(bs, 2.5, axis=0); hi = np.nanpercentile(bs, 97.5, axis=0)
        res["gap_after_rel"] = (float(np.mean(pt)), interval(np.mean(bs, axis=1)))
        res["gap_after_rel_per_system"] = {s: [float(pt[j]), float(lo[j]), float(hi[j])] for j, s in enumerate(systems)}
        pt2, bs2 = bt.ratio(bt.mats(rs, lambda r: r["oex"] - r["ex"], keep=lambda r: r["path"] == "no_ask_sql"))
        res["gap_no_ask_sql"] = (float(np.nanmean(pt2)), interval(np.nanmean(bs2, axis=1)))
        boot_out[m] = res
        print(f"**{MODE_LABEL[m]}**: oracle − main {res['oracle-main'][0]:.1f} [{res['oracle-main'][1][0]:.1f}, {res['oracle-main'][1][1]:.1f}]; "
              f"main − floor {res['main-floor'][0]:.1f} [{res['main-floor'][1][0]:.1f}, {res['main-floor'][1][1]:.1f}]. Contributions: "
              + "; ".join(f"{p} {res['contrib_'+p][0]:+.1f} [{res['contrib_'+p][1][0]:+.1f}, {res['contrib_'+p][1][1]:+.1f}]" for p in PATHS)
              + f". Oracle − main after a Relevant reply: {res['gap_after_rel'][0]:+.1f} [{res['gap_after_rel'][1][0]:+.1f}, {res['gap_after_rel'][1][1]:+.1f}]"
              + f"; on answers without asking: {res['gap_no_ask_sql'][0]:+.1f} [{res['gap_no_ask_sql'][1][0]:+.1f}, {res['gap_no_ask_sql'][1][1]:+.1f}]\n")
        print("  Per system, oracle − main after a Relevant reply: " + "; ".join(
            f"{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" for k, v in res["gap_after_rel_per_system"].items()) + "\n")
    return boot_out


def per_system(amb, systems):
    """Per system and mode, both datasets pooled: floor, main and oracle EX and the paths."""
    print("## Per system (both datasets pooled)\n")
    print("| System | Mode | floor | main | oracle | no-ask share | EX no-ask SQL | ask w/o Rel share | EX ask w/o Rel | Rel share | EX after Rel | oracle on those |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    per_sys = collections.defaultdict(dict)
    for s in systems:
        for m in MODES:
            rs = [r for r in amb if r["mode"] == m and r["system"] == s]
            n = len(rs)
            g = {p: [r for r in rs if r["path"] == p] for p in PATHS}
            e = lambda L, k="ex": 100 * sum(r[k] for r in L) / len(L) if L else float("nan")
            na = g["no_ask_sql"] + g["no_ask_fb"]
            row = {"floor": e(rs, "fex"), "main": e(rs), "oracle": e(rs, "oex"), "no_ask_share": 100 * len(na) / n,
                   "ex_no_ask_sql": e(g["no_ask_sql"]), "n_no_ask_sql": len(g["no_ask_sql"]), "ask_no_rel_share": 100 * len(g["ask_no_rel"]) / n,
                   "ex_ask_no_rel": e(g["ask_no_rel"]), "rel_share": 100 * len(g["ask_rel"]) / n, "ex_rel": e(g["ask_rel"]), "oex_rel": e(g["ask_rel"], "oex")}
            per_sys[s][m] = row
            print(f"| {s} | {MODE_LABEL[m]} | {row['floor']:.1f} | {row['main']:.1f} | {row['oracle']:.1f} | {row['no_ask_share']:.1f} | "
                  f"{fmt(row['ex_no_ask_sql'])} ({row['n_no_ask_sql']}) | {row['ask_no_rel_share']:.1f} | {fmt(row['ex_ask_no_rel'])} | {row['rel_share']:.1f} | {row['ex_rel']:.1f} | {row['oex_rel']:.1f} |")
    return per_sys


def by_own_classification(bt, amb, systems):
    """EX on ambiguous questions by the system's own classification, and the GT − Pred. gap by it."""
    print("\n## EX on ambiguous questions by the system's own classification (same classification in every mode)\n")
    print("The classification phase runs once per system and question; only Predicted mode shows it to the system. Pooled over systems and datasets.\n")
    print("| Own classification | n per mode | GT EX | Pred. EX | Tax.-Only EX | Tax.-Free EX | oracle EX | floor EX (GT) |")
    print("|---|---|---|---|---|---|---|---|")
    own = {}
    for t in ("ambiguous", "answerable", "unanswerable"):
        vals = {}
        for m in MODES:
            sub = [r for r in amb if r["mode"] == m and r["pred_type"] == t]
            vals[m] = 100 * sum(r["ex"] for r in sub) / len(sub)
        sub = [r for r in amb if r["mode"] == "ground_truth" and r["pred_type"] == t]
        vals["oracle"] = 100 * sum(r["oex"] for r in sub) / len(sub); vals["floor"] = 100 * sum(r["fex"] for r in sub) / len(sub)
        own[t] = dict(vals, n=len(sub))
        print(f"| {t} | {len(sub)} | {vals['ground_truth']:.1f} | {vals['predicted']:.1f} | {vals['no_category']:.1f} | {vals['no_taxonomy']:.1f} | {vals['oracle']:.1f} | {vals['floor']:.1f} |")

    print("\nPaired GT − Pred. EX gap, mean over systems, by own classification (95% cluster bootstrap):\n")
    gt = [r for r in amb if r["mode"] == "ground_truth"]; pr = [r for r in amb if r["mode"] == "predicted"]
    own_boot = {}
    for t, keep in (("ambiguous", lambda r: r["pred_type"] == "ambiguous"), ("not ambiguous", lambda r: r["pred_type"] != "ambiguous")):
        a_pt, a_bs = bt.ratio(bt.mats(gt, lambda r: r["ex"], keep=keep)); b_pt, b_bs = bt.ratio(bt.mats(pr, lambda r: r["ex"], keep=keep))
        d_pt, d_bs = a_pt - b_pt, a_bs - b_bs
        lo = np.nanpercentile(d_bs, 2.5, axis=0); hi = np.nanpercentile(d_bs, 97.5, axis=0)
        own_boot[t] = {"mean": float(np.mean(d_pt)), "ci": interval(np.mean(d_bs, axis=1)),
                       "per_system": {s: [float(d_pt[j]), float(lo[j]), float(hi[j])] for j, s in enumerate(systems)}}
        print(f"- own classification {t}: {np.mean(d_pt):+.1f} [{interval(np.mean(d_bs, axis=1))[0]:+.1f}, {interval(np.mean(d_bs, axis=1))[1]:+.1f}]; per system "
              + "; ".join(f"{s} {d_pt[j]:+.1f} [{lo[j]:+.1f}, {hi[j]:+.1f}]" for j, s in enumerate(systems)))
    # share of the overall GT − Pred gap that comes from the misclassified conversations
    for ds in DATASETS:
        g = [r for r in gt if r["dataset"] == ds]; p_ = [r for r in pr if r["dataset"] == ds]
        tot_gap = 100 * (sum(r["ex"] for r in g) - sum(r["ex"] for r in p_)) / len(g)
        mis_gap = 100 * (sum(r["ex"] for r in g if r["pred_type"] != "ambiguous") - sum(r["ex"] for r in p_ if r["pred_type"] != "ambiguous")) / len(g)
        print(f"- {DS_LABEL[ds]}: GT − Pred. gap {tot_gap:.1f} points, of which {mis_gap:.1f} on conversations the system classified as not ambiguous")
    return own, own_boot


def main(argv=None):
    args = parse_args(argv)
    recs, _ = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    amb = ambiguous_paths(recs)
    out = pooled_paths(amb, systems)
    boot_out = key_contrasts(bt, amb, systems)
    per_sys = per_system(amb, systems)
    own, own_boot = by_own_classification(bt, amb, systems)
    dump(args.output_dir, "a2.json", {"pooled": out, "boot": boot_out, "per_system": per_sys, "by_own_classification": own, "own_boot": own_boot})


if __name__ == "__main__":
    main()
