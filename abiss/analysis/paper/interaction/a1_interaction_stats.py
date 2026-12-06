"""A1. Interaction statistics on ambiguous questions per mode, dataset and system (main part),
category knowledge and whether interaction starts, and TTR / reach rate.

Run, from the root of the code: python -m analysis.paper.interaction.a1_interaction_stats --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections

import numpy as np

from ..common import MODE_LABEL, MODES, OPEN_SYSTEMS, bootstrap_draws, interval, parse_args, spearman, table_systems
from .common import DATASETS, DS_LABEL, Boot, dump, fmt, load, pct

STATS = {
    "clar_pct": (lambda r: r["asked"], lambda r: 1),
    "avg_turns": (lambda r: r["n_turns"] / 100, lambda r: 1),  # ratio() multiplies by 100
    "rel": (lambda r: sum(l == "Relevant" for l in r["labels"]), lambda r: len(r["labels"])),
    "tech": (lambda r: sum(l == "Technical" for l in r["labels"]), lambda r: len(r["labels"])),
    "irrel": (lambda r: sum(l == "Irrelevant" for l in r["labels"]), lambda r: len(r["labels"])),
    "air": (lambda r: r["air_hit"], lambda r: r["air_elig"]),
    "rar": (lambda r: r["rar_hit"], lambda r: r["rar_elig"]),
    "ttr": (lambda r: (r["first_rel_round"] or 0) / 100, lambda r: r["reached"]),
    "reach": (lambda r: r["reached"], lambda r: 1),
    "ex": (lambda r: bool(r["solved"]), lambda r: 1),
}


def by_mode(amb, m):
    return [r for r in amb if r["mode"] == m]


def table(bt, amb, systems):
    """The statistics per dataset and mode, mean over the systems, and the intervals of the main columns."""
    results = {}
    print("# A1. Interaction statistics on ambiguous questions (main part)\n")
    print(f"Mean over the {len(systems)} systems of the per-run values (metrics.py rules); 95% cluster-bootstrap interval over questions in brackets.\n")
    print("| Data | Mode | Turns | Clar.% | Rel.% | Tech.% | Irrel.% | AIR | RAR | TTR | Reach% | EX amb |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds in DATASETS:
        for m in MODES:
            row = {}
            for name, (num, den) in STATS.items():
                mats = bt.mats(by_mode(amb, m), num, den)
                p, b = bt.ratio(mats, (ds,))
                row[name] = {"mean": float(np.nanmean(p)), "ci": interval(np.nanmean(b, axis=1)),
                             "per_system": {s: float(v) for s, v in zip(systems, p)}}
            results[(ds, m)] = row
            cell = lambda k, d=1: f"{fmt(row[k]['mean'], d)}"
            print(f"| {DS_LABEL[ds]} | {MODE_LABEL[m]} | {cell('avg_turns', 2)} | {cell('clar_pct')} | {cell('rel')} | {cell('tech')} | {cell('irrel')} | "
                  f"{cell('air')} | {cell('rar')} | {cell('ttr', 2)} | {cell('reach')} | {cell('ex')} |")

    print("\nIntervals of the main columns (mean over systems):\n")
    print("| Data | Mode | Clar.% | AIR | TTR | Reach% |")
    print("|---|---|---|---|---|---|")
    for ds in DATASETS:
        for m in MODES:
            row = results[(ds, m)]
            f = lambda k, d=1: f"{fmt(row[k]['mean'], d)} [{fmt(row[k]['ci'][0], d)}, {fmt(row[k]['ci'][1], d)}]"
            print(f"| {DS_LABEL[ds]} | {MODE_LABEL[m]} | {f('clar_pct')} | {f('air')} | {f('ttr', 2)} | {f('reach')} |")
    return results


def per_system(bt, amb, systems):
    """The statistics per system and mode, both datasets pooled."""
    print("\n## Per system, both datasets pooled\n")
    print("| System | Mode | Clar.% | Rel.% | Tech.% | Irrel.% | AIR (n) | RAR (n) | TTR | Reach% | mean clarifications |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    per_sys = collections.defaultdict(dict)
    for m in MODES:
        vals = {}
        for name, (num, den) in STATS.items():
            mats = bt.mats(by_mode(amb, m), num, den)
            p, b = bt.ratio(mats)
            vals[name] = (p, b, sum(mats[ds][1].sum(0) for ds in DATASETS))
        mats = bt.mats(by_mode(amb, m), lambda r: r["n_clar"] / 100)
        nclar = bt.ratio(mats)[0]
        for j, s in enumerate(systems):
            per_sys[s][m] = {k: float(v[0][j]) for k, v in vals.items()}
            per_sys[s][m]["n_clar"] = float(nclar[j])
            print(f"| {s} | {MODE_LABEL[m]} | {fmt(vals['clar_pct'][0][j])} | {fmt(vals['rel'][0][j])} | {fmt(vals['tech'][0][j])} | {fmt(vals['irrel'][0][j])} | "
                  f"{fmt(vals['air'][0][j])} ({int(vals['air'][2][j])}) | {fmt(vals['rar'][0][j])} ({int(vals['rar'][2][j])}) | {fmt(vals['ttr'][0][j], 2)} | {fmt(vals['reach'][0][j])} | {nclar[j]:.2f} |")
    return per_sys


def ask_rate_differences(bt, amb, systems):
    """Paired differences of the ask rate between modes, per system and as the mean over the systems."""
    print("\n## Ask rate: paired differences between modes (points)\n")
    print(f"Per system, both datasets pooled, with the 95% paired cluster-bootstrap interval. 'x/{len(systems)}' counts systems whose interval excludes 0 in the stated direction.\n")
    pairs = [("ground_truth", "predicted"), ("predicted", "no_category"), ("predicted", "no_taxonomy"), ("no_category", "no_taxonomy"), ("ground_truth", "no_category")]
    differences = {}
    for a, b_ in pairs:
        pa, ba = bt.ratio(bt.mats(by_mode(amb, a), lambda r: r["asked"]))
        pb, bb = bt.ratio(bt.mats(by_mode(amb, b_), lambda r: r["asked"]))
        d, db = pa - pb, ba - bb
        lo = np.percentile(db, 2.5, axis=0); hi = np.percentile(db, 97.5, axis=0)
        pos = int(((lo > 0)).sum()); neg = int(((hi < 0)).sum())
        md, mdb = float(np.mean(d)), np.mean(db, axis=1)
        differences[f"{a}-{b_}"] = {"per_system": {s: [float(d[j]), float(lo[j]), float(hi[j])] for j, s in enumerate(systems)},
                                    "mean": md, "mean_ci": interval(mdb), "n_pos": pos, "n_neg": neg}
        print(f"**{MODE_LABEL[a]} − {MODE_LABEL[b_]}**: mean {md:+.1f} [{interval(mdb)[0]:+.1f}, {interval(mdb)[1]:+.1f}]; above 0 for {pos}/{len(systems)}, below 0 for {neg}/{len(systems)}. "
              + "; ".join(f"{s} {d[j]:+.1f} [{lo[j]:+.1f}, {hi[j]:+.1f}]" for j, s in enumerate(systems)) + "\n")

    print("Mean over systems per dataset:\n")
    for ds in DATASETS:
        for a, b_ in pairs:
            pa, ba = bt.ratio(bt.mats(by_mode(amb, a), lambda r: r["asked"]), (ds,))
            pb, bb = bt.ratio(bt.mats(by_mode(amb, b_), lambda r: r["asked"]), (ds,))
            mdb = np.mean(ba - bb, axis=1)
            print(f"- {DS_LABEL[ds]} {MODE_LABEL[a]} − {MODE_LABEL[b_]}: {np.mean(pa - pb):+.1f} [{interval(mdb)[0]:+.1f}, {interval(mdb)[1]:+.1f}]")
    return differences


def ask_by_own_type(amb, systems):
    """Asking on ambiguous questions by the type that the system's own classification predicts."""
    print("\n## Asking on ambiguous questions by the type the system itself predicted (classification phase)\n")
    print("Pooled over systems and datasets. In Ground Truth mode the prediction is the given category.\n")
    print("| Mode | predicted type | share of conversations | ask rate | EX |")
    print("|---|---|---|---|---|")
    cond = {}
    for m in MODES:
        rs = by_mode(amb, m)
        for t in ("ambiguous", "answerable", "unanswerable", None):
            sub = [r for r in rs if r["pred_type"] == t]
            if not sub:
                continue
            share = 100 * len(sub) / len(rs)
            ask = 100 * sum(r["asked"] for r in sub) / len(sub)
            ex = 100 * sum(bool(r["solved"]) for r in sub) / len(sub)
            cond[f"{m}|{t}"] = {"n": len(sub), "share": share, "ask": ask, "ex": ex}
            print(f"| {MODE_LABEL[m]} | {t} | {share:.1f} ({len(sub)}) | {ask:.1f} | {ex:.1f} |")

    print("\nPredicted mode, per system (both datasets): share predicted ambiguous, ask rate when predicted ambiguous / not ambiguous\n")
    for s in systems:
        rs = [r for r in by_mode(amb, "predicted") if r["system"] == s]
        pa = [r for r in rs if r["pred_type"] == "ambiguous"]; pn = [r for r in rs if r["pred_type"] != "ambiguous"]
        print(f"- {s}: predicted ambiguous {100*len(pa)/len(rs):.1f}% ; ask | amb {100*sum(r['asked'] for r in pa)/max(1,len(pa)):.1f}% ({len(pa)}) ; ask | not amb {100*sum(r['asked'] for r in pn)/max(1,len(pn)):.1f}% ({len(pn)})")
    return cond


def called_answerable(rows, system):
    """The conversations of a system among the rows on whose question its own classification predicts the
    answerable type."""
    return [r for r in rows if r["system"] == system and r["pred_type"] == "answerable"]


def ask_when_called_answerable(main_rows, amb, systems):
    """Per system: asking on the ambiguous questions that its own classification calls answerable, its recognition,
    and the rank correlation of the two over the systems."""
    print("\n## Ambiguous questions that the system's own classification calls answerable, per system (both datasets)\n")
    print("n = Predicted-mode conversations on them. Ask rate in Predicted mode, and in Ground Truth mode on the same questions. "
          "Rec. = recognition in Predicted mode over all question types, the mean of the two datasets' values (Table 1).\n")
    print("| System | n | ask rate Pred. | ask rate GT | Rec. |")
    print("|---|---|---|---|---|")
    asked_in_truth = {(r["system"], r["dataset"], r["qid"]): r["asked"] for r in by_mode(amb, "ground_truth")}

    def recognition(s, ds):
        flags = [r["recognition"] for r in main_rows
                 if r["system"] == s and r["dataset"] == ds and r["mode"] == "predicted" and r["recognition"] is not None]
        return pct(sum(flags), len(flags))

    called = {}
    for s in systems:
        rs = called_answerable(by_mode(amb, "predicted"), s)
        row = {"n": len(rs), "asked": sum(r["asked"] for r in rs),
               "ask_predicted": pct(sum(r["asked"] for r in rs), len(rs)),
               "ask_ground_truth": pct(sum(asked_in_truth[(s, r["dataset"], r["qid"])] for r in rs), len(rs)),
               "rec": float(np.mean([recognition(s, ds) for ds in DATASETS]))}
        called[s] = row
        print(f"| {s} | {row['n']} | {fmt(row['ask_predicted'])} ({row['asked']}) | {fmt(row['ask_ground_truth'])} | {fmt(row['rec'])} |")

    rank_correlation = {}
    for name, group in (("all", systems), ("not_api", [s for s in systems if s in OPEN_SYSTEMS])):
        rho = spearman([called[s]["ask_predicted"] for s in group], [called[s]["rec"] for s in group])
        rank_correlation[name] = {"systems": len(group), "rho": rho}
    print(f"\nSpearman rank correlation over systems between this Predicted-mode ask rate and Rec.: "
          f"{fmt(rank_correlation['all']['rho'], 2)} over the {rank_correlation['all']['systems']} systems; "
          f"{fmt(rank_correlation['not_api']['rho'], 2)} over the {rank_correlation['not_api']['systems']} systems "
          f"that do not answer through an API")
    return {"per_system": called, "spearman_with_rec": rank_correlation}


def main(argv=None):
    args = parse_args(argv)
    recs, _ = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    main_rows = [r for r in recs if r["part"] == "main"]
    amb = [r for r in main_rows if r["type"] == "ambiguous"]
    results = table(bt, amb, systems)
    per_sys = per_system(bt, amb, systems)
    differences = ask_rate_differences(bt, amb, systems)
    cond = ask_by_own_type(amb, systems)
    called = ask_when_called_answerable(main_rows, amb, systems)
    dump(args.output_dir, "a1.json", {"table": {f"{k[0]}|{k[1]}": v for k, v in results.items()}, "per_system": {s: v for s, v in per_sys.items()},
                                      "ask_rate_differences": differences, "ask_by_pred_type": cond,
                                      "ask_when_called_answerable": called})


if __name__ == "__main__":
    main()
