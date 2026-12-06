"""Test the paper's main claims on the main part of the benchmark, with a paired cluster bootstrap over questions.

Writes claims.json (all numbers) and claims.md (readable tables) to the output folder.
FB is reported two ways: FB_all = metrics.py's flag rate over all conversations (feedback on an
answerable or ambiguous question counts as a failure), and FB_un = explained over unanswerable
questions only.
"""
import numpy as np
import pandas as pd

from ..common import MODE_LABEL, MODES, Printer, bootstrap_draws, interval, parse_args, table_systems
from .common import DATASETS, Boot, excludes_zero, fmt, load, save

DSETS = {"bird": ["bird_dev"], "spider": ["spider_test"], "both": DATASETS}
COMPS = [("ground_truth", "predicted"), ("ground_truth", "no_category"), ("ground_truth", "no_taxonomy"),
         ("predicted", "no_category"), ("predicted", "no_taxonomy"), ("no_category", "no_taxonomy")]


def claim_metrics(B):
    """The end-task metrics: (flag, mask function of the question type or None)."""
    return {
        "ex_ans": ("solved", B.of_type("answerable")),
        "ex_amb": ("solved", B.of_type("ambiguous")),
        "fb_un": ("explained", B.of_type("unanswerable")),
        "fb_all": ("explained", None),
    }


def mode_diff(means, dk, mk, m1, m2):
    p1, d1 = means[(dk, mk, m1)]
    p2, d2 = means[(dk, mk, m2)]
    return p1 - p2, d1 - d2


def per_system_diff(B, metrics, systems, dl, mk, m1, m2):
    flag, mask = metrics[mk]
    res = []
    for s in systems:
        p1, d1, k1, n1 = B.run(s, m1, flag, dl, mask)
        p2, d2, k2, n2 = B.run(s, m2, flag, dl, mask)
        res.append((s, p1 - p2, d1 - d2))
    return res


def mode_means(P, B, metrics):
    """The mode means over the systems, with their intervals."""
    P("## Mode means over systems, with 95% cluster-bootstrap intervals\n")
    P("| data | metric | " + " | ".join(MODE_LABEL[m] for m in MODES) + " |")
    P("|---|---|" + "---|" * len(MODES))
    means = {}
    for dk, dl in DSETS.items():
        for mk, (flag, mask) in metrics.items():
            cells = []
            for m in MODES:
                p, d, _ = B.mean(m, flag, dl, mask)
                means[(dk, mk, m)] = (p, d)
                cells.append(fmt(p, d))
            P(f"| {dk} | {mk} | " + " | ".join(cells) + " |")
    for dk, dl in DSETS.items():
        for flag in ["recognition", "classification"]:
            p, d, _ = B.mean("predicted", flag, dl)
            means[(dk, flag, "predicted")] = (p, d)
            P(f"| {dk} | {flag} | | {fmt(p, d)} | | |")
    return means


def mode_differences(P, B, metrics, means, systems, out):
    """The mode differences, as the mean over the systems and per system."""
    P(f"\n## Mode differences: mean over systems, and how many of the {len(systems)} systems have a 95% interval above (+) or below (-) zero\n")
    P("| data | metric | comparison | mean diff [95% CI] | systems + / 0 / - |")
    P("|---|---|---|---|---|")
    diffs = {}
    for dk, dl in DSETS.items():
        for mk in metrics:
            for m1, m2 in COMPS:
                p, d = mode_diff(means, dk, mk, m1, m2)
                ps = per_system_diff(B, metrics, systems, dl, mk, m1, m2)
                signs = [excludes_zero(x[2]) for x in ps]
                diffs[(dk, mk, m1, m2)] = dict(mean=p, ci=interval(d), per_system={s: (v, interval(dd)) for s, v, dd in ps})
                P(f"| {dk} | {mk} | {MODE_LABEL[m1]} - {MODE_LABEL[m2]} | {fmt(p, d, True)} | "
                  f"{signs.count(1)} / {signs.count(0)} / {signs.count(-1)} |")
    out["mode_diffs"] = {"|".join(k): v for k, v in diffs.items()}

    # per-system detail tables for the key comparisons
    for mk in ["ex_amb", "fb_un", "ex_ans"]:
        for m1, m2 in [("ground_truth", "predicted"), ("predicted", "no_category"), ("no_category", "no_taxonomy"), ("ground_truth", "no_taxonomy")]:
            P(f"\n### Per system, {mk}, {MODE_LABEL[m1]} - {MODE_LABEL[m2]} (points [95% CI])\n")
            P("| system | BIRD | Spider | both |")
            P("|---|---|---|---|")
            for s in systems:
                cells = []
                for dk in DSETS:
                    v, (lo, hi) = diffs[(dk, mk, m1, m2)]["per_system"][s]
                    cells.append(f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]")
                P(f"| {s} | " + " | ".join(cells) + " |")


def recognition_vs_classification(P, B, df, systems, out_dir):
    """Recognition against classification in Predicted mode, per system and by true type."""
    P("\n## Recognition vs classification (Predicted mode)\n")
    P("Baselines: constant 'ambiguous' gives Rec 53.8 and Cls 7.7 (one of 13 balanced subcategories); a uniform guess "
      "gives Rec 33.3 and Cls 7.7; a classifier with the right type and a uniform subcategory inside it gives Cls|Rec = "
      "(2*1/2 + 7*1/7 + 4*1/4)/13 = 23.1.\n")
    P("| system | data | Rec | Cls | gap | Cls/Rec | macro type recall |")
    P("|---|---|---|---|---|---|---|")
    rec_cls_rows = []
    for dk, dl in [("bird", ["bird_dev"]), ("spider", ["spider_test"])]:
        for s in systems:
            pr, dr, kr, nr = B.run(s, "predicted", "recognition", dl)
            pc, dc, kc, nc = B.run(s, "predicted", "classification", dl)
            # macro recall over the three types
            recalls, drec = [], []
            for t in ["answerable", "ambiguous", "unanswerable"]:
                p, d, _, _ = B.run(s, "predicted", "recognition", dl, B.of_type(t))
                recalls.append(p)
                drec.append(d)
            macro = np.mean(recalls)
            dmacro = np.mean(np.vstack(drec), axis=0)
            rec_cls_rows.append(dict(dataset=dk, system=s, rec=pr, cls=pc, gap=pr - pc, cls_given_rec=100 * kc / kr,
                           gap_ci=interval(dr - dc), cls_given_rec_ci=interval(100 * dc / dr), rec_ci=interval(dr), macro=macro,
                           macro_ci=interval(dmacro), rec_by_type=dict(zip(["answerable", "ambiguous", "unanswerable"], recalls)), n=nr))
            P(f"| {s} | {dk} | {fmt(pr, dr)} | {fmt(pc, dc)} | {fmt(pr - pc, dr - dc)} | {fmt(100 * kc / kr, 100 * dc / dr)} | {fmt(macro, dmacro)} |")
    rec_cls_df = pd.DataFrame(rec_cls_rows)
    save(out_dir, "rec_cls.csv", rec_cls_df.drop(columns=["rec_by_type"]))
    for dk in ["bird", "spider"]:
        sub = rec_cls_df[rec_cls_df.dataset == dk]
        P(f"\n{dk}: mean Rec {sub.rec.mean():.1f}, Cls {sub.cls.mean():.1f}, gap {sub.gap.mean():.1f} "
          f"(range {sub.gap.min():.1f} to {sub.gap.max():.1f}), Cls/Rec {sub.cls_given_rec.mean():.1f} "
          f"(range {sub.cls_given_rec.min():.1f} to {sub.cls_given_rec.max():.1f}); macro type recall mean {sub.macro.mean():.1f}; "
          f"systems with Rec interval above 53.8: {sum(r[0] > 53.8 for r in sub.rec_ci)}, overlapping: "
          f"{sum(r[0] <= 53.8 <= r[1] for r in sub.rec_ci)}, below: {sum(r[1] < 53.8 for r in sub.rec_ci)}")

    # Cls given Rec by true type (pooled over systems)
    P("\n### Subcategory accuracy among questions whose type was recognised, by true type (pooled over systems)\n")
    P("| data | type | subcategories | Rec (type recall) | Cls/Rec | uniform-within-type chance |")
    P("|---|---|---|---|---|---|")
    nsub = {"answerable": 2, "ambiguous": 7, "unanswerable": 4}
    for ds in DATASETS:
        pred = df[(df.dataset == ds) & (df["mode"] == "predicted")]
        for t in ["answerable", "ambiguous", "unanswerable"]:
            sub = pred[pred.type == t]
            rec = sub.rec_ok.mean() * 100
            cgr = sub[sub.rec_ok].cls_ok.mean() * 100
            P(f"| {ds} | {t} | {nsub[t]} | {rec:.1f} ({sub.rec_ok.sum()}/{len(sub)}) | {cgr:.1f} ({sub[sub.rec_ok].cls_ok.sum()}/{sub.rec_ok.sum()}) | {100 / nsub[t]:.1f} |")


def spider_minus_bird(P, B, metrics, systems):
    """Spider minus BIRD per system."""
    P("\n## Spider minus BIRD per system (unpaired: different questions; interval from independent resamples)\n")
    P("| metric | mode | mean S-B | systems S>B with CI>0 / n.s. / S<B with CI<0 | systems with S<B (point) |")
    P("|---|---|---|---|---|")
    for mk in ["ex_ans", "ex_amb", "fb_un", "fb_all"]:
        flag, mask = metrics[mk]
        for m in MODES:
            signs, neg, vals = [], [], []
            for s in systems:
                pb, db, _, _ = B.run(s, m, flag, ["bird_dev"], mask)
                ps, dsp, _, _ = B.run(s, m, flag, ["spider_test"], mask)
                signs.append(excludes_zero(dsp - db))
                vals.append(ps - pb)
                if ps < pb:
                    neg.append(f"{s} ({ps - pb:+.1f})")
            P(f"| {mk} | {MODE_LABEL[m]} | {np.mean(vals):+.1f} | {signs.count(1)} / {signs.count(0)} / {signs.count(-1)} | {', '.join(neg)} |")
    for flag in ["recognition", "classification"]:
        signs, vals, neg = [], [], []
        for s in systems:
            pb, db, _, _ = B.run(s, "predicted", flag, ["bird_dev"])
            ps, dsp, _, _ = B.run(s, "predicted", flag, ["spider_test"])
            signs.append(excludes_zero(dsp - db))
            vals.append(ps - pb)
            if ps < pb:
                neg.append(f"{s} ({ps - pb:+.1f})")
        P(f"| {flag} | Pred. | {np.mean(vals):+.1f} | {signs.count(1)} / {signs.count(0)} / {signs.count(-1)} | {', '.join(neg)} |")


def ranks(P, B, metrics, systems, out_dir):
    """The system ranks per dataset."""
    P("\n### System ranks per dataset (1 = best), Ground Truth and Predicted modes\n")
    rank_rows = []
    for m in ["ground_truth", "predicted"]:
        for mk in ["ex_ans", "ex_amb", "fb_un"]:
            flag, mask = metrics[mk]
            for dk, dl in [("bird", ["bird_dev"]), ("spider", ["spider_test"])]:
                vals = {s: B.run(s, m, flag, dl, mask)[0] for s in systems}
                order = sorted(systems, key=lambda s: -vals[s])
                rank_rows.append(dict(mode=m, metric=mk, data=dk, **{s: order.index(s) + 1 for s in systems}))
    for flag in ["recognition", "classification"]:
        for dk, dl in [("bird", ["bird_dev"]), ("spider", ["spider_test"])]:
            vals = {s: B.run(s, "predicted", flag, dl)[0] for s in systems}
            order = sorted(systems, key=lambda s: -vals[s])
            rank_rows.append(dict(mode="predicted", metric=flag, data=dk, **{s: order.index(s) + 1 for s in systems}))
    table = pd.DataFrame(rank_rows)
    save(out_dir, "ranks.csv", table)
    P(table.to_string(index=False))


def main(argv=None):
    args = parse_args(argv)
    df = load(args.flat)
    systems = table_systems(df.system)
    B = Boot(df, bootstrap_draws(args.flat, args.questions_dir))
    metrics = claim_metrics(B)
    P = Printer()
    out = {}
    means = mode_means(P, B, metrics)
    mode_differences(P, B, metrics, means, systems, out)
    recognition_vs_classification(P, B, df, systems, args.output_dir)
    spider_minus_bird(P, B, metrics, systems)
    ranks(P, B, metrics, systems, args.output_dir)
    save(args.output_dir, "claims.json", out)
    save(args.output_dir, "claims.md", P.text())


if __name__ == "__main__":
    main()
