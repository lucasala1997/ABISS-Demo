"""Difficulty and linguistic style: EX/FB, asking, recognition by measured and requested
difficulty and by question style.

Measured difficulty comes from the reference SQL (question_difficulty); for an ambiguous
question it is the level of that meaning's SQL. Requested difficulty is the level the
generator was asked for. Comparisons across levels or styles are unpaired (different
questions), with the paper's bootstrap over questions (analysis.paper.common).

Run, from the root of the code: python -m analysis.paper.crosscuts.difficulty_style --flat FLAT --questions-dir QUESTIONS_DIR
"""
import numpy as np
import pandas as pd

from ..common import DATASETS, MODE_LABEL, MODES, bootstrap_draws, parse_args, table_systems
from .common import fmt_ci, fmt_pct_ci, load, mean_draws, row_weights, standardized_mean

LEVELS = ["simple", "moderate", "complex", "highly_complex"]
TYPES = ["answerable", "ambiguous", "unanswerable"]
STYLES = ["formal", "colloquial", "interrogative"]


def wide_of(df, Q, systems, value, mode):
    """Per question (rows of Q) and system, the mean of a column over the mode's conversations, or over all of them."""
    sel = df[df["mode"] == mode] if mode != "all" else df
    sel = sel.assign(v=pd.to_numeric(sel[value].map(lambda x: np.nan if x is None else float(x))))
    return sel.pivot_table(index=["dataset", "qid"], columns="system", values="v", aggfunc="mean", dropna=False).reindex(Q.index)[systems]


def by_style(weights, Q, table, mask, title):
    """The raw and the subcategory-standardized mean of a table's per-question means per style, and the largest minus
    the smallest standardized mean."""
    sty = Q["style"].values
    vals = table.mean(axis=1).values * 100
    means = {s: vals[mask & (sty == s)].mean() for s in STYLES}
    std = {}
    std_d = {}
    for s in STYLES:
        std[s], std_d[s] = standardized_mean(weights, vals, sty == s, mask, Q["sub"].values)
    hi = max(std, key=std.get)
    lo = min(std, key=std.get)
    print(f"{title}: " + ", ".join(f"{s} {means[s]:.1f} ({std[s]:.1f}, n={(mask & (sty == s)).sum()})" for s in STYLES)
          + f"; {hi}−{lo} standardized {fmt_ci(std[hi] - std[lo], std_d[hi] - std_d[lo])}")


def by_difficulty(weights, Q, score, systems):
    """The score by measured and by requested difficulty, mean over the systems."""
    ds_arr = Q.index.get_level_values(0).values
    typ = Q["type"].values
    for col, title in [("diff", "measured difficulty"), ("req_diff", "requested difficulty")]:
        print(f"# Score by {title}, mean over the {len(systems)} systems [95% CI] (n questions)\n")
        for mode in ["ground_truth", "predicted"]:
            print(f"## {MODE_LABEL[mode]}\n")
            print("| Data | Type | " + " | ".join(LEVELS) + " | systems monotone |")
            print("|---|---|" + "---|" * len(LEVELS) + "---|")
            for ds in DATASETS + ["both"]:
                dm = np.ones(len(Q), bool) if ds == "both" else ds_arr == ds
                for t in TYPES:
                    vals = score[mode].mean(axis=1).values * 100
                    cells = []
                    per_sys = []
                    for lv in LEVELS:
                        m = dm & (typ == t) & (Q[col].values == lv)
                        if m.sum() < 5:
                            cells.append(f"– (n={m.sum()})")
                            per_sys.append(None)
                            continue
                        cells.append(f"{fmt_pct_ci(vals[m].mean(), mean_draws(weights, vals, m))} (n={m.sum()})")
                        per_sys.append(score[mode][m].mean())
                    ok = [p for p in per_sys if p is not None]
                    mono = sum(all(ok[i][s] >= ok[i + 1][s] for i in range(len(ok) - 1)) for s in systems)
                    print(f"| {ds} | {t} | " + " | ".join(cells) + f" | {mono}/{len(systems)} |")
            print()


def ambiguous_minus_answerable(weights, Q, score):
    """EX on ambiguous minus answerable questions by measured difficulty."""
    ds_arr = Q.index.get_level_values(0).values
    typ = Q["type"].values
    print("# EX ambiguous minus EX answerable by measured difficulty (simple+moderate vs complex+highly complex)\n")
    grp = np.where(np.isin(Q["diff"].values, ["simple", "moderate"]), "low", "high")
    for mode in ["ground_truth", "predicted", "all"]:
        vals = score[mode].mean(axis=1).values * 100
        for ds in DATASETS + ["both"]:
            dm = np.ones(len(Q), bool) if ds == "both" else ds_arr == ds
            parts = []
            dists = {}
            for g in ["low", "high"]:
                a = dm & (typ == "ambiguous") & (grp == g)
                b = dm & (typ == "answerable") & (grp == g)
                d = mean_draws(weights, vals, a) - mean_draws(weights, vals, b)
                dists[g] = d
                parts.append(f"{g}: amb {vals[a].mean():.1f} (n={a.sum()}) − ans {vals[b].mean():.1f} (n={b.sum()}) = {fmt_ci(vals[a].mean() - vals[b].mean(), d)}")
            inter = (dists["high"] - dists["low"])
            point = (vals[dm & (typ == "ambiguous") & (grp == "high")].mean() - vals[dm & (typ == "answerable") & (grp == "high")].mean()) - \
                    (vals[dm & (typ == "ambiguous") & (grp == "low")].mean() - vals[dm & (typ == "answerable") & (grp == "low")].mean())
            print(f"{MODE_LABEL.get(mode, mode)} {ds}: " + "; ".join(parts) + f"; high−low {fmt_ci(point, inter)}")
    print()


def difficulty_standardized(weights, Q, score):
    """EX on ambiguous minus answerable questions, raw and with the ambiguous meanings reweighted to the answerable difficulty mix."""
    ds_arr = Q.index.get_level_values(0).values
    typ = Q["type"].values
    print("# EX ambiguous minus answerable, raw and with ambiguous reweighted to the answerable difficulty mix\n")
    for mode in ["ground_truth", "predicted", "no_category", "no_taxonomy"]:
        vals = score[mode].mean(axis=1).values * 100
        for ds in DATASETS:
            dm = ds_arr == ds
            a = dm & (typ == "ambiguous")
            b = dm & (typ == "answerable")
            raw = vals[a].mean() - vals[b].mean()
            w = pd.Series(Q["diff"].values[b]).value_counts(normalize=True)
            amb_by = pd.Series(vals[a]).groupby(Q["diff"].values[a]).mean()
            std = sum(w[lv] * amb_by[lv] for lv in w.index) - vals[b].mean()
            # bootstrap the standardized gap
            dist = np.zeros(weights.shape[0])
            for lv in w.index:
                dist += w[lv] * mean_draws(weights, vals, a & (Q["diff"].values == lv))
            dist -= mean_draws(weights, vals, b)
            print(f"{MODE_LABEL[mode]} {ds}: raw {raw:+.1f}, standardized {fmt_ci(std, dist)}")
    print()


def gain_by_difficulty(weights, Q, score):
    """GT minus Pred on ambiguous meanings by measured difficulty."""
    ds_arr = Q.index.get_level_values(0).values
    typ = Q["type"].values
    print("# GT minus Pred on ambiguous meanings by measured difficulty, mean over systems (paired)\n")
    d_all = (score["ground_truth"] - score["predicted"]).mean(axis=1).values * 100
    for ds in DATASETS + ["both"]:
        dm = np.ones(len(Q), bool) if ds == "both" else ds_arr == ds
        out = []
        for lv in LEVELS:
            m = dm & (typ == "ambiguous") & (Q["diff"].values == lv)
            out.append(f"{lv} {fmt_ci(d_all[m].mean(), mean_draws(weights, d_all, m))} (n={m.sum()})")
        print(f"{ds}: " + "; ".join(out))
    print()


def by_style_tables(weights, Q, score, asked, rec, cls):
    """Score, asking, recognition and classification by question style."""
    ds_arr = Q.index.get_level_values(0).values
    typ = Q["type"].values
    print("# Style: raw mean (subcategory-standardized mean, n); largest minus smallest standardized difference [CI]\n")
    for ds in DATASETS + ["both"]:
        dm = np.ones(len(Q), bool) if ds == "both" else ds_arr == ds
        print(f"## {ds}\n")
        for mode in ["ground_truth", "predicted", "all"]:
            for t in TYPES:
                by_style(weights, Q, score[mode], dm & (typ == t), f"score {MODE_LABEL.get(mode, mode)} {t}")
        for mode in ["ground_truth", "predicted", "no_taxonomy"]:
            for t in TYPES:
                by_style(weights, Q, asked[mode], dm & (typ == t), f"asked at least once {MODE_LABEL.get(mode, mode)} {t}")
        for t in TYPES:
            by_style(weights, Q, rec, dm & (typ == t), f"recognition (Pred) {t}")
            by_style(weights, Q, cls, dm & (typ == t), f"classification (Pred) {t}")
        print()


def style_per_system(Q, score, rec, systems):
    """Per system: ambiguous EX and recognition per style."""
    print("# Per system, both datasets: ambiguous EX (all modes) and ambiguous recognition (Pred) per style\n")
    sty = Q["style"].values
    for s in systems:
        m = Q["type"].values == "ambiguous"
        ex = {st: score["all"][s].values[m & (sty == st)].mean() * 100 for st in STYLES}
        rc = {st: np.nanmean(rec[s].values[m & (sty == st)]) * 100 for st in STYLES}
        print(f"{s}: EX " + ", ".join(f"{st} {v:.1f}" for st, v in ex.items()) + " | Rec " + ", ".join(f"{st} {v:.1f}" for st, v in rc.items()))
    print()


def style_by_subcategory(Q):
    """The styles of the questions by subcategory."""
    print("# Style by subcategory (counts, both datasets)\n")
    print(pd.crosstab(Q["sub"], Q["style"]).to_string())


def main(argv=None):
    args = parse_args(argv, writes=False)
    df = load(args.flat, args.questions_dir)
    systems = table_systems(df["system"])
    Q = df.drop_duplicates(["dataset", "qid"]).set_index(["dataset", "qid"]).sort_index()
    score = {m: wide_of(df, Q, systems, "score", m) for m in MODES + ["all"]}
    weights = row_weights(bootstrap_draws(args.flat, args.questions_dir), Q.index)
    by_difficulty(weights, Q, score, systems)
    ambiguous_minus_answerable(weights, Q, score)
    difficulty_standardized(weights, Q, score)
    gain_by_difficulty(weights, Q, score)
    asked = {m: wide_of(df, Q, systems, "asked", m) for m in MODES + ["all"]}
    rec = wide_of(df, Q, systems, "rec", "predicted")
    cls = wide_of(df, Q, systems, "cls", "predicted")
    by_style_tables(weights, Q, score, asked, rec, cls)
    style_per_system(Q, score, rec, systems)
    style_by_subcategory(Q)


if __name__ == "__main__":
    main()
