"""Where recognition and classification fail (main part, Predicted-mode classifications).

Writes confusions.md to the output folder: the type confusion matrix, the top subcategory confusions, the
per-subcategory recognition and exact-classification recall, and per-subcategory mode gains.
"""
import numpy as np
import pandas as pd

from ..common import MODE_LABEL, MODES, SUBCATEGORIES, Printer, bootstrap_draws, interval, parse_args, table_systems
from .common import DATASETS, Boot, fmt, load, save

TYPES = ["answerable", "ambiguous", "unanswerable"]


def type_confusions(P, pred, systems):
    """The type confusion matrix per dataset, and per system the shares predicted answerable."""
    P(f"## Type confusion matrix (rows = true type, columns = predicted type), pooled over {len(systems)} systems, row %\n")
    for ds in DATASETS:
        sub = pred[pred.dataset == ds]
        ct = pd.crosstab(sub.type, sub.ptype).reindex(index=TYPES, columns=TYPES, fill_value=0)
        pct = (100 * ct.div(ct.sum(axis=1), axis=0)).round(1)
        P(f"\n{ds} (n per row: {dict(ct.sum(axis=1))})\n")
        P("| true \\ predicted | " + " | ".join(TYPES) + " |")
        P("|---|---|---|---|")
        for t in TYPES:
            P(f"| {t} | " + " | ".join(f"{pct.loc[t, p]} ({ct.loc[t, p]})" for p in TYPES) + " |")
        errors = ct.values.sum() - np.trace(ct.values)
        P(f"\nRecognition errors: {errors}; ambiguous predicted as answerable: {ct.loc['ambiguous', 'answerable']} "
          f"({100 * ct.loc['ambiguous', 'answerable'] / errors:.1f}% of all type errors); unanswerable as answerable: {ct.loc['unanswerable', 'answerable']} "
          f"({100 * ct.loc['unanswerable', 'answerable'] / errors:.1f}%); predicted 'answerable' share of all predictions: {100 * (sub.ptype == 'answerable').mean():.1f}% "
          f"(true share {100 * (sub.type == 'answerable').mean():.1f}%)")

    P("\n### Per system: share of ambiguous questions predicted answerable, and of unanswerable predicted answerable (BIRD / Spider)\n")
    P("| system | amb -> ans BIRD | amb -> ans Spider | un -> ans BIRD | un -> ans Spider | ans -> other BIRD | ans -> other Spider | predicted-answerable share BIRD |")
    P("|---|---|---|---|---|---|---|---|")
    for s in systems:
        cells = []
        for t, p in [("ambiguous", "answerable"), ("unanswerable", "answerable")]:
            for ds in DATASETS:
                sub = pred[(pred.dataset == ds) & (pred.system == s) & (pred.type == t)]
                cells.append(f"{100 * (sub.ptype == p).mean():.1f}")
        for ds in DATASETS:
            sub = pred[(pred.dataset == ds) & (pred.system == s) & (pred.type == "answerable")]
            cells.append(f"{100 * (sub.ptype != 'answerable').mean():.1f}")
        sub = pred[(pred.dataset == "bird_dev") & (pred.system == s)]
        cells.append(f"{100 * (sub.ptype == 'answerable').mean():.1f}")
        P(f"| {s} | " + " | ".join(cells) + " |")


def subcategory_confusions(P, pred, systems):
    """The most frequent subcategory confusions per dataset."""
    P(f"\n## Top subcategory confusions (true -> predicted), pooled over {len(systems)} systems\n")
    for ds in DATASETS:
        sub = pred[(pred.dataset == ds) & ~pred.cls_ok]
        pairs = sub.groupby(["sub", "psub"]).size().sort_values(ascending=False)
        n_true = pred[pred.dataset == ds].groupby("sub").size()
        P(f"\n{ds}: {len(sub)} misclassifications\n")
        P("| true | predicted | n | % of all misclassifications | % of the true subcategory's conversations | systems with >= 1 |")
        P("|---|---|---|---|---|---|")
        for (a, b), n in pairs.head(12).items():
            nsys = sub[(sub["sub"] == a) & (sub.psub == b)].system.nunique()
            P(f"| {a} | {b} | {n} | {100 * n / len(sub):.1f} | {100 * n / n_true[a]:.1f} | {nsys} |")


def subcategory_recognition(P, pred, out_dir):
    """Per subcategory: type recall and exact recall in Predicted mode."""
    P("\n## Per subcategory (both datasets, pooled over systems): type recall and exact recall in Predicted mode, the most frequent wrong type, and the per-system range of type recall\n")
    P("| subcategory | type | type recall | exact recall | predicted answerable | per-system type recall min-max |")
    P("|---|---|---|---|---|---|")
    sub_rows = []
    for key in SUBCATEGORIES:
        s_ = pred[pred["sub"] == key]
        if len(s_) == 0:
            continue
        t = s_.type.iloc[0]
        per = s_.groupby("system").rec_ok.mean() * 100
        rec = dict(sub=key, type=t, rec=100 * s_.rec_ok.mean(), cls=100 * s_.cls_ok.mean(), as_ans=100 * (s_.ptype == "answerable").mean(),
                   rec_min=per.min(), rec_max=per.max(), n=len(s_))
        for ds in DATASETS:
            d_ = s_[s_.dataset == ds]
            rec[f"rec_{ds}"] = 100 * d_.rec_ok.mean()
        sub_rows.append(rec)
        P(f"| {key} | {t} | {rec['rec']:.1f} | {rec['cls']:.1f} | {rec['as_ans']:.1f} | {rec['rec_min']:.1f}-{rec['rec_max']:.1f} |")
    save(out_dir, "per_subcategory_recognition.csv", pd.DataFrame(sub_rows))


def subcategory_modes(P, B, pred, out_dir):
    """Per subcategory: the type metric in each mode and the gains."""
    P("\n## Per subcategory: the metric (EX for answerable and ambiguous, FB for unanswerable) in each mode, mean over systems, both datasets, and the gains [95% CI]\n")
    P("| subcategory | GT | Pred. | Tax.-Only | Tax.-Free | GT - Tax.-Only | Pred. - Tax.-Only | Tax.-Only - Tax.-Free | asked Tax.-Free | asked GT |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for key in SUBCATEGORIES:
        t = pred[pred["sub"] == key].type.iloc[0]
        flag = "explained" if t == "unanswerable" else "solved"
        m = lambda ds: B.qmask(ds, sub=key)
        res = {mo: B.mean(mo, flag, DATASETS, m) for mo in MODES}
        ask = {mo: B.mean(mo, "asked", DATASETS, m)[0] for mo in ["no_taxonomy", "ground_truth"]}
        g1 = res["ground_truth"][1] - res["no_category"][1]
        g2 = res["predicted"][1] - res["no_category"][1]
        g3 = res["no_category"][1] - res["no_taxonomy"][1]
        rows.append(dict(sub=key, **{MODE_LABEL[mo]: res[mo][0] for mo in MODES},
                         gt_minus_taxonly=res["ground_truth"][0] - res["no_category"][0], gt_minus_taxonly_ci=interval(g1),
                         pred_minus_taxonly=res["predicted"][0] - res["no_category"][0], pred_minus_taxonly_ci=interval(g2),
                         taxonly_minus_taxfree=res["no_category"][0] - res["no_taxonomy"][0], taxonly_minus_taxfree_ci=interval(g3)))
        P(f"| {key} | " + " | ".join(f"{res[mo][0]:.1f}" for mo in MODES)
          + f" | {fmt(res['ground_truth'][0] - res['no_category'][0], g1, True)} | {fmt(res['predicted'][0] - res['no_category'][0], g2, True)}"
          f" | {fmt(res['no_category'][0] - res['no_taxonomy'][0], g3, True)} | {ask['no_taxonomy']:.1f} | {ask['ground_truth']:.1f} |")
    save(out_dir, "per_subcategory_modes.csv", pd.DataFrame(rows))


def main(argv=None):
    args = parse_args(argv)
    df = load(args.flat)
    systems = table_systems(df.system)
    B = Boot(df, bootstrap_draws(args.flat, args.questions_dir))
    pred = df[df["mode"] == "predicted"]
    P = Printer()
    type_confusions(P, pred, systems)
    subcategory_confusions(P, pred, systems)
    subcategory_recognition(P, pred, args.output_dir)
    subcategory_modes(P, B, pred, args.output_dir)
    save(args.output_dir, "confusions.md", P.text())


if __name__ == "__main__":
    main()
