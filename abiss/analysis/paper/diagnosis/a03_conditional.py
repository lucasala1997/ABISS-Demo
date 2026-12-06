"""What a system's own classification does to the dialogue (main part).

The classification phase runs once per question and system, and every mode's conversation carries
the same prediction. When the prediction equals the gold category, the Predicted-mode prompt equals
the Ground Truth prompt, so the GT-minus-Predicted gap can only come from misclassified questions.
This script partitions each system's questions by the outcome of its own classification and compares
all four modes on the same questions, pooled over the systems (each system has the same number
of questions of a type, so a pooled rate equals the mean of the per-system rates over the full type;
inside a partition it weights systems by how many questions they put there). The outcomes are 'exact', 'other
subcategory' and 'as <type>' (diagnosis.common.classification_outcome). A declined classification has no predicted
type, so it is in no outcome's rows, and only the 'all' rows count it.

Writes conditional.md and conditional.csv to the output folder.
"""
import pandas as pd

from ..common import MODE_LABEL, MODES, Printer, bootstrap_draws, interval, parse_args, table_systems
from .common import DATASETS, Boot, classification_outcome, excludes_zero, fmt, load, save

FLAG = {"answerable": "solved", "ambiguous": "solved", "unanswerable": "explained"}
NAME = {"answerable": "EX", "ambiguous": "EX", "unanswerable": "FB"}


def mask(B, outcomes, ds, s, t, part):
    """The questions of type t of a dataset, and with part other than 'all' those whose classification by system s
    has that outcome."""
    q = B.questions[ds]
    m = (q.type == t).to_numpy().copy()
    if part != "all":
        m &= (outcomes[ds][s] == part)
    return m


def pooled(B, outcomes, systems, ds_list, t, part, mode, flag=None):
    flag = flag or FLAG[t]
    return B.pooled([(ds, s, mode, flag, mask(B, outcomes, ds, s, t, part)) for ds in ds_list for s in systems])


def by_outcome(P, B, outcomes, systems, out_dir):
    """Per type and dataset, the type metric in each mode by the outcome of the system's own classification, and each outcome's contribution to the gaps."""
    rows = []
    for t in ["ambiguous", "unanswerable", "answerable"]:
        for dk, dl in [("bird", ["bird_dev"]), ("spider", ["spider_test"]), ("both", DATASETS)]:
            P(f"\n## {t} questions, {dk}: {NAME[t]} by the outcome of the system's own classification (pooled over {len(systems)} systems)\n")
            P("| outcome | conversations per mode | share | GT | Pred. | Tax.-Only | Tax.-Free | Pred. - GT [95% CI] | Pred. - Tax.-Only [95% CI] | systems Pred.<Tax.-Only sig. / n.s. / Pred.>Tax.-Only sig. |")
            P("|---|---|---|---|---|---|---|---|---|---|")
            total = sum(mask(B, outcomes, ds, s, t, "all").sum() for ds in dl for s in systems)
            parts = ["all", "exact", "other subcategory"] + [f"as {x}" for x in ["answerable", "ambiguous", "unanswerable"] if x != t]
            for part in parts:
                res = {m: pooled(B, outcomes, systems, dl, t, part, m) for m in MODES}
                n = res["predicted"][3]
                if n == 0:
                    continue
                d_gt = res["predicted"][1] - res["ground_truth"][1]
                d_to = res["predicted"][1] - res["no_category"][1]
                # per-system significance of Pred. - Tax.-Only within this partition
                signs = []
                for s in systems:
                    a = pooled(B, outcomes, [s], dl, t, part, "predicted")
                    b = pooled(B, outcomes, [s], dl, t, part, "no_category")
                    if a[3] >= 20:
                        signs.append(excludes_zero(a[1] - b[1]))
                rec = dict(type=t, data=dk, outcome=part, n=n, share=100 * n / total,
                           **{MODE_LABEL[m]: res[m][0] for m in MODES},
                           pred_minus_gt=res["predicted"][0] - res["ground_truth"][0], pred_minus_gt_ci=interval(d_gt),
                           pred_minus_taxonly=res["predicted"][0] - res["no_category"][0], pred_minus_taxonly_ci=interval(d_to))
                rows.append(rec)
                P(f"| {part} | {n} | {100 * n / total:.1f} | " + " | ".join(f"{res[m][0]:.1f}" for m in MODES)
                  + f" | {fmt(rec['pred_minus_gt'], d_gt, True)} | {fmt(rec['pred_minus_taxonly'], d_to, True)} | "
                  f"{signs.count(-1)} / {signs.count(0)} / {signs.count(1)} (of {len(signs)} with n>=20) |")

            # contribution of each partition to the overall GT - Pred. and Tax.-Only - Pred. gaps (points of the type metric)
            P("\nContribution of each outcome to the gaps (share x within-outcome difference, points):\n")
            P("| outcome | GT - Pred. | Tax.-Only - Pred. |")
            P("|---|---|---|")
            for part in parts[1:]:
                r = next((x for x in rows if x["type"] == t and x["data"] == dk and x["outcome"] == part), None)
                if r is None:
                    continue
                P(f"| {part} | {r['share'] / 100 * (-r['pred_minus_gt']):+.2f} | {r['share'] / 100 * (-r['pred_minus_taxonly']):+.2f} |")

    save(out_dir, "conditional.csv", pd.DataFrame(rows))


def behaviour(P, B, outcomes, systems):
    """Asking, feedback and SQL in each outcome."""
    P("\n## Behaviour by outcome (both datasets, pooled over systems): share of conversations with at least one clarification (asked) and share ending in feedback (fb)\n")
    P("| type | outcome | n per mode | asked GT | asked Pred. | asked Tax.-Only | asked Tax.-Free | fb GT | fb Pred. | fb Tax.-Only | fb Tax.-Free | sql GT | sql Pred. | sql Tax.-Only |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in ["ambiguous", "unanswerable", "answerable"]:
        parts = ["all", "exact", "other subcategory"] + [f"as {x}" for x in ["answerable", "ambiguous", "unanswerable"] if x != t]
        for part in parts:
            cells = {}
            for flag in ["asked", "final_fb", "final_sql"]:
                for m in MODES:
                    cells[(flag, m)] = pooled(B, outcomes, systems, DATASETS, t, part, m, flag=flag)
            n = cells[("asked", "predicted")][3]
            if n == 0:
                continue
            P(f"| {t} | {part} | {n} | " + " | ".join(f"{cells[('asked', m)][0]:.1f}" for m in MODES) + " | "
              + " | ".join(f"{cells[('final_fb', m)][0]:.1f}" for m in MODES) + " | "
              + " | ".join(f"{cells[('final_sql', m)][0]:.1f}" for m in ["ground_truth", "predicted", "no_category"]) + " |")


def feedback_acceptance(P, B, systems):
    """Unanswerable questions: feedback given and accepted, pooled over the systems."""
    P("\n## Unanswerable questions: FB = (share with feedback) x (share of that feedback the graders accept), pooled over systems\n")
    P("| data | mode | feedback given | accepted given feedback | FB_un | SQL given | clarification asked |")
    P("|---|---|---|---|---|---|---|")
    for dk, dl in [("bird", ["bird_dev"]), ("spider", ["spider_test"])]:
        for m in MODES:
            given = B.pooled([(ds, s, m, "final_fb", B.qmask(ds, type="unanswerable")) for ds in dl for s in systems])
            acc = B.pooled([(ds, s, m, "fb_accepted", B.qmask(ds, type="unanswerable")) for ds in dl for s in systems])
            fb = B.pooled([(ds, s, m, "explained", B.qmask(ds, type="unanswerable")) for ds in dl for s in systems])
            sql = B.pooled([(ds, s, m, "final_sql", B.qmask(ds, type="unanswerable")) for ds in dl for s in systems])
            ask = B.pooled([(ds, s, m, "asked", B.qmask(ds, type="unanswerable")) for ds in dl for s in systems])
            P(f"| {dk} | {MODE_LABEL[m]} | {fmt(given[0], given[1])} | {fmt(acc[0], acc[1])} ({acc[2]}/{acc[3]}) | {fb[0]:.1f} | {sql[0]:.1f} | {ask[0]:.1f} |")


def main(argv=None):
    args = parse_args(argv)
    df = load(args.flat)
    systems = table_systems(df.system)
    B = Boot(df, bootstrap_draws(args.flat, args.questions_dir))
    outcomes = {ds: {s: classification_outcome(B.runs[(ds, s, "predicted")]) for s in systems} for ds in DATASETS}
    P = Printer()
    by_outcome(P, B, outcomes, systems, args.output_dir)
    behaviour(P, B, outcomes, systems)
    feedback_acceptance(P, B, systems)
    save(args.output_dir, "conditional.md", P.text())


if __name__ == "__main__":
    main()
