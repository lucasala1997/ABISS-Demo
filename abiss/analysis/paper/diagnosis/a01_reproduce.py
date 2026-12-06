"""Reproduce the per-run metrics of the main part and the means over systems.

Writes per_run.csv and means.csv to the output folder. Also checks, in Predicted mode, that
rec_ok and cls_ok, which the diagnosis builds from the predicted category, equal the official
Rec. and Cls. flags.
"""
import pandas as pd

from ..common import MODES, parse_args, table_systems
from .common import DATASETS, flag_rate, load, save


def main(argv=None):
    args = parse_args(argv, questions_dir=False)
    df = load(args.flat)
    systems = table_systems(df.system)
    rows = []
    for ds in DATASETS:
        for s in systems:
            for m in MODES:
                sub = df[(df.dataset == ds) & (df.system == s) & (df["mode"] == m)]
                rec = dict(dataset=ds, system=s, mode=m, n=len(sub))
                for name, frame, flag in [
                    ("ex_ans", sub[sub.type == "answerable"], "solved"),
                    ("ex_amb", sub[sub.type == "ambiguous"], "solved"),
                    ("ex_all", sub, "solved"),
                    ("fb", sub, "explained"),
                    ("rec", sub if m == "predicted" else sub.iloc[0:0], "recognition"),
                    ("cls", sub if m == "predicted" else sub.iloc[0:0], "classification"),
                ]:
                    v, k, n = flag_rate(frame[flag])
                    rec[name] = v
                    rec[name + "_k"] = k
                    rec[name + "_n"] = n
                un = sub[sub.type == "unanswerable"]
                rec["sql_on_un"] = 100 * (un.final == "sql").mean()
                rows.append(rec)
    per_run = pd.DataFrame(rows)
    save(args.output_dir, "per_run.csv", per_run)

    means = per_run.groupby(["dataset", "mode"])[["ex_ans", "ex_amb", "fb", "sql_on_un", "rec", "cls"]].mean().round(1)
    means = means.reindex(pd.MultiIndex.from_product([DATASETS, MODES]))
    print(means)
    save(args.output_dir, "means.csv", means.reset_index())

    # Rec./Cls. computed from rec_ok/cls_ok in Predicted mode equal the official flags
    pred = df[df["mode"] == "predicted"]
    assert (pred.rec_ok == pred.recognition.astype(bool)).all()
    assert (pred.cls_ok == pred.classification.astype(bool)).all()
    print("rec_ok/cls_ok equal the official flags in Predicted mode")


if __name__ == "__main__":
    main()
