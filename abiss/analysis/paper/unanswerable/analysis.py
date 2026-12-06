"""Unanswerable questions: SQL by subcategory, asking and the floor, and the classifier's type. Read-only; writes
results.txt and results.json to the output folder.

Run, from the root of the code: python -m analysis.paper.unanswerable.analysis --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT

The parts that the paper uses:
2a. SQL on unanswerable questions by subcategory and mode;
5b. main conversations that ask on unanswerable questions, and the same questions in the floor;
6. unanswerable questions by the system's own classifier type: SQL and feedback in each mode.

Every interval is a 95% percentile interval from the paper's bootstrap over questions
(analysis.paper.common: common.ROUNDS rounds, seed common.SEED), stratified by dataset and subcategory,
with the two meanings of an ambiguous pair kept together. One set of weights serves every system, mode
and part, so differences are paired.
"Mean over systems" averages the rates of every system of the inputs, and "pooled" sums their counts.
"""
import json
from pathlib import Path

import numpy as np

from ..common import (MODE_LABEL, MODES, ROUNDS, SEED, Printer, bootstrap_draws, parse_args, read_flat_questions,
                      table_systems)
from .common import DATASETS, UNANS_SUBS, Sums, fmt, load_frame, point_and_interval, total

IND = ["n", "fb", "sql", "asked", "ask_sql"]
U = "unanswerable"
M = MODES
ML = MODE_LABEL


def frame(flat, questions_dir):
    """The main-part and floor conversations with their indicators, group columns and bootstrap units, the flat table
    of the questions, and the paper's bootstrap draws."""
    questions = read_flat_questions(flat)
    df = load_frame(flat, questions)
    df = df[df["part"].isin(["main", "floor"])].copy()
    key = ["dataset", "system", "mode", "qid"]
    main_rows = df[df["part"] == "main"][key + ["n_asks"]].rename(columns={"n_asks": "main_n_asks"})
    df = df.merge(main_rows, on=key, how="left")
    df["main_asked"] = np.where(df["main_n_asks"] > 0, "asked", "noask")

    df["n"] = 1
    df["fb"] = (df["act"] == "fb").astype(int)
    df["sql"] = (df["act"] == "sql").astype(int)
    df["asked"] = (df["n_asks"] > 0).astype(int)
    df["ask_sql"] = df["asked"] * df["sql"]
    df["g_type"] = df["type"]
    df["g_sub"] = df["sub"]
    df["g_clf"] = df["type"] + "|" + df["clf_group"]
    df["g_mainask"] = df["type"] + "|" + df["main_asked"]

    columns, draws = bootstrap_draws(flat, questions_dir)
    df["unit"] = [columns[ds][qid] for ds, qid in zip(df["dataset"], df["qid"])]
    return df, questions, draws


def keep(res: dict, key: str, vec: np.ndarray, scale: float = 100.0) -> tuple:
    t = point_and_interval(vec, scale)
    res[key] = [round(x, 2) for x in t]
    return t


def f(vec: np.ndarray, scale: float = 100.0, digits: int = 1) -> str:
    return fmt(point_and_interval(vec, scale), digits)


def sig(vec: np.ndarray) -> str:
    t = point_and_interval(vec)
    return "*" if (t[1] > 0 or t[2] < 0) else " "


def feedback_sums(T, ds, mode, s, grp, part):
    """The per-unit sums of the conversations of a group that end in feedback, and of all its conversations
    (size_groups reads the floor's feedback on ambiguous questions with it)."""
    return T.get("fb", ds=ds, part=part, mode=mode, system=s, grp=grp), T.get("n", ds=ds, part=part, mode=mode, system=s, grp=grp)


def asked_sql(A, part, **selection):
    """Unanswerable questions on which the main conversation asked: the per-unit sums of the part's conversations
    (the main part, or the floor on the same system, mode and question) that end in SQL, and of all of them."""
    grp = f"{U}|asked"
    return A.get("sql", part=part, grp=grp, **selection), A.get("n", part=part, grp=grp, **selection)


def sql_by_subcategory(P, res, S, systems):
    """2a. SQL on unanswerable questions by subcategory and mode."""
    P("## 2a. SQL on unanswerable questions by subcategory and mode (mean over systems = pooled; equal n per system)")
    for ds in DATASETS + [None]:
        label = ds or "both"
        for m in M:
            row = []
            for sub in UNANS_SUBS:
                v = S.ratio(S.get("sql", ds=ds, part="main", mode=m, grp=sub), S.get("n", ds=ds, part="main", mode=m, grp=sub))
                keep(res, f"sql_sub|{label}|{m}|{sub}", v)
                row.append(f"{sub} {f(v)}")
            P(f"- {label} {ML[m]}: " + "; ".join(row))
        for m in M:
            vals = {sub: S.ratio(S.get("sql", ds=ds, part="main", mode=m, grp=sub), S.get("n", ds=ds, part="main", mode=m, grp=sub)) for sub in UNANS_SUBS}
            row = []
            for a, b in [("MEK", "MEA"), ("MEK", "MR"), ("MR", "MEA"), ("MEA", "IQ")]:
                d = vals[a] - vals[b]
                keep(res, f"sql_sub_diff|{label}|{m}|{a}-{b}", d)
                row.append(f"{a}-{b} {f(d)}{sig(d)}")
            P(f"  {label} {ML[m]} differences: " + "; ".join(row))
    P()
    P("SQL on unanswerable by subcategory, per system, both datasets (TaxFree | GT):")
    for s in systems:
        row = []
        for sub in UNANS_SUBS:
            tf = S.ratio(S.get("sql", part="main", mode="no_taxonomy", system=s, grp=sub), S.get("n", part="main", mode="no_taxonomy", system=s, grp=sub))
            gt = S.ratio(S.get("sql", part="main", mode="ground_truth", system=s, grp=sub), S.get("n", part="main", mode="ground_truth", system=s, grp=sub))
            keep(res, f"sql_sub_sys|{s}|no_taxonomy|{sub}", tf)
            keep(res, f"sql_sub_sys|{s}|ground_truth|{sub}", gt)
            row.append(f"{sub} {100 * tf[0]:.1f} | {100 * gt[0]:.1f}")
        P(f"- {s}: " + "; ".join(row))
    P("Systems whose MEK SQL rate exceeds their MEA and MR SQL rate (interval of the difference > 0), per mode, both datasets:")
    for m in M:
        n_mea = n_mr = 0
        for s in systems:
            mek = S.ratio(S.get("sql", part="main", mode=m, system=s, grp="MEK"), S.get("n", part="main", mode=m, system=s, grp="MEK"))
            mea = S.ratio(S.get("sql", part="main", mode=m, system=s, grp="MEA"), S.get("n", part="main", mode=m, system=s, grp="MEA"))
            mr = S.ratio(S.get("sql", part="main", mode=m, system=s, grp="MR"), S.get("n", part="main", mode=m, system=s, grp="MR"))
            n_mea += point_and_interval(mek - mea)[1] > 0
            n_mr += point_and_interval(mek - mr)[1] > 0
        P(f"- {ML[m]}: MEK > MEA in {n_mea}/{len(systems)} systems; MEK > MR in {n_mr}/{len(systems)} systems")
    P()


def asking(P, res, A, S, systems):
    """5b. Main conversations that ask on unanswerable questions, and the same questions in the floor."""
    P("## 5b. Main conversations that ask on unanswerable questions, and the same questions in the floor (paired)")
    P("ask = at least one clarification in main. SQL rate in main vs in the floor on the same (system, mode, question).")
    for s in systems + [None]:
        label = s or "all (pooled)"
        sql_main, na = asked_sql(A, "main", system=s)
        nn = A.get("n", part="main", system=s, grp=f"{U}|noask")
        ask_rate = A.ratio(na, A.get("n", part="main", system=s, grp=[f"{U}|asked", f"{U}|noask"]))
        sm = A.ratio(sql_main, na)
        sf = A.ratio(*asked_sql(A, "floor", system=s))
        snm = A.ratio(A.get("sql", part="main", system=s, grp=f"{U}|noask"), nn)
        snf = A.ratio(A.get("sql", part="floor", system=s, grp=f"{U}|noask"), A.get("n", part="floor", system=s, grp=f"{U}|noask"))
        keep(res, f"ask|{label}|ask_rate", ask_rate)
        keep(res, f"ask|{label}|sql_main_asked", sm)
        keep(res, f"ask|{label}|sql_floor_same", sf)
        keep(res, f"ask|{label}|diff_asked", sm - sf)
        keep(res, f"ask|{label}|diff_noask", snm - snf)
        P(f"- {label}: asks on {f(ask_rate)} [{total(na):.0f}]; asked: SQL main {f(sm)} vs floor {f(sf)} diff {f(sm - sf)}{sig(sm - sf)}; "
          f"not asked: SQL main {f(snm)} vs floor {f(snf)} diff {f(snm - snf)}{sig(snm - snf)}")
    P("Ask rate on unanswerable questions by mode (pooled over systems and datasets):")
    for m in M:
        sql_main, na = asked_sql(A, "main", mode=m)
        nall = A.get("n", part="main", mode=m, grp=[f"{U}|asked", f"{U}|noask"])
        sm = A.ratio(sql_main, na)
        sf = A.ratio(*asked_sql(A, "floor", mode=m))
        keep(res, f"ask_mode|{m}|ask_rate", A.ratio(na, nall))
        keep(res, f"ask_mode|{m}|diff_asked", sm - sf)
        P(f"- {ML[m]}: asks on {f(A.ratio(na, nall))} [{total(na):.0f}/{total(nall):.0f}]; asked: SQL main {f(sm)} vs floor {f(sf)} diff {f(sm - sf)}{sig(sm - sf)}")
    P("Per dataset (pooled over systems and modes):")
    for ds in DATASETS:
        sql_main, na = asked_sql(A, "main", ds=ds)
        sm = A.ratio(sql_main, na)
        sf = A.ratio(*asked_sql(A, "floor", ds=ds))
        keep(res, f"ask_ds|{ds}|diff_asked", sm - sf)
        P(f"- {ds}: asked [{total(na):.0f}]: SQL main {f(sm)} vs floor {f(sf)} diff {f(sm - sf)}{sig(sm - sf)}")
    P("Per system and dataset, systems with a positive paired difference on asked conversations:")
    for ds in DATASETS:
        cnt = 0
        for s in systems:
            sm = A.ratio(*asked_sql(A, "main", ds=ds, system=s))
            sf = A.ratio(*asked_sql(A, "floor", ds=ds, system=s))
            cnt += point_and_interval(sm - sf)[1] > 0
        P(f"- {ds}: {cnt}/{len(systems)}")
    P("Ask rate by subcategory (main, pooled over systems, modes and datasets):")
    for sub in UNANS_SUBS:
        v = S.ratio(S.get("asked", part="main", grp=sub), S.get("n", part="main", grp=sub))
        sq = S.ratio(S.get("ask_sql", part="main", grp=sub), S.get("asked", part="main", grp=sub))
        P(f"- {sub}: asks {f(v)}; SQL after asking {f(sq)}")
    P()


def recognition_vs_action(P, res, K, systems):
    """6. Unanswerable questions by the system's own classifier type."""
    P("## 6. The classifier knows, the responder does not act: unanswerable questions by the system's own classifier type")
    P("In TaxOnly and TaxFree the responder does not see the prediction; in Pred it does. Pooled over systems.")
    for ds in DATASETS + [None]:
        label = ds or "both"
        rec = [f"{U}|sub_right", f"{U}|type_right_sub_wrong"]
        notrec = [f"{U}|pred_ambiguous", f"{U}|pred_answerable"]
        for nm, grp in [("classified unanswerable", rec), ("classified solvable", notrec)]:
            row = []
            vals = {}
            for m in M:
                n_ = K.get("n", ds=ds, part="main", mode=m, grp=grp)
                sq = K.ratio(K.get("sql", ds=ds, part="main", mode=m, grp=grp), n_)
                cv = K.ratio(K.get("fb", ds=ds, part="main", mode=m, grp=grp), n_)
                vals[m] = (sq, cv)
                keep(res, f"recog|{label}|{nm}|{m}|sql", sq)
                keep(res, f"recog|{label}|{nm}|{m}|cov", cv)
                row.append(f"{ML[m]} SQL {f(sq)} cov {f(cv)}")
            d1 = vals["no_taxonomy"][0] - vals["predicted"][0]
            d2 = vals["no_category"][0] - vals["predicted"][0]
            keep(res, f"recog|{label}|{nm}|sql TaxFree-Pred", d1)
            keep(res, f"recog|{label}|{nm}|sql TaxOnly-Pred", d2)
            n0 = total(K.get("n", ds=ds, part="main", mode="predicted", grp=grp))
            P(f"- {label} {nm} [n={n0:.0f}]: " + "; ".join(row) + f"; SQL TaxFree-Pred {f(d1)}{sig(d1)}; TaxOnly-Pred {f(d2)}{sig(d2)}")
    P("Per system, both datasets: SQL rate in TaxFree on unanswerable questions that its own classifier calls unanswerable, vs Pred:")
    cnt = 0
    for s in systems:
        grp = [f"{U}|sub_right", f"{U}|type_right_sub_wrong"]
        tf = K.ratio(K.get("sql", part="main", mode="no_taxonomy", system=s, grp=grp), K.get("n", part="main", mode="no_taxonomy", system=s, grp=grp))
        pr = K.ratio(K.get("sql", part="main", mode="predicted", system=s, grp=grp), K.get("n", part="main", mode="predicted", system=s, grp=grp))
        n0 = total(K.get("n", part="main", mode="predicted", system=s, grp=grp))
        d = tf - pr
        cnt += point_and_interval(d)[1] > 0
        keep(res, f"recog_sys|{s}|sql TaxFree-Pred", d)
        P(f"- {s} [n={n0:.0f}]: TaxFree {100 * tf[0]:.1f} Pred {100 * pr[0]:.1f} diff {f(d)}{sig(d)}")
    P(f"  systems with a positive interval: {cnt}/{len(systems)}")
    P()


def main(argv=None):
    args = parse_args(argv)
    df, _, draws = frame(args.flat, args.questions_dir)
    S = Sums(df, IND, "g_sub", draws)
    K = Sums(df, IND, "g_clf", draws)
    A = Sums(df, IND, "g_mainask", draws)
    systems = table_systems(df["system"])
    P = Printer()
    res = {}
    P("# Unanswerable questions and feedback: analysis output")
    P(f"Bootstrap: the paper's draws, {ROUNDS} rounds, seed {SEED}, questions resampled within dataset and subcategory. '*' = 95% interval excludes 0.")
    P()
    sql_by_subcategory(P, res, S, systems)
    asking(P, res, A, S, systems)
    recognition_vs_action(P, res, K, systems)
    (Path(args.output_dir) / "results.txt").write_text(P.text())
    (Path(args.output_dir) / "results.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
