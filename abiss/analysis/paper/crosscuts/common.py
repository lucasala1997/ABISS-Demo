"""The table and the bootstrap of the cross-cut analyses.

All inputs are read-only. The loader builds one row per main-part conversation, with the
question's type, subcategory, database, writer, style and difficulty, and the outcome flags
that the analyses need. The score follows subcategory_metrics of analysis/results/metrics.py:
EX (solved) for answerable and ambiguous questions, FB (explained) for unanswerable ones.
Neither flag is null on its own type.
The names, the labels and the bootstrap draws come from analysis.paper.common.
"""
import numpy as np
import pandas as pd

from ..common import (SYSTEM_NAMES, interval, question_type, ratio_of_sums, read_conversations, read_flat_questions,
                      read_question_files, subcategory)


def load_questions(flat, questions_dir):
    """One row per evaluated question, from the flat tables in the folder flat and the generated question files in
    questions_dir."""
    questions = read_flat_questions(flat)
    meta = read_question_files(questions_dir)
    rows = []
    for key, q in questions.items():
        ds, qid = key.split("|")
        m = meta[key]
        assert m["question"] == q["question"], key
        cat = q["category"]
        rows.append({
            "dataset": ds, "qid": qid,
            "type": question_type(cat), "sub": subcategory(cat),
            "db_id": q["db_id"], "writer": SYSTEM_NAMES[m["generator_model"]],
            "style": m["question_style"], "diff": m["question_difficulty"],
            "req_diff": m["requested_difficulty"],
        })
    return pd.DataFrame(rows)


def load(flat, questions_dir):
    """One row per main-part conversation, joined with the question table."""
    qdf = load_questions(flat, questions_dir).set_index(["dataset", "qid"])
    rows = []
    for r in read_conversations(flat, "main"):
        turns = r["turns"]
        rows.append({
            "dataset": r["dataset"], "qid": r["qid"], "system": SYSTEM_NAMES[r["system"]], "mode": r["mode"],
            "solved": r["solved"], "explained": r["explained"], "ex_status": r["ex_status"],
            "rec": r["recognition"], "cls": r["classification"],
            "n_turns": len(turns),
            "asked": any(t["q"] for t in turns),
            "length_hit": any(t["finish"] == "length" for t in turns),
            "forced": any(t["forced"] for t in turns),
            "copied": any(t["status"] == "copied" for t in turns),
            "n_copied": sum(1 for t in turns if t["status"] == "copied"),
            "gave_sql": r["predicted_sql"] is not None and r["predicted_sql"] != "",
            "gave_fb": r["predicted_feedback"] is not None and r["predicted_feedback"] != "",
        })
    df = pd.DataFrame(rows).join(qdf, on=["dataset", "qid"])
    df["score"] = np.where(df["type"] == "unanswerable", df["explained"], df["solved"]).astype(float)
    df["budget_hit"] = df["length_hit"] | df["forced"]
    df["ex_err"] = df["ex_status"].isin(["error", "timeout"])
    return df


def row_weights(draws, keys) -> np.ndarray:
    """The paper's bootstrap draws (analysis.paper.common.bootstrap_draws) over the rows of a question table.

    keys are the rows' (dataset, qid). weights[b, i] is how often the unit of row i is drawn in round b, so the two
    meanings of an ambiguous pair move together and every subcategory of a dataset keeps its number of units. Every
    statistic uses the same weights, so a comparison of two groups of questions is paired where they share units.
    """
    columns, weights = draws
    return np.column_stack([weights[ds][:, columns[ds][qid]] for ds, qid in keys])


def mean_draws(weights, values, mask=None):
    """Per-round weighted mean of values over the rows in mask, leaving out NaN values."""
    values = np.asarray(values, dtype=float)
    use = ~np.isnan(values) if mask is None else np.asarray(mask, dtype=bool) & ~np.isnan(values)
    return ratio_of_sums({"rows": weights}, {"rows": np.where(use, values, 0.0)}, {"rows": use.astype(float)})[1]


def cell_draws(weights, values, mask):
    """The per-round mean of the values over the rows in mask, 0 in a round that draws none of them, and the per-round
    number of drawn rows."""
    drawn = weights[:, mask].sum(axis=1)
    mean = ratio_of_sums({"rows": weights[:, mask]}, {"rows": values[mask]}, {"rows": np.ones(mask.sum())})[1]
    return np.where(drawn > 0, mean, 0), drawn


def standardized_mean(weights, values, group, scope, cells):
    """The mean of the values over the rows of a group, standardized to the scope's mix of cells, and its per-round
    values. Each cell where the group has rows enters with the group's mean in the cell, weighted by the cell's number
    of rows in the scope; a round leaves out the cells whose group rows it does not draw, and reads NaN values as 0."""
    filled = np.nan_to_num(values)
    num = den = 0.0
    dn = np.zeros(weights.shape[0])
    dd = np.zeros(weights.shape[0])
    for c in np.unique(cells[scope]):
        cm = scope & (cells == c)
        cg = cm & group
        if cg.sum() == 0:
            continue
        num += values[cg].mean() * cm.sum()
        den += cm.sum()
        mean, drawn = cell_draws(weights, filled, cg)
        dn += mean * cm.sum()
        dd += np.where(drawn > 0, cm.sum(), 0)
    return num / den, dn / dd


def fmt_ci(point, dist, digits=1):
    lo, hi = interval(dist)
    return f"{point:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def fmt_pct_ci(point, dist, digits=1):
    lo, hi = interval(dist)
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
