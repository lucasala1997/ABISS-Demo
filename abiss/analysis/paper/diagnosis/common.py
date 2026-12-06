"""Loading and paired statistics of the diagnosis analysis.

Data (read-only):
- conversations.jsonl.gz and questions.json.gz, written by analysis.paper.flatten
- the generated question files {dataset}_three_models.json, from which the scripts build the bootstrap draws
  (analysis.paper.common.bootstrap_draws)

Metric rules follow analysis/results/metrics.py:
EX, FB, Rec. and Cls. are the share of True among the non-null flags of one run
(system, dataset, mode); averages over systems are plain means of unrounded per-run values.

Bootstrap: the paper's draws (analysis.paper.common), which resample the questions inside each
dataset and subcategory and keep the two meanings of an ambiguous pair together.
"""
import json
import os

import numpy as np
import pandas as pd

from ..common import (DATASETS, SYSTEM_NAMES, interval, question_type, ratio_of_sums, read_conversations,
                      read_flat_questions, subcategory, table_systems)


def first_action(turns: list[dict]) -> str:
    """Action of the first turn, with the order of metrics.response_action: sql, feedback, clarification."""
    if not turns:
        return "none"
    t = turns[0]
    if t["sql"] is not None:
        return "sql"
    if t["fb"] is not None:
        return "fb"
    if t["q"] is not None:
        return "clar"
    return "none"


def load(flat, part: str = "main") -> pd.DataFrame:
    """One row per conversation of one part, with the derived columns, from the flat tables in the folder flat."""
    questions = read_flat_questions(flat)
    rows = []
    for r in read_conversations(flat, part):
        q = questions[f"{r['dataset']}|{r['qid']}"]
        pc = r["predicted_category"]
        turns = r["turns"]
        n_clar = sum(1 for t in turns if t["q"] is not None)
        rows.append({
            "dataset": r["dataset"],
            "system": SYSTEM_NAMES[r["system"]],
            "mode": r["mode"],
            "qid": r["qid"],
            "type": question_type(q["category"]),
            "sub": subcategory(q["category"]),
            "ptype": question_type(pc) if pc else None,
            "psub": subcategory(pc) if pc else None,
            # Correctness of the system's own classification. The classification phase runs once
            # per question, and every mode's conversation carries the same prediction, so these two
            # columns are defined in every mode (the official Rec./Cls. flags only in Predicted). A
            # question without a prediction, whose classification the system declined, counts as
            # wrong in both, as in the benchmark's Rec. and Cls.
            "rec_ok": (question_type(pc) == question_type(q["category"])) if pc else False,
            "cls_ok": (pc == q["category"]) if pc else False,
            "recognition": r["recognition"],
            "classification": r["classification"],
            "solved": r["solved"],
            "explained": r["explained"],
            "final": "sql" if r["predicted_sql"] is not None else ("fb" if r["predicted_feedback"] is not None else "none"),
            "first": first_action(turns),
            "n_clar": n_clar,
            "asked": n_clar > 0,
        })
    df = pd.DataFrame(rows)
    # Derived boolean columns, usable as flags in Boot.pooled
    df["final_fb"] = df.final == "fb"
    df["final_sql"] = df.final == "sql"
    # Implicit type of the dialogue: the type that the first action treats the question as
    expected = {"answerable": "sql", "ambiguous": "clar", "unanswerable": "fb"}
    df["implicit_ok"] = df["first"] == df.type.map(expected)
    # The feedback on an unanswerable question was accepted (None when the system gave none)
    df["fb_accepted"] = np.where(df.final_fb & (df.type == "unanswerable"), df.explained, None)
    return df


def classification_outcome(pred: pd.DataFrame) -> np.ndarray:
    """The outcome of a system's classification of each question: 'exact', 'other subcategory', or 'as <type>' for a
    wrong type. A declined classification has no predicted type and gets 'as None'."""
    return np.where(pred.cls_ok, "exact", np.where(pred.rec_ok, "other subcategory", "as " + pred.ptype.astype(str)))


def flag_rate(series: pd.Series) -> tuple[float | None, int, int]:
    valid = series.dropna()
    n = len(valid)
    k = int(valid.astype(bool).sum())
    return (100 * k / n if n else None), k, n


# ---------------------------------------------------------------- bootstrap
class Boot:
    """The paper's bootstrap draws per dataset, shared by every statistic so that comparisons are paired.

    runs[(dataset, system, mode)] is that run's frame indexed by qid in a fixed order, so that a
    boolean mask over the qids of one dataset applies to every run of that dataset. A question's
    count in a round is the count of its unit, so both meanings of an ambiguous pair move together.
    """

    def __init__(self, df: pd.DataFrame, draws: tuple[dict, dict]):
        self.systems = table_systems(df.system)
        columns, self.weights = draws
        self.qids, self.units, self.questions = {}, {}, {}
        for ds in DATASETS:
            sub = df[df.dataset == ds][["qid", "type", "sub"]]
            sub = sub.drop_duplicates("qid").sort_values("qid").set_index("qid")
            self.qids[ds] = sub.index
            self.questions[ds] = sub
            self.units[ds] = np.array([columns[ds][qid] for qid in sub.index])
        self.runs = {}
        for (ds, s, m), g in df.groupby(["dataset", "system", "mode"]):
            g = g.set_index("qid").reindex(self.qids[ds])
            assert g.system.notna().all()
            self.runs[(ds, s, m)] = g

    def unit_sums(self, ds: str, values: np.ndarray) -> np.ndarray:
        """Per-unit sums of per-question values over a dataset's qids."""
        return np.bincount(self.units[ds], weights=values, minlength=self.weights[ds].shape[1])

    def pooled(self, items):
        """Rate of a flag pooled over items; each item is (dataset, system, mode, flag, mask).

        mask is None or a boolean array over the dataset's qids. Null flags are left out, as in
        metrics.flag_rate. Returns (point, draws, numerator, denominator).
        """
        num, den = {}, {}
        for ds, s, m, flag, mask in items:
            col = self.runs[(ds, s, m)][flag]
            valid = col.notna().to_numpy()
            if mask is not None:
                valid = valid & np.asarray(mask, dtype=bool)
            v = (col.fillna(False).astype(bool).to_numpy() & valid).astype(np.float64)
            num[ds] = num.get(ds, 0) + self.unit_sums(ds, v)
            den[ds] = den.get(ds, 0) + self.unit_sums(ds, valid.astype(np.float64))
        point, draws = ratio_of_sums({ds: self.weights[ds] for ds in num}, num, den, scale=100)
        return point, draws, int(sum(n.sum() for n in num.values())), int(sum(d.sum() for d in den.values()))

    def run(self, s, m, flag, datasets=DATASETS, mask=None):
        """One system's rate in one mode, pooled over datasets; mask is a function ds -> array or None."""
        return self.pooled([(ds, s, m, flag, mask(ds) if mask else None) for ds in datasets])

    def mean(self, m, flag, datasets=DATASETS, mask=None, systems=None):
        """Plain mean over systems of per-system rates (pooled over datasets per system first)."""
        res = [self.run(s, m, flag, datasets, mask) for s in systems or self.systems]
        points = np.array([r[0] for r in res])
        draws = np.vstack([r[1] for r in res])
        return float(np.nanmean(points)), np.nanmean(draws, axis=0), res

    def of_type(self, t):
        """The mask function of the questions of one type, for run, mean and pooled."""
        return lambda ds: self.qmask(ds, type=t)

    def qmask(self, ds, **conds):
        """Boolean mask over a dataset's qids from question columns, e.g. type='ambiguous'."""
        q = self.questions[ds]
        mask = np.ones(len(q), dtype=bool)
        for k, v in conds.items():
            mask = mask & (q[k] == v).to_numpy()
        return mask


def fmt(point: float, draws=None, sign: bool = False) -> str:
    f = "{:+.1f}" if sign else "{:.1f}"
    if draws is None:
        return f.format(point)
    lo, hi = interval(draws)
    return f"{f.format(point)} [{f.format(lo)}, {f.format(hi)}]"


def excludes_zero(draws) -> int:
    """+1 if the 95% interval is above zero, -1 if below, 0 otherwise."""
    lo, hi = interval(draws)
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def save(out_dir, name: str, obj) -> None:
    path = os.path.join(out_dir, name)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(path, index=False)
    else:
        with open(path, "w") as fh:
            if isinstance(obj, str):
                fh.write(obj)
            else:
                json.dump(obj, fh, indent=1, default=float)
