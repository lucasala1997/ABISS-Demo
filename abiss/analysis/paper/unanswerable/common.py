"""Loading and bootstrap code for the analysis of unanswerable questions and feedback.

Read-only: the inputs are the tables that analysis.paper.flatten writes. analysis.py and
exec_unans_sql.py import this module.

Definitions (as in analysis/results/metrics.py):
- The final action of a conversation is "sql" when predicted_sql is set, "fb" when
  predicted_feedback is set, and "none" otherwise.

The bootstrap uses the paper's draws (analysis.paper.common): the questions are resampled inside
each dataset and subcategory, and the two meanings of an ambiguous pair (q_x_0 and q_x_1) form one
unit. The same draws apply to every system, mode and part, so every difference is paired on the
same questions.
"""
import numpy as np
import pandas as pd

from ..common import DATASETS, SYSTEM_NAMES, interval, question_type, ratio_of_sums, read_conversations, subcategory

SUB_SHORT = {
    ("Improper Question", None): "IQ",
    ("Missing External Knowledge", None): "MEK",
    ("Missing Schema Elements", "Missing Entities or Attributes"): "MEA",
    ("Missing Schema Elements", "Missing Relationships"): "MR",
}
UNANS_SUBS = ["IQ", "MEK", "MEA", "MR"]


def subcat(category: dict) -> str:
    """The short name of an unanswerable subcategory, or the shared label of any other one."""
    return SUB_SHORT.get((category["name"], category.get("subname")), subcategory(category))


def load_frame(flat, questions: dict) -> pd.DataFrame:
    """One row per conversation of the flat tables in the folder flat, with the derived columns used by the analysis;
    questions is the flat table of the questions."""
    records = []
    for r in read_conversations(flat):
        q = questions[r["dataset"] + "|" + r["qid"]]
        cat = q["category"]
        asks = [t for t in r["turns"] if t["q"] is not None]
        act = "sql" if r["predicted_sql"] is not None else ("fb" if r["predicted_feedback"] is not None else "none")
        pc = r["predicted_category"]
        records.append({
            "part": r["part"], "dataset": r["dataset"], "system": SYSTEM_NAMES[r["system"]], "mode": r["mode"],
            "qid": r["qid"], "type": question_type(cat), "sub": subcat(cat),
            "act": act, "n_asks": len(asks),
            "row_pred_type": question_type(pc) if pc else None,
            "row_pred_sub": subcat(pc) if pc else None,
            "sql": r["predicted_sql"],
        })
    df = pd.DataFrame.from_records(records)
    # The classifier's own output for (dataset, system, question): the predicted category of the
    # Predicted-mode conversation. The same prediction is stored on the Taxonomy-Only and
    # Taxonomy-Free rows, where the response prompt does not show it.
    clf = df[(df["part"] == "main") & (df["mode"] == "predicted")][["dataset", "system", "qid", "row_pred_type", "row_pred_sub"]]
    clf = clf.rename(columns={"row_pred_type": "clf_type", "row_pred_sub": "clf_sub"})
    df = df.merge(clf, on=["dataset", "system", "qid"], how="left")
    df["clf_group"] = np.where(df["clf_sub"] == df["sub"], "sub_right",
                       np.where(df["clf_type"] == df["type"], "type_right_sub_wrong",
                                "pred_" + df["clf_type"].astype(str)))
    return df


DIMS = ["ind", "part", "mode", "system", "grp"]


class Sums:
    """Per-unit sums of 0/1 indicators of a table's conversations, by part, mode, system and a group column, with the
    paper's bootstrap weights (weights[dataset] is the dataset's (rounds, units) matrix).

    `get(ind, ds, part, mode, system, grp)` gives the per-unit sums of an indicator over the selected conversations,
    one vector per dataset: a None argument sums over that dimension, a list sums over its members, and ds=None takes
    both datasets. `ratio(num, den)` gives the ratio of two such sums as a vector of length ROUNDS + 1: element 0 is
    the point estimate (every unit once), elements 1..ROUNDS are the bootstrap replicates.
    """

    def __init__(self, df: pd.DataFrame, indicators: list[str], grp_col: str, weights: dict):
        self.weights = weights
        self.levels, self.sums = {}, {}
        keys = ["unit", "part", "mode", "system", grp_col]
        for ds in DATASETS:
            summed = df[df["dataset"] == ds].groupby(keys, observed=True)[indicators].sum()
            long = summed.stack().rename("v").reset_index()
            long.columns = ["unit", "part", "mode", "system", "grp", "ind", "v"]
            long = long[long["v"] != 0]
            wide = long.pivot_table(index="unit", columns=DIMS, values="v", aggfunc="sum", fill_value=0)
            wide = wide.reindex(range(weights[ds].shape[1]), fill_value=0)
            self.levels[ds] = {name: np.array(wide.columns.get_level_values(name)) for name in DIMS}
            self.sums[ds] = wide.to_numpy(dtype=np.float64)  # (units, K)

    def get(self, ind, ds=None, part=None, mode=None, system=None, grp=None) -> dict:
        out = {}
        for name in (DATASETS if ds is None else [ds]):
            mask = np.ones(self.sums[name].shape[1], dtype=bool)
            for dim, want in zip(DIMS, [ind, part, mode, system, grp]):
                if want is None:
                    continue
                values = self.levels[name][dim]
                mask &= np.isin(values, list(want)) if isinstance(want, (list, tuple, set)) else (values == want)
            out[name] = self.sums[name][:, mask].sum(axis=1) if mask.any() else np.zeros(self.sums[name].shape[0])
        return out

    def ratio(self, num: dict, den: dict) -> np.ndarray:
        point, draws = ratio_of_sums(self.weights, num, den)
        return np.concatenate(([point], draws))


def total(sums: dict) -> float:
    """The total of the per-unit sums of Sums.get, every unit once."""
    return sum(vector.sum() for vector in sums.values())


def point_and_interval(vec: np.ndarray, scale: float = 100.0) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval of a replicate vector (element 0 = point)."""
    low, high = interval(vec[1:])
    return (scale * vec[0], scale * low, scale * high)


def fmt(t: tuple[float, float, float], digits: int = 1) -> str:
    return f"{t[0]:.{digits}f} [{t[1]:.{digits}f}, {t[2]:.{digits}f}]"
