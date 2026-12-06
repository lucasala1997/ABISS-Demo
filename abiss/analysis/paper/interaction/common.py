"""Loader and bootstrap of the interaction analysis (read-only).

Reads the tables that analysis.paper.flatten writes and turns
each conversation into a flat record of interaction features. Metric rules follow
analysis/results/metrics.py:
  - a clarification is a turn whose question field is set;
  - AIR: over conversations whose first Relevant clarification is followed by another
    turn, the share where that turn is SQL or feedback (SQL checked first);
  - TTR: round (clarifications counted from 1) of the first Relevant clarification;
  - reach rate: share of ambiguous conversations with a Relevant clarification;
  - repeat rate (RAR): when the turn after the first Relevant clarification is another
    clarification, the share that repeats an earlier clarification verbatim.
The table's "forced" field is the reasoning-budget forced closure, not the
final turn after three clarifications, so the limit is derived from the turn count.
The names, the labels and the bootstrap draws come from analysis.paper.common.
"""
import collections
import json
import os
import re

import numpy as np

from ..common import (DATASETS, SYSTEM_NAMES, question_type, ratio_of_sums, read_conversations, read_flat_questions,
                      subcategory)

DS_LABEL = {"bird_dev": "BIRD", "spider_test": "Spider"}
MAX_CLARIFICATIONS = 3


def norm_q(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())).strip()


def action(turn):
    if turn["sql"] is not None:
        return "sql"
    if turn["fb"] is not None:
        return "fb"
    if turn["q"] is not None:
        return "clar"
    return None


def features(row, question):
    turns = row["turns"]
    clar_idx = [i for i, t in enumerate(turns) if t["q"] is not None]
    labels = [turns[i]["label"] for i in clar_idx]
    first_rel_turn = next((i for i in clar_idx if turns[i]["label"] == "Relevant"), None)
    first_rel_round = None if first_rel_turn is None else clar_idx.index(first_rel_turn) + 1
    air_elig = first_rel_turn is not None and first_rel_turn + 1 < len(turns)
    next_after_rel = action(turns[first_rel_turn + 1]) if air_elig else None
    earlier = [turns[i]["q"] for i in clar_idx if first_rel_turn is not None and i <= first_rel_turn]
    rar_elig = next_after_rel == "clar"
    rar_hit = rar_elig and turns[first_rel_turn + 1]["q"] in earlier
    final = turns[-1] if turns else None
    final_action = action(final) if final else None
    cat = question["category"]
    return {
        "part": row["part"], "dataset": row["dataset"], "system": SYSTEM_NAMES[row["system"]], "mode": row["mode"],
        "qid": row["qid"], "type": question_type(cat), "subcat": subcategory(cat),
        "pair": row["qid"].rsplit("_", 1)[0] if question_type(cat) == "ambiguous" else None,
        "n_turns": len(turns), "n_clar": len(clar_idx), "labels": labels, "asked": bool(clar_idx),
        "first_rel_round": first_rel_round, "reached": first_rel_turn is not None,
        "air_elig": air_elig, "air_hit": next_after_rel in ("sql", "fb"), "next_after_rel": next_after_rel,
        "rar_elig": rar_elig, "rar_hit": rar_hit, "final_action": final_action,
        "limit": len(clar_idx) >= MAX_CLARIFICATIONS, "final_free_asks": bool(final and final["free_asks"]),
        "solved": row["solved"], "explained": row["explained"], "other": row["other_meaning"],
        "recognition": row["recognition"],
        "pred_type": question_type(row["predicted_category"]) if row["predicted_category"] else None,
        "pred_subcat": subcategory(row["predicted_category"]) if row["predicted_category"] else None,
        "turns": turns,
    }


def load(flat):
    """The records of every conversation of the flat tables in the folder flat, and the flat table of the questions."""
    questions = read_flat_questions(flat)
    recs = [features(row, questions[row["dataset"] + "|" + row["qid"]]) for row in read_conversations(flat)]
    return recs, questions


def index(recs):
    return {(r["part"], r["dataset"], r["system"], r["mode"], r["qid"]): r for r in recs}


def paired(recs, kind):
    """The main-part records of the questions of one type, in their order, each with its EX and FB flags (ex, fb),
    those of the floor part on the same system, mode and question (fex, ffb) and, for an ambiguous question, the EX
    flag of the oracle part, which runs the Ground Truth mode only, on the same system and question (oex)."""
    idx = index(recs)
    rows = []
    for r in recs:
        if r["part"] == "main" and r["type"] == kind:
            f = idx[("floor", r["dataset"], r["system"], r["mode"], r["qid"])]
            row = dict(r, ex=bool(r["solved"]), fb=bool(r["explained"]), fex=bool(f["solved"]), ffb=bool(f["explained"]))
            if kind == "ambiguous":
                row["oex"] = bool(idx[("oracle", r["dataset"], r["system"], "ground_truth", r["qid"])]["solved"])
            rows.append(row)
    return rows


def answer_reading(r):
    """The reading that an answer on an ambiguous question takes: 'right' (its own meaning), 'other' (the other
    meaning of its pair), 'hedge' (both) or 'neither'."""
    if r["solved"] and r["other"]:
        return "hedge"
    if r["solved"]:
        return "right"
    if r["other"]:
        return "other"
    return "neither"


def reading_votes(rows, key=lambda r: (r["dataset"], r["pair"])):
    """Votes for the two readings of each pair, in the order of first appearance: [votes for meaning _0, votes for
    meaning _1] per key. An SQL answer that takes one reading ('right' or 'other', not a hedge) votes for it."""
    votes = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        reading = answer_reading(r)
        if r["final_action"] == "sql" and reading in ("right", "other"):
            idx = int(r["qid"].rsplit("_", 1)[1])
            votes[key(r)][idx if reading == "right" else 1 - idx] += 1
    return votes


# ---------------------------------------------------------------- bootstrap
class Boot:
    """The paper's bootstrap draws (analysis.paper.common.bootstrap_draws), one weight matrix per dataset, so that
    every statistic is resampled on the same questions (all differences are paired). A resampling unit keeps the two
    meanings of an ambiguous pair together."""

    def __init__(self, systems_list, draws):
        self.systems = list(systems_list)
        self.sidx = {s: i for i, s in enumerate(self.systems)}
        self.unit, self.W = draws

    def mats(self, recs, num, den=lambda r: 1.0, keep=lambda r: True):
        """Per dataset: unit x system matrices of numerator and denominator sums."""
        out = {}
        for ds in DATASETS:
            n = self.W[ds].shape[1]
            N = np.zeros((n, len(self.systems)))
            D = np.zeros((n, len(self.systems)))
            out[ds] = (N, D)
        for r in recs:
            if not keep(r):
                continue
            d = den(r)
            if not d:
                continue
            N, D = out[r["dataset"]]
            u = self.unit[r["dataset"]][r["qid"]]
            j = self.sidx[r["system"]]
            N[u, j] += num(r)
            D[u, j] += d
        return out

    def ratio(self, mats, datasets=DATASETS):
        """Point (S,) and bootstrap (B, S) values of 100 * sum(num) / sum(den), pooling the given
        datasets. For a mean (turns, TTR), pass num / 100 so that the factor cancels."""
        return ratio_of_sums({ds: self.W[ds] for ds in datasets}, {ds: mats[ds][0] for ds in datasets},
                             {ds: mats[ds][1] for ds in datasets}, scale=100)


def fmt(v, d=1):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def dump(out_dir, name, obj):
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)
