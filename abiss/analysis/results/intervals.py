"""Bootstrap intervals and the bold rule of the result tables.

Every system answers the same questions, so the tables compare systems and modes on paired data. One
bootstrap therefore scores all systems and modes on the same draws:

- The unit is the question. The two meanings of an ambiguous pair form one unit, because they share
  their question, and the four category usage modes of a question stay with it.
- Each round draws the units again, with replacement, inside each dataset and subcategory, so every
  round keeps the balanced design: a subcategory keeps its number of units. One random generator
  serves the datasets in name order, so the order of the input files does not matter, but an
  analysis of some of the datasets (Spider alone) draws differently from an analysis of all of them.
- A cell's value in a round is its metric over the drawn units, with each unit counted as often as it
  was drawn. Every metric of the tables is a ratio of two sums over conversations (metrics.py), so it
  is computed from per-unit numerators and denominators. A round whose denominator is empty leaves the
  cell undefined in that round.
- An interval is the middle LEVEL% of the rounds. Each question contributes one sampled conversation
  per system and mode, so the interval also covers the chance in each conversation.

Bold rule: in each column of the overall table, bold goes to the best system and to every system whose
difference from the best has an interval that includes zero. A sentence that claims that one system
or mode beats another needs a difference interval that excludes zero, with Holm's correction over the
comparisons that it belongs to (`holm`). The summary gives the pairwise differences of every column of
the overall table and the differences between Ground Truth mode and the other modes for that purpose.
"""
import re
from collections import defaultdict

import numpy as np

from analysis.results.metrics import MODES, mode_metrics, subcategory_key, subcategory_label, subcategory_metrics

ROUNDS: int = 10_000
SEED: int = 20261114
LEVEL: float = 95.0
# Metrics that are means, not percentages
MEAN_METRICS: frozenset[str] = frozenset({"interaction.avg_turns", "interaction.ttr"})
# The overall table's columns: (column, metric, mode); higher is better in each of them
OVERALL_COLUMNS: list[tuple[str, str, str]] = [
    ("rec", "rec", "predicted"), ("cls", "cls", "predicted"),
    ("ex_predicted", "ex", "predicted"), ("ex_ground_truth", "ex", "ground_truth"),
    ("fb_predicted", "fb", "predicted"), ("fb_ground_truth", "fb", "ground_truth"),
]
# The name of the row that averages over the listed models, in the per-subcategory table and the mode
# differences; build_summary refuses a system of that name
AVERAGE_ROW: str = "average"
# Metrics whose difference between Ground Truth mode and each other mode the summary reports
CONTRAST_METRICS: list[str] = ["ex_answerable", "ex_ambiguous", "fb", "ex"]
_MEANING_SUFFIX = re.compile(r"_\d+$")


def unit_of(question: dict) -> str:
    """The bootstrap unit of a question. A meaning of an ambiguous pair, which carries its
    ambiguity_group_id, is its identifier without the meaning suffix, so that the two meanings
    (q_x_0 and q_x_1) share one unit. Any other question is its whole identifier, so that ids such as
    bird_1 and bird_2 stay two units. A question without an identifier is identified by its database
    and text, which the two meanings of a pair also share."""
    if question.get("question_id"):
        question_id = str(question["question_id"])
        return _MEANING_SUFFIX.sub("", question_id) if question.get("ambiguity_group_id") else question_id
    return f"{question.get('db_id')}|{question['question']}"


def conversation_counts(conversation: dict, mode: str) -> dict[str, tuple[float, float]]:
    """Numerator and denominator of every table metric for one conversation of one mode.

    The names are those of mode_metrics ("ex", "interaction.air", "hedging.hedge_rate") and
    "subcategory" for the per-subcategory score. Summed over the conversations of a run and mode,
    they give that run's metrics, because every metric is a ratio of sums over conversations.
    """
    counts: dict[str, tuple[float, float]] = {}
    metrics = mode_metrics([conversation], mode)
    for name, entry in metrics.items():
        if isinstance(entry, dict) and "numerator" in entry:
            counts[name] = (entry["numerator"], entry["denominator"])
        elif name in ("interaction", "hedging"):
            for inner, value in entry.items():
                if isinstance(value, dict) and "numerator" in value:
                    counts[f"{name}.{inner}"] = (value["numerator"], value["denominator"])
    for entry in subcategory_metrics([conversation], mode).values():
        counts["subcategory"] = (entry["numerator"], entry["denominator"])
    return counts


def stratified_weights(strata: list[list[int]], n_units: int, rounds: int, rng: np.random.Generator) -> np.ndarray:
    """How often each unit is drawn in each round: a (rounds, n_units) matrix.

    Inside each stratum (a dataset's subcategory) the stratum's units are drawn again with
    replacement, as many as it has, so every round keeps the size of every stratum.
    """
    weights = np.zeros((rounds, n_units), dtype=np.float64)
    for members in strata:
        size = len(members)
        weights[:, members] = rng.multinomial(size, np.full(size, 1.0 / size), size=rounds)
    return weights


def percentile_interval(values: np.ndarray, level: float = LEVEL) -> list[float] | None:
    """The middle `level`% of the defined rounds, or None when no round defines the value."""
    defined = values[~np.isnan(values)]
    if defined.size == 0:
        return None
    tail = (100.0 - level) / 2
    low, high = np.percentile(defined, [tail, 100.0 - tail])
    return [float(low), float(high)]


def two_sided_p(differences: np.ndarray) -> float | None:
    """Bootstrap p-value of a difference: twice the smaller share of rounds on either side of zero,
    each share counted as (k + 1) / (n + 1), so that a finite number of rounds never gives 0."""
    defined = differences[~np.isnan(differences)]
    if defined.size == 0:
        return None
    n = defined.size
    below, above = np.sum(defined <= 0), np.sum(defined >= 0)
    return float(min(1.0, 2 * min(below + 1, above + 1) / (n + 1)))


def holm(p_values: list[float | None]) -> list[float | None]:
    """Holm's step-down adjustment of a family of p-values, in the input order. None stays None."""
    indexed = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    adjusted: list[float | None] = [None] * len(p_values)
    running = 0.0
    m = len(indexed)
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def _mean_over(rows: list[np.ndarray]) -> np.ndarray:
    """Per-round mean of several cells, leaving out the cells undefined in a round."""
    stacked = np.vstack(rows)
    defined = ~np.isnan(stacked)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(defined.any(axis=0), np.nansum(stacked, axis=0) / defined.sum(axis=0), np.nan)


class Bootstrap:
    """Per-round values of every cell of every run, on shared draws per dataset."""

    def __init__(self, runs: list, rounds: int = ROUNDS, seed: int = SEED) -> None:
        self.rounds = rounds
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.values: dict[tuple[str, str, str, str], np.ndarray] = {}
        # Every metric name and every (dataset, model, mode) that has cells, so that a misspelt name raises
        self.names: set[str] = set()
        self.run_modes: set[tuple[str, str, str]] = set()
        # The datasets draw in name order, so that the order of the input files does not change the draws
        for dataset in sorted({run.dataset for run in runs}):
            self._score_dataset([run for run in runs if run.dataset == dataset], dataset, rng)

    def _score_dataset(self, runs: list, dataset: str, rng: np.random.Generator) -> None:
        stratum_of: dict[str, tuple] = {}
        for run in runs:
            for conv in run.conversations:
                key = subcategory_key(conv["question"])
                unit = unit_of(conv["question"])
                if stratum_of.setdefault(unit, key) != key:
                    raise ValueError(f"{dataset}: the meanings of {unit} are in different subcategories")
        units = sorted(stratum_of)
        index = {unit: position for position, unit in enumerate(units)}
        strata_members: dict[tuple, list[int]] = defaultdict(list)
        for unit in units:
            strata_members[stratum_of[unit]].append(index[unit])
        weights = stratified_weights(list(strata_members.values()), len(units), self.rounds, rng)

        # Per-unit numerators and denominators of every cell: (model, mode, metric) -> two vectors
        cells: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}
        for run in runs:
            for conv in run.conversations:
                mode = conv["category_use"]
                position = index[unit_of(conv["question"])]
                for name, (numerator, denominator) in conversation_counts(conv, mode).items():
                    if name == "subcategory":
                        name = "subcategory." + subcategory_label(subcategory_key(conv["question"]))
                    key = (run.system, mode, name)
                    if key not in cells:
                        cells[key] = (np.zeros(len(units)), np.zeros(len(units)))
                    cells[key][0][position] += numerator
                    cells[key][1][position] += denominator
        keys = list(cells)
        numerators = np.column_stack([cells[key][0] for key in keys])
        denominators = np.column_stack([cells[key][1] for key in keys])
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn = (weights @ numerators) / (weights @ denominators)
        for column, (model, mode, name) in enumerate(keys):
            scale = 1.0 if name in MEAN_METRICS else 100.0
            self.values[(dataset, model, mode, name)] = scale * drawn[:, column]
            self.names.add(name)
            self.run_modes.add((dataset, model, mode))

    def _check_name(self, key: tuple[str, str, str, str]) -> None:
        """Raise for a metric name that no cell has, when the run and mode exist: it would silently lose its interval."""
        if key[3] not in self.names and key[:3] in self.run_modes:
            raise KeyError(f"The bootstrap has no metric named {key[3]!r}")

    def cell(self, dataset: str, model: str, mode: str, name: str) -> np.ndarray | None:
        """Per-round values of one run's metric, or None when the run has no such cell."""
        key = (dataset, model, mode, name)
        self._check_name(key)
        return self.values.get(key)

    def average(self, keys: list[tuple[str, str, str, str]]) -> np.ndarray | None:
        """Per-round mean of several cells (models, or models and datasets), as the tables average them."""
        for key in keys:
            self._check_name(key)
        rows = [self.values[key] for key in keys if key in self.values]
        return _mean_over(rows) if rows else None


def _interval_of(values: np.ndarray | None) -> list[float] | None:
    return None if values is None else percentile_interval(values)


def _run_intervals(boot: Bootstrap, summary: dict) -> dict:
    """Every metric of every run and mode."""
    return {
        dataset: {
            model: {
                mode: {name: _interval_of(boot.cell(dataset, model, mode, name))
                       for (d, m, md, name) in boot.values if d == dataset and m == model and md == mode}
                for mode in MODES if any(key[:3] == (dataset, model, mode) for key in boot.values)
            }
            for model in summary["runs"][dataset]
        }
        for dataset in summary["datasets"]
    }


def _mode_intervals(boot: Bootstrap, summary: dict, roster: list[str]) -> dict:
    """The mode table: per dataset and mode, averaged over the listed models."""
    return {
        dataset: {
            mode: {name: _interval_of(boot.average([(dataset, model, mode, name) for model in roster]))
                   for name in values}
            for mode, values in by_mode.items()
        }
        for dataset, by_mode in summary["modes"].items()
    }


def _interaction_intervals(boot: Bootstrap, summary: dict, roster: list[str]) -> dict:
    """Interaction statistics: averaged over the listed models, over all datasets and per dataset."""
    datasets = summary["datasets"]

    def interaction(over: list[str], table: dict) -> dict:
        return {
            mode: {name: _interval_of(boot.average([(dataset, model, mode, f"interaction.{name}")
                                                    for dataset in over for model in roster]))
                   for name in values}
            for mode, values in table.items()
        }
    return {
        "all_datasets": interaction(datasets, summary["interaction"]["all_datasets"]),
        "by_dataset": {dataset: interaction([dataset], summary["interaction"]["by_dataset"][dataset])
                       for dataset in datasets},
    }


def _subcategory_intervals(boot: Bootstrap, summary: dict, roster: list[str]) -> dict:
    """Per-subcategory scores, per model and averaged over the listed models."""
    return {
        dataset: {
            mode: {
                label: {
                    "per_model": {model: _interval_of(boot.cell(dataset, model, mode, f"subcategory.{label}"))
                                  for model in row["per_model"]},
                    AVERAGE_ROW: _interval_of(boot.average([(dataset, model, mode, f"subcategory.{label}")
                                                          for model in roster])),
                }
                for label, row in rows.items()
            }
            for mode, rows in by_mode.items()
        }
        for dataset, by_mode in summary["per_subcategory"].items()
    }


def _overall_entry(boot: Bootstrap, summary: dict, dataset: str, column: str, name: str, mode: str) -> dict:
    """The overall table, one column of one dataset: the intervals, the bold marks and every pairwise difference."""
    models = list(summary["overall"][dataset])
    series = {model: boot.cell(dataset, model, mode, name) for model in models}
    points = {model: summary["overall"][dataset][model][column] for model in models}
    ranked = [model for model in models if points[model] is not None and series[model] is not None]
    entry: dict = {"intervals": {model: _interval_of(series[model]) for model in models}, "bold": [],
                   "best": None, "difference_from_best": {}, "pairwise": []}
    if ranked:
        best = max(ranked, key=lambda model: points[model])
        entry["best"] = best
        for model in ranked:
            difference = series[model] - series[best]
            interval = percentile_interval(difference)
            entry["difference_from_best"][model] = {"difference": points[model] - points[best],
                                                    "interval": interval}
            if model == best or (interval is not None and interval[0] <= 0 <= interval[1]):
                entry["bold"].append(model)
        pairs = [(a, b) for i, a in enumerate(ranked) for b in ranked[i + 1:]]
        p_values = [two_sided_p(series[a] - series[b]) for a, b in pairs]
        for (a, b), p, adjusted in zip(pairs, p_values, holm(p_values)):
            entry["pairwise"].append({"a": a, "b": b, "difference": points[a] - points[b],
                                      "interval": percentile_interval(series[a] - series[b]),
                                      "p": p, "p_holm": adjusted})
    return entry


def _mode_contrast_rows(boot: Bootstrap, summary: dict, roster: list[str], dataset: str, name: str,
                        mode: str) -> dict:
    """Ground Truth mode minus one other mode for one metric: per model, with Holm's correction over the
    models, and for the average over the listed models (AVERAGE_ROW), without it."""
    rows: dict = {}
    for model in list(summary["runs"][dataset]) + [AVERAGE_ROW]:
        if model == AVERAGE_ROW:
            gt = boot.average([(dataset, m, "ground_truth", name) for m in roster])
            other = boot.average([(dataset, m, mode, name) for m in roster])
            point_gt = summary["modes"][dataset].get("ground_truth", {}).get(name, {}).get("value")
            point_other = summary["modes"][dataset].get(mode, {}).get(name, {}).get("value")
        else:
            gt, other = boot.cell(dataset, model, "ground_truth", name), boot.cell(dataset, model, mode, name)
            runs_of_model = summary["runs"][dataset][model]
            point_gt = runs_of_model.get("ground_truth", {}).get(name, {}).get("value")
            point_other = runs_of_model.get(mode, {}).get(name, {}).get("value")
        if gt is None or other is None or point_gt is None or point_other is None:
            continue
        rows[model] = {"difference": point_gt - point_other, "interval": percentile_interval(gt - other),
                       "p": two_sided_p(gt - other)}
    per_model = [model for model in rows if model != AVERAGE_ROW]
    for model, adjusted in zip(per_model, holm([rows[model]["p"] for model in per_model])):
        rows[model]["p_holm"] = adjusted
    return rows


def compute_intervals(runs: list, roster: list[str], summary: dict, rounds: int = ROUNDS, seed: int = SEED) -> dict:
    """Intervals of every cell of the summary's tables, the bold marks of the overall table and the paired
    differences that sentences about differences need. `summary` is build_summary's output."""
    boot = Bootstrap(runs, rounds=rounds, seed=seed)
    datasets = summary["datasets"]
    return {
        "method": {
            "rule": "Paired stratified bootstrap over questions; bold for the best system and "
                    "every system whose difference from the best has an interval that includes zero",
            "unit": "question (both meanings of an ambiguous pair together, all modes together)",
            "strata": "dataset and subcategory",
            "rounds": rounds, "seed": seed, "level": LEVEL,
        },
        "runs": _run_intervals(boot, summary),
        "modes": _mode_intervals(boot, summary, roster),
        "interaction": _interaction_intervals(boot, summary, roster),
        "per_subcategory": _subcategory_intervals(boot, summary, roster),
        "overall": {dataset: {column: _overall_entry(boot, summary, dataset, column, name, mode)
                              for column, name, mode in OVERALL_COLUMNS}
                    for dataset in datasets},
        # Ground Truth mode against each other mode, per model and for the average over the listed models
        "mode_contrasts": {dataset: {name: {f"ground_truth_minus_{mode}": _mode_contrast_rows(boot, summary, roster,
                                                                                            dataset, name, mode)
                                            for mode in MODES if mode != "ground_truth"}
                                     for name in CONTRAST_METRICS}
                           for dataset in datasets},
    }
