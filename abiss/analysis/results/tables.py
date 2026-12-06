"""Paper tables built from per-run metrics, and their Markdown rendering.

Averaging rule: a value averaged over models is
the plain mean of the per-run values of the listed models, so every model
weighs the same, whatever its number of qualifying conversations. The
per-run values are not rounded before averaging. A run whose value is undefined
(empty denominator) is left out of the mean.
`n_runs` says how many of the `n_listed` runs entered the mean, and the
Markdown shows that count in every cell whose mean misses some runs. Values in
the JSON summary are never rounded. Only the Markdown display rounds them.

The models to average over must be listed explicitly, because the same
files can give averages over different sets of models. The per-model values cover every model in the inputs, whatever
the list.
"""
from collections import Counter, defaultdict

from analysis.results.inputs import Run
from analysis.results.intervals import AVERAGE_ROW, OVERALL_COLUMNS, ROUNDS, SEED, compute_intervals
from analysis.results.metrics import (
    MODES, MODE_LABELS, ordered_subcategories, run_metrics, subcategory_key, subcategory_label, subcategory_metrics,
)


# Decimals of the Markdown display; every other metric uses one decimal. Turns
# display one decimal. TTR stays near 1.0, so it keeps two.
DISPLAY_DIGITS: dict[str, int] = {"ttr": 2}
MODE_TABLE_METRICS: list[str] = ["ex_answerable", "ex_ambiguous", "fb", "ex", "rec", "cls"]
INTERACTION_METRICS: list[str] = ["avg_turns", "clar_pct", "rel", "tech", "irrel", "air", "rar", "ttr", "reach_rate"]
ROSTER_REQUIRED: str = (
    "List the models to average over, with --average-models or the manifest's 'average_models'. "
    "There is no default, because the same files can give averages over different sets of models."
)
PARTIAL_NOTE: str = (
    "A count in parentheses after a value, such as (15/16), gives how many of the listed runs entered that mean. "
    "The other listed runs have an empty denominator in that cell and are left out."
)


def metric_value(metrics: dict, name: str) -> float | None:
    """Value of a metric of one run and mode, from the top level or the interaction block."""
    entry = metrics[name] if name in metrics else metrics["interaction"][name]
    return entry["value"]


def average_over_runs(values: list[float | None]) -> dict[str, float | int | None]:
    """Mean of unrounded per-run values under the averaging rule of this module.

    Undefined values are left out, and
    `n_listed` keeps the number of runs that the mean should cover.
    """
    valid = [value for value in values if value is not None]
    return {"value": sum(valid) / len(valid) if valid else None, "n_runs": len(valid), "n_listed": len(values)}


def check_roster(runs: list[Run], roster: list[str]) -> None:
    """Raise unless models are listed and every listed model has exactly one run on every dataset."""
    if not roster:
        raise ValueError(ROSTER_REQUIRED)
    if len(set(roster)) != len(roster):
        raise ValueError("A model is listed twice in the models to average over")
    available = {(run.dataset, run.system) for run in runs}
    datasets = {run.dataset for run in runs}
    missing = [f"{model} on {dataset}" for model in roster for dataset in sorted(datasets) if (dataset, model) not in available]
    if missing:
        raise ValueError(f"No run for: {', '.join(missing)}")


def averaged_modes(metrics: dict[str, dict[str, dict]], roster: list[str], datasets: list[str]) -> list[str]:
    """Modes that every listed run contains.

    A mode that only some of the runs contain would average different
    rosters, so it raises an error instead.
    """
    modes = []
    for mode in MODES:
        present = [mode in metrics[dataset][model] for dataset in datasets for model in roster]
        if all(present):
            modes.append(mode)
        elif any(present):
            raise ValueError(f"Mode {mode} is missing from some of the runs to average")
    return modes


def overall_table(metrics: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict[str, float | None]]]:
    """The overall table: Rec. and Cls. (Predicted), EX and FB (Predicted and Ground Truth) per dataset and model."""
    table: dict[str, dict[str, dict[str, float | None]]] = {}
    for dataset, by_model in metrics.items():
        table[dataset] = {}
        for model, by_mode in by_model.items():
            row: dict[str, float | None] = {}
            for column, name, mode in OVERALL_COLUMNS:
                row[column] = metric_value(by_mode[mode], name) if mode in by_mode else None
            table[dataset][model] = row
    return table


def mode_table(metrics: dict[str, dict[str, dict]], roster: list[str]) -> dict:
    """The mode table: per dataset and mode, EX on answerable and ambiguous questions,
    FB, and the overall EX, Rec. and Cls., averaged over the listed models."""
    table: dict[str, dict] = {}
    for dataset in metrics:
        table[dataset] = {}
        for mode in averaged_modes(metrics, roster, [dataset]):
            table[dataset][mode] = {
                name: average_over_runs([metric_value(metrics[dataset][model][mode], name) for model in roster])
                for name in MODE_TABLE_METRICS
            }
    return table


def interaction_table(metrics: dict[str, dict[str, dict]], roster: list[str], datasets: list[str]) -> dict:
    """Interaction statistics per mode, averaged over the listed models
    and the given datasets. Every listed model has a run on every dataset, so
    this mean gives each run, and each model, the same weight."""
    table: dict[str, dict] = {}
    for mode in averaged_modes(metrics, roster, datasets):
        table[mode] = {
            name: average_over_runs(
                [metric_value(metrics[dataset][model][mode], name) for dataset in datasets for model in roster])
            for name in INTERACTION_METRICS
        }
    return table


def per_subcategory_table(subcategories: dict[str, dict[str, dict]], roster: list[str]) -> dict:
    """Per-subcategory EX (answerable and ambiguous) or FB (unanswerable) per
    dataset and mode, with the value of every model in the inputs and the
    average over the listed models."""
    table: dict[str, dict] = {}
    for dataset, by_model in subcategories.items():
        table[dataset] = {}
        for mode in averaged_modes(subcategories, roster, [dataset]):
            # Every model with this mode, so that a model outside the average keeps its values.
            models = [model for model in by_model if mode in by_model[model]]
            keys = {key for model in models for key in by_model[model][mode]}
            ordered = ordered_subcategories(keys)
            rows = {}
            for key in ordered:
                entries = {model: by_model[model][mode].get(key) for model in models}
                metric = next(entry["metric"] for entry in entries.values() if entry is not None)
                per_model = {model: entry["value"] if entry else None for model, entry in entries.items()}
                rows[subcategory_label(key)] = {
                    "metric": metric,
                    "per_model": per_model,
                    AVERAGE_ROW: average_over_runs([per_model[model] for model in roster]),
                }
            table[dataset][mode] = rows
    return table


def counted_mode(modes) -> str | None:
    """The mode whose conversations balanced_counts counts, given the modes of a dataset's runs:
    Predicted or, for runs without it (such as the oracle-knowledge runs), the first mode that they hold."""
    if "predicted" in modes:
        return "predicted"
    return next((mode for mode in MODES if mode in modes), None)


def balanced_counts(runs: list[Run]) -> dict[str, dict[str, int]]:
    """Number of questions per subcategory and in total for each dataset.

    The paper reports these counts for the balanced sets. The counts come from the
    conversations of one run per dataset in the dataset's counted mode (counted_mode):
    Predicted, or another mode for runs without it. Every dataset lists the subcategories
    that the counted conversations of any dataset hold, in the paper's order
    (ordered_subcategories), with 0 where it has none. `load_runs` has checked that all
    runs of a dataset hold the same questions, so the choice of run does not matter.
    """
    modes: dict[str, set[str]] = defaultdict(set)
    for run in runs:
        modes[run.dataset].update(conv["category_use"] for conv in run.conversations)
    mode_of = {dataset: counted_mode(present) for dataset, present in modes.items()}
    by_dataset: dict[str, Counter] = {}
    for run in runs:
        counted = [conv for conv in run.conversations if conv["category_use"] == mode_of[run.dataset]]
        if run.dataset not in by_dataset and counted:
            by_dataset[run.dataset] = Counter(subcategory_key(conv["question"]) for conv in counted)
    keys = ordered_subcategories(key for by_key in by_dataset.values() for key in by_key)
    return {dataset: {**{subcategory_label(key): by_key[key] for key in keys}, "Total": sum(by_key.values())}
            for dataset, by_key in by_dataset.items()}


def build_summary(runs: list[Run], roster: list[str], rounds: int = ROUNDS, seed: int = SEED) -> dict:
    """Compute every table from the runs.

    `roster` lists the models to average over. It has no default, because the same
    runs can give averages over different sets of models. The per-model values cover every
    model in the runs, whatever the roster. `rounds` and `seed` set the bootstrap of
    the intervals and bold marks. 0 rounds leaves them out.
    """
    models = list(dict.fromkeys(run.system for run in runs))
    datasets = list(dict.fromkeys(run.dataset for run in runs))
    if AVERAGE_ROW in models:
        raise ValueError(f"A system is named '{AVERAGE_ROW}', the name of the row that averages over the listed "
                         f"models; give it another name with --system_names.")
    check_roster(runs, roster)
    roster = list(roster)

    metrics: dict[str, dict[str, dict]] = {dataset: {} for dataset in datasets}
    subcategories: dict[str, dict[str, dict]] = {dataset: {} for dataset in datasets}
    for run in runs:
        metrics[run.dataset][run.system] = run_metrics(run.conversations)
        subcategories[run.dataset][run.system] = {
            mode: subcategory_metrics(run.conversations, mode) for mode in metrics[run.dataset][run.system]
        }

    summary = {
        "averaging": "Mean of unrounded per-run values over the listed models.",
        "inputs": [
            {"path": str(run.path), "sha256": run.sha256, "dataset": run.dataset, "model": run.system,
             "conversations": len(run.conversations), "settings": run.settings, "code": run.code}
            for run in runs
        ],
        "datasets": datasets,
        "models": models,
        "average_models": roster,
        "balanced_counts": balanced_counts(runs),
        "runs": metrics,
        "overall": overall_table(metrics),
        "modes": mode_table(metrics, roster),
        "interaction": {
            "all_datasets": interaction_table(metrics, roster, datasets),
            "by_dataset": {dataset: interaction_table(metrics, roster, [dataset]) for dataset in datasets},
        },
        "per_subcategory": per_subcategory_table(subcategories, roster),
    }
    if rounds > 0:
        summary["intervals"] = compute_intervals(runs, roster, summary, rounds=rounds, seed=seed)
    return summary


# ---------------------------------------------------------------- Markdown


def fmt(value: float | None, digits: int = 1) -> str:
    """Display a value with fixed decimals, or a dash when it is undefined."""
    return "—" if value is None else f"{value:.{digits}f}"


def _misses_runs(average: dict) -> bool:
    """True when a mean covers some, but not all, of the listed runs.

    A mean that no run enters is undefined, for example Rec. outside Predicted
    mode, and is shown as a dash without a count.
    """
    return 0 < average["n_runs"] < average["n_listed"]


def fmt_average(average: dict, digits: int = 1) -> str:
    """Display a mean over runs, followed by 'n_runs/n_listed' when it misses some listed runs."""
    shown = fmt(average["value"], digits)
    return f"{shown} ({average['n_runs']}/{average['n_listed']})" if _misses_runs(average) else shown


def fmt_interval(shown: str, interval: list[float] | None, digits: int = 1) -> str:
    """A displayed value followed by its interval in brackets, when it has one."""
    return shown if interval is None else f"{shown} [{interval[0]:.{digits}f}, {interval[1]:.{digits}f}]"


def _intervals_of(summary: dict, *path: str) -> dict:
    """The intervals at a path of the summary's 'intervals' block, or an empty dict without intervals."""
    node = summary.get("intervals", {})
    for key in path:
        node = node.get(key, {}) if isinstance(node, dict) else {}
    return node if isinstance(node, dict) else {}


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Markdown lines of a table with a header row, followed by an empty line."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines + [""]


def _partial_note(averages: list[dict]) -> list[str]:
    """The note on run counts, for a table in which some mean misses runs."""
    return [PARTIAL_NOTE, ""] if any(_misses_runs(average) for average in averages) else []


OVERALL_HEADERS: dict[str, str] = {"rec": "Rec.", "cls": "Cls.", "ex_predicted": "EX Pred.", "ex_ground_truth": "EX GT",
                                   "fb_predicted": "FB Pred.", "fb_ground_truth": "FB GT"}
INTERACTION_HEADER: list[str] = ["Turns", "Clar. %", "Rel.", "Tech.", "Irrel.", "AIR", "Repeat %", "TTR", "Reach %"]


def _render_counts(summary: dict) -> list[str]:
    """The title, the averaging note and the table of questions per subcategory."""
    roster = summary["average_models"]
    lines = [
        "# ABISS results",
        "",
        summary["averaging"],
        f"Averages over {len(roster)} models: {', '.join(roster)}.",
        f"Inputs: {len(summary['inputs'])} result files. Values are rounded only here; the JSON keeps full precision.",
        "",
        "## Questions per subcategory",
        "",
        "Predicted-mode questions of one run per dataset (`balanced_counts`).",
    ]
    for dataset, by_model in summary["runs"].items():
        mode = counted_mode({mode for by_mode in by_model.values() for mode in by_mode})
        if mode != "predicted" and dataset in summary["balanced_counts"]:
            lines.append(f"The runs of {dataset} have no Predicted mode, so its counts come from "
                         f"{MODE_LABELS[mode]} conversations.")
    lines += [
        "",
    ]
    counts = summary["balanced_counts"]
    labels = list(dict.fromkeys(label for by_label in counts.values() for label in by_label))
    return lines + _table(["Subcategory"] + list(counts),
                          [[label] + [str(counts[dataset].get(label, "—")) for dataset in counts] for label in labels])


def _render_overall(summary: dict) -> list[str]:
    """The overall table, with intervals and bold marks when the summary has them."""
    lines = [
        "## Overall results per model",
        "",
        "Rec. and Cls. use Predicted-mode conversations only.",
    ]
    if "intervals" in summary:
        method = summary["intervals"]["method"]
        lines += [
            f"Brackets give {method['level']:g}% intervals of a paired bootstrap over questions "
            f"({method['rounds']} rounds, seed {method['seed']}): the two meanings of an ambiguous question and its "
            "modes are drawn together, inside each dataset and subcategory. In each column, bold marks the best "
            "system and every system whose difference from the best has an interval that includes zero.",
        ]
    lines += [""]
    for dataset, by_model in summary["overall"].items():
        lines += [f"### {dataset}", ""]
        overall_intervals = _intervals_of(summary, "overall", dataset)
        rows = []
        for model, row in by_model.items():
            cells = [model]
            for column, _, _ in OVERALL_COLUMNS:
                entry = overall_intervals.get(column, {})
                shown = fmt_interval(fmt(row[column]), entry.get("intervals", {}).get(model))
                cells.append(f"**{shown}**" if model in entry.get("bold", []) else shown)
            rows.append(cells)
        lines += _table(["Model"] + [OVERALL_HEADERS[column] for column, _, _ in OVERALL_COLUMNS], rows)
    return lines


def _render_modes(summary: dict) -> list[str]:
    """The mode table, averaged over the listed models."""
    lines = ["## Category usage modes", "", "Averaged over the listed models.", ""]
    rows = []
    averages: list[dict] = []
    for dataset, by_mode in summary["modes"].items():
        for mode, values in by_mode.items():
            mode_intervals = _intervals_of(summary, "modes", dataset, mode)
            rows.append([dataset, MODE_LABELS[mode]]
                        + [fmt_interval(fmt_average(values[name]), mode_intervals.get(name)) for name in MODE_TABLE_METRICS]
                        + [str(values["ex"]["n_runs"])])
            averages += [values[name] for name in MODE_TABLE_METRICS]
    lines += _table(["Dataset", "Mode", "EX (Ans.)", "EX (Amb.)", "FB", "EX", "Rec.", "Cls.", "Runs"], rows)
    return lines + _partial_note(averages)


def _averaged_interaction_table(by_mode: dict, intervals: dict) -> list[str]:
    """Interaction-statistics rows for the given modes, with run counts where runs are missing, intervals and the note."""
    rows = [[MODE_LABELS[mode]] + [fmt_interval(fmt_average(values[name], DISPLAY_DIGITS.get(name, 1)),
                                                intervals.get(mode, {}).get(name), DISPLAY_DIGITS.get(name, 1))
                                   for name in INTERACTION_METRICS]
            for mode, values in by_mode.items()]
    averages = [values[name] for values in by_mode.values() for name in INTERACTION_METRICS]
    return _table(["Mode"] + INTERACTION_HEADER, rows) + _partial_note(averages)


def _render_interaction(summary: dict) -> list[str]:
    """Interaction statistics, averaged over the listed models, over all datasets and per dataset."""
    lines = ["## Interaction statistics", "",
             "Ambiguous questions, averaged over the listed models and all datasets. "
             "TTR covers only the conversations that reach a Relevant clarification (Reach %).", ""]
    lines += _averaged_interaction_table(summary["interaction"]["all_datasets"],
                                         _intervals_of(summary, "interaction", "all_datasets"))
    for dataset, by_mode in summary["interaction"]["by_dataset"].items():
        lines += [f"### {dataset}, averaged over the listed models", ""]
        lines += _averaged_interaction_table(by_mode, _intervals_of(summary, "interaction", "by_dataset", dataset))
    return lines


def _render_per_model_interaction(summary: dict) -> list[str]:
    """The appendix tables of interaction statistics per model and mode."""
    lines = ["## Interaction statistics per model (appendix tables)", ""]
    for dataset, by_model in summary["runs"].items():
        lines += [f"### {dataset}", ""]
        rows = [[model, MODE_LABELS[mode]] + [fmt(values["interaction"][name]["value"], DISPLAY_DIGITS.get(name, 1))
                                              for name in INTERACTION_METRICS]
                for model, by_mode in by_model.items() for mode, values in by_mode.items()]
        lines += _table(["Model", "Mode"] + INTERACTION_HEADER, rows)
    return lines


def _render_hedging(summary: dict) -> list[str]:
    """The appendix table on hedging: answers to an ambiguous question that pass both meanings."""
    lines = ["## Hedging on ambiguous questions per model (appendix)", "",
             "EX accepts extra columns, so one answer can pass both meanings of an ambiguous question: it needs "
             "the row count of both references and, in the same rows, the columns of both meanings. Hedge % is "
             "the share of correct ambiguous answers that also pass the other meaning. EX w/o hedges counts them "
             "as wrong. Without Rel. % is the share of hedges that no Relevant clarification preceded. "
             "Hedgeable % is the share of ambiguous conversations whose two references return the same number "
             "of rows, the only pairs where some answer can pass both. It is a ceiling: a system can write such "
             "an answer only when it can compute both meanings, which it cannot when they differ in a fact that "
             "only the user knows, as in Missing User Knowledge.", ""]
    for dataset, by_model in summary["runs"].items():
        lines += [f"### {dataset}", ""]
        rows = [[model, MODE_LABELS[mode], fmt(values["ex_ambiguous"]["value"]),
                 fmt(values["hedging"]["ex_without_hedges"]["value"]), fmt(values["hedging"]["hedge_rate"]["value"]),
                 fmt(values["hedging"]["hedged_without_relevant"]["value"]), fmt(values["hedging"]["hedgeable"]["value"])]
                for model, by_mode in by_model.items() for mode, values in by_mode.items()]
        lines += _table(["Model", "Mode", "EX (Amb.)", "EX w/o hedges", "Hedge %", "Without Rel. %", "Hedgeable %"], rows)
    return lines


def _render_turns_to_relevant(summary: dict) -> list[str]:
    """TTR per model and mode, with the share of conversations that reach a Relevant clarification."""
    lines = ["## Turns to Relevant", "",
             "TTR with, in parentheses, the share of ambiguous conversations that reach a Relevant clarification.", ""]
    for dataset, by_model in summary["runs"].items():
        lines += [f"### {dataset}", ""]
        rows = []
        for model, by_mode in by_model.items():
            cells = []
            for mode in MODES:
                stats = by_mode[mode]["interaction"] if mode in by_mode else None
                cells.append("—" if stats is None else
                             f"{fmt(stats['ttr']['value'], DISPLAY_DIGITS['ttr'])} ({fmt(stats['reach_rate']['value'])}%)")
            rows.append([model] + cells)
        lines += _table(["Model"] + [MODE_LABELS[mode] for mode in MODES], rows)
    return lines


def _render_per_subcategory(summary: dict) -> list[str]:
    """The per-subcategory scores averaged over the listed models, with intervals."""
    lines = ["## Per-subcategory results", "",
             "EX for answerable and ambiguous subcategories, FB for unanswerable ones, averaged over the listed models.", ""]
    for dataset, by_mode in summary["per_subcategory"].items():
        lines += [f"### {dataset}", ""]
        labels = list(dict.fromkeys(label for mode_rows in by_mode.values() for label in mode_rows))
        rows = []
        for label in labels:
            metric = next(mode_rows[label]["metric"] for mode_rows in by_mode.values() if label in mode_rows)
            rows.append([label, metric.upper()]
                        + [fmt_interval(fmt_average(by_mode[mode][label][AVERAGE_ROW]),
                                        _intervals_of(summary, "per_subcategory", dataset, mode, label).get(AVERAGE_ROW))
                           if label in by_mode[mode] else "—"
                           for mode in by_mode])
        lines += _table(["Subcategory", "Metric"] + [MODE_LABELS[mode] for mode in by_mode], rows)
        averages = [mode_rows[label][AVERAGE_ROW] for mode_rows in by_mode.values() for label in mode_rows]
        lines += _partial_note(averages)
    return lines


def render_markdown(summary: dict) -> str:
    """Render the summary as Markdown tables, rounded for display only."""
    lines = (_render_counts(summary) + _render_overall(summary) + _render_modes(summary)
             + _render_interaction(summary) + _render_per_model_interaction(summary) + _render_hedging(summary)
             + _render_turns_to_relevant(summary) + _render_per_subcategory(summary))
    return "\n".join(lines)
