"""Per-subcategory figure of the main analysis (`--figure`). The paper's per-subcategory figure is drawn by
analysis.paper.subcategory_figure, which takes these short labels.

An undefined value is drawn as an "n/a" mark instead of a bar of height zero, so that it
cannot look like 0%. The FB panel says "Feedback Accuracy", the name of FB in the paper.
"""
from pathlib import Path

from analysis.results.intervals import AVERAGE_ROW
from analysis.results.metrics import MODE_LABELS, SUBCATEGORY_ORDER, subcategory_label


SHORT_LABELS: dict[str, str] = {
    "Answerable / Without Evidence": "Ans. w/o Ev.",
    "Answerable / With Evidence": "Ans. w/ Ev.",
    "Conflicting Knowledge": "Conf. Know.",
    "Lexical Vagueness": "Lex. Vag.",
    "Missing User Knowledge": "Miss. User Know.",
    "Semantic Mapping Ambiguity / Entity Ambiguity": "Sem. Entity",
    "Semantic Mapping Ambiguity / Lexical Overlap": "Sem. Lex. Ov.",
    "Structure Ambiguity / Attachment Ambiguity": "Struct. Attach.",
    "Structure Ambiguity / Scope Ambiguity": "Struct. Scope",
    "Improper Question": "Imp. Q.",
    "Missing External Knowledge": "Miss. Ext. Know.",
    "Missing Schema Elements / Missing Entities or Attributes": "Miss. Sch. Ent./Attr.",
    "Missing Schema Elements / Missing Relationships": "Miss. Sch. Rel.",
}
COLORS: list[str] = ["#1d3557", "#6b9ac4", "#c1121f", "#e8787f"]


def plot_per_subcategory(per_subcategory: dict, output_path: Path) -> None:
    """Draw EX (answerable and ambiguous) and FB (unanswerable) per subcategory,
    for the Ground Truth and Predicted modes of every dataset."""
    # Imported here so the tables need no matplotlib.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    configs = [(dataset, mode) for dataset in per_subcategory for mode in ("ground_truth", "predicted")
               if mode in per_subcategory[dataset]]
    order = [subcategory_label(key) for key in SUBCATEGORY_ORDER]
    present = {label for dataset, mode in configs for label in per_subcategory[dataset][mode]}
    labels = [label for label in order if label in present] + sorted(present - set(order))

    def metric_of(label: str) -> str:
        """'ex' or 'fb', the metric that the per-subcategory table uses for this subcategory."""
        return next(per_subcategory[d][m][label]["metric"] for d, m in configs if label in per_subcategory[d][m])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_ex, ax_fb) = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [2.2, 1]})
    # Four bars 0.2 apart and 0.18 wide, which leaves a small gap between bars.
    spacing = 0.8 / max(len(configs), 1)
    bar_width = 0.9 * spacing
    offsets = [(index - (len(configs) - 1) / 2) * spacing for index in range(len(configs))]

    for ax, metric, ylabel, title in ((ax_ex, "ex", "Execution Accuracy (%)", "Execution Accuracy by Category"),
                                      (ax_fb, "fb", "Feedback Accuracy (%)", "Feedback Accuracy by Category")):
        selected = [label for label in labels if metric_of(label) == metric]
        x = np.arange(len(selected))
        drawn: list[float] = []
        for index, (dataset, mode) in enumerate(configs):
            rows = per_subcategory[dataset][mode]
            values = [rows[label][AVERAGE_ROW]["value"] if label in rows else None for label in selected]
            drawn += [value for value in values if value is not None]
            heights = [np.nan if value is None else value for value in values]
            ax.bar(x + offsets[index], heights, bar_width, color=COLORS[index % len(COLORS)],
                   label=f"{dataset} ({MODE_LABELS[mode]})")
            # A missing value gets a mark, because a bar of height zero would look like 0%.
            for position, value in zip(x + offsets[index], values):
                if value is None:
                    ax.text(position, 1, "n/a", rotation=90, ha="center", va="bottom", fontsize=7)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LABELS.get(label, label) for label in selected], rotation=45, ha="right", fontsize=10)
        # EX scales to its maximum, and FB is fixed at 0 to 105.
        ax.set_ylim(0, max(drawn) * 1.15 if metric == "ex" and drawn else 105)
        ax.grid(axis="y", alpha=0.3)

    handles, legend_labels = ax_ex.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=len(configs), fontsize=11, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
