"""Figure 3 (Appendix A): per-subcategory EX and FB in the Ground Truth and Predicted modes.

It draws the released per-subcategory averages (over the systems that the summary averages) with their 95%
intervals as error bars, from per_subcategory.json written by latex_tables; values and
intervals are not recomputed.

Usage, from the root of the code:
    python -m analysis.paper.subcategory_figure --data OUT/per_subcategory.json --output figure3.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.results.figures import SHORT_LABELS  # noqa: E402
from analysis.results.metrics import SUBCATEGORY_ORDER, subcategory_label  # noqa: E402

SERIES = [('bird_dev', 'ground_truth', 'ABISS-BIRD (GT)', '#1f3556'),
          ('bird_dev', 'predicted', 'ABISS-BIRD (Pred.)', '#6b9ac4'),
          ('spider_test', 'ground_truth', 'ABISS-Spider (GT)', '#c0141f'),
          ('spider_test', 'predicted', 'ABISS-Spider (Pred.)', '#e8787e')]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, help="per_subcategory.json written by latex_tables")
    parser.add_argument("--output", required=True, help="PNG file")
    args = parser.parse_args()
    data = json.load(open(args.data))
    metric = {key.split('|')[2]: record['metric'] for key, record in data.items()}
    labels = [subcategory_label(key) for key in SUBCATEGORY_ORDER]
    ex_subs = [s for s in labels if metric[s] == 'ex']
    fb_subs = [s for s in labels if metric[s] == 'fb']
    plt.rcParams.update({'font.size': 8, 'axes.titleweight': 'bold', 'axes.titlesize': 8.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={'width_ratios': [len(ex_subs), len(fb_subs) + 0.6]})
    for ax, subs, title, ylabel in [(axes[0], ex_subs, 'Execution Accuracy by Subcategory', 'Execution Accuracy (%)'),
                                    (axes[1], fb_subs, 'Feedback Accuracy by Subcategory', 'Feedback Accuracy (%)')]:
        x = np.arange(len(subs)); w = 0.2
        for k, (ds, mode, label, color) in enumerate(SERIES):
            vals = [data[f'{ds}|{mode}|{s}'] for s in subs]
            v = np.array([r['value'] for r in vals])
            err = np.array([[r['value'] - r['lo'] for r in vals], [r['hi'] - r['value'] for r in vals]])
            ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=color, label=label, yerr=err,
                   error_kw={'elinewidth': 0.5, 'capsize': 1.2, 'ecolor': '#333333'})
        ax.set_xticks(x); ax.set_xticklabels([SHORT_LABELS[s] for s in subs], rotation=40, ha='right')
        ax.set_ylim(0, 105); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(axis='y', color='#e5e5e5'); ax.set_axisbelow(True)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.0)
    fig.savefig(args.output, dpi=300)
    print('saved', args.output)


if __name__ == "__main__":
    main()
