"""The category distribution of the generated datasets (the bar chart of Appendix D).

It counts the questions of each subcategory in ABISS-BIRD and ABISS-Spider and draws them
side by side, with the plotting style of the submitted paper. dataset_stats prints the same
counts (per_subcategory_questions).

Usage, from the root of the code:
    python -m analysis.paper.category_figure --questions-dir QUESTIONS_DIR --output-dir OUT
QUESTIONS_DIR holds the generated question files {dataset}_three_models.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


def get_category_label(record: dict) -> str:
    name = record["category"]["name"]
    subname = record["category"]["subname"]
    return f"{name} - {subname}" if subname else name


def generate_category_comparison(bird_questions, spider_questions, output_dir):
    """Generate combined category distribution bar chart."""
    sns.set_style("whitegrid")

    bird_cats = Counter(get_category_label(q) for q in bird_questions)
    spider_cats = Counter(get_category_label(q) for q in spider_questions)

    all_cats = sorted(set(list(bird_cats.keys()) + list(spider_cats.keys())))

    short_names = {
        'Answerable - With Evidence': 'Ans. w/ Ev.',
        'Answerable - Without Evidence': 'Ans. w/o Ev.',
        'Conflicting Knowledge': 'Confl. Know.',
        'Improper Question': 'Improper Q.',
        'Lexical Vagueness': 'Lex. Vague.',
        'Missing External Knowledge': 'Miss. Ext. K.',
        'Missing Schema Elements - Missing Entities or Attributes': 'Miss. Sch. Ent.',
        'Missing Schema Elements - Missing Relationships': 'Miss. Sch. Rel.',
        'Missing User Knowledge': 'Miss. User K.',
        'Semantic Mapping Ambiguity - Entity Ambiguity': 'Sem. Entity',
        'Semantic Mapping Ambiguity - Lexical Overlap': 'Sem. Lexical',
        'Structure Ambiguity - Attachment Ambiguity': 'Struct. Attach.',
        'Structure Ambiguity - Scope Ambiguity': 'Struct. Scope',
    }

    labels = [short_names.get(c, c) for c in all_cats]
    bird_vals = [bird_cats.get(c, 0) for c in all_cats]
    spider_vals = [spider_cats.get(c, 0) for c in all_cats]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width/2, bird_vals, width, label=f"BIRD ({len(bird_questions)})", color="#1d3557")
    ax.bar(x + width/2, spider_vals, width, label=f"Spider ({len(spider_questions)})", color="#e63946")

    ax.set_ylabel('Number of Questions', fontsize=15)
    ax.set_title('Category Distribution: BIRD vs Spider', fontsize=17, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=16)
    ax.tick_params(axis='y', labelsize=14)
    ax.legend(fontsize=17)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path / "category_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved category comparison chart to {out_path / 'category_comparison.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions-dir", required=True, help="folder of the generated question files")
    parser.add_argument("--output-dir", required=True, help="folder for category_comparison.png")
    args = parser.parse_args()
    bird = json.load(open(f"{args.questions_dir}/bird_dev_three_models.json"))
    spider = json.load(open(f"{args.questions_dir}/spider_test_three_models.json"))
    generate_category_comparison(bird, spider, args.output_dir)


if __name__ == "__main__":
    main()
