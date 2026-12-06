"""Label following (main part): on ambiguous questions that the system's classifier calls answerable, how often
each system still asks in Predicted mode, against Taxonomy-Only and Ground Truth on the same questions, and its EX.
Writes extra.md to the output folder.
"""
from ..common import Printer, bootstrap_draws, parse_args, table_systems
from .common import DATASETS, Boot, fmt, load, save


def label_following(P, B, systems):
    """2. Ambiguous questions that the classifier calls answerable: asking and EX by mode."""
    P("\n## 2. Ambiguous questions that the system's classifier calls answerable: share with at least one clarification and EX, by mode (both datasets)\n")
    P("| system | n | asked Pred. | asked Tax.-Only | asked GT | EX Pred. | EX Tax.-Only | EX GT | Pred. - Tax.-Only EX [95% CI] |")
    P("|---|---|---|---|---|---|---|---|---|")
    for s in systems:
        def m(ds, s=s):
            p = B.runs[(ds, s, "predicted")]
            return ((p.type == "ambiguous") & (p.ptype == "answerable")).to_numpy()
        res = {mo: B.run(s, mo, "asked", DATASETS, m)[0] for mo in ["predicted", "no_category", "ground_truth"]}
        ex = {mo: B.run(s, mo, "solved", DATASETS, m) for mo in ["predicted", "no_category", "ground_truth"]}
        n = ex["predicted"][3]
        P(f"| {s} | {n} | {res['predicted']:.1f} | {res['no_category']:.1f} | {res['ground_truth']:.1f} | {ex['predicted'][0]:.1f} | {ex['no_category'][0]:.1f} | {ex['ground_truth'][0]:.1f} | {fmt(ex['predicted'][0] - ex['no_category'][0], ex['predicted'][1] - ex['no_category'][1], True)} |")


def main(argv=None):
    args = parse_args(argv)
    df = load(args.flat)
    systems = table_systems(df.system)
    B = Boot(df, bootstrap_draws(args.flat, args.questions_dir))
    P = Printer()
    label_following(P, B, systems)
    save(args.output_dir, "extra.md", P.text())


if __name__ == "__main__":
    main()
