"""Explicit classification against the implicit diagnosis of the dialogue (main part): the type that the
classifier predicts against the type that the first action of the dialogue treats the question as (SQL = answerable,
clarification = ambiguous, feedback = unanswerable), per mode, as the mean over the systems and per system.
Writes systems.md to the output folder.
"""
import numpy as np

from ..common import MODES, Printer, bootstrap_draws, parse_args, table_systems
from .common import DATASETS, Boot, excludes_zero, fmt, load, save


def explicit_recall(B, s, mask, datasets):
    """The share of a system's questions in mask (a function of the dataset, as Boot.of_type gives) whose type its
    classifier recognizes (Predicted mode), pooled over the datasets: (point, draws, numerator, denominator)."""
    return B.run(s, "predicted", "rec_ok", datasets, mask)


def implicit_recall(B, s, mode, mask, datasets):
    """The share of a system's questions in mask whose type the first action of its dialogue in a mode treats as the
    question's type, pooled over the datasets: (point, draws, numerator, denominator)."""
    return B.run(s, mode, "implicit_ok", datasets, mask)


def explicit_and_implicit(P, B, systems):
    """1. Explicit recognition by the classifier against the implicit recognition of the dialogue's first action."""
    P("## 1. Explicit recognition (classifier, Predicted mode) vs implicit recognition (first action of the dialogue), mean over systems, both datasets\n")
    P("Implicit recognition: the first turn is SQL for an answerable question, a clarification for an ambiguous one, feedback for an unanswerable one.\n")
    P("| true type | explicit Rec | implicit GT | implicit Pred. | implicit Tax.-Only | implicit Tax.-Free | Tax.-Free - explicit [95% CI] | systems Tax.-Free > explicit sig. / n.s. / < |")
    P("|---|---|---|---|---|---|---|---|")
    for t in ["answerable", "ambiguous", "unanswerable", "all"]:
        mask = None if t == "all" else B.of_type(t)
        ex_p, ex_d, _ = B.mean("predicted", "rec_ok", DATASETS, mask)
        imp = {m: B.mean(m, "implicit_ok", DATASETS, mask) for m in MODES}
        d = imp["no_taxonomy"][1] - ex_d
        signs = []
        for s in systems:
            a = B.run(s, "no_taxonomy", "implicit_ok", DATASETS, mask)
            b = B.run(s, "predicted", "rec_ok", DATASETS, mask)
            signs.append(excludes_zero(a[1] - b[1]))
        P(f"| {t} | {ex_p:.1f} | " + " | ".join(f"{imp[m][0]:.1f}" for m in MODES)
          + f" | {fmt(imp['no_taxonomy'][0] - ex_p, d, True)} | {signs.count(1)} / {signs.count(0)} / {signs.count(-1)} |")

    P("\n### Macro implicit recognition per system (mean of the three type recalls), both datasets\n")
    P("| system | explicit macro | implicit Tax.-Free macro | implicit Tax.-Only macro | explicit amb recall | implicit Tax.-Free amb (first = clarification) | explicit un recall | implicit Tax.-Free un (first = feedback) |")
    P("|---|---|---|---|---|---|---|---|")
    for s in systems:
        e = [explicit_recall(B, s, B.of_type(t), DATASETS)[0] for t in ["answerable", "ambiguous", "unanswerable"]]
        i_tf = [implicit_recall(B, s, "no_taxonomy", B.of_type(t), DATASETS)[0] for t in ["answerable", "ambiguous", "unanswerable"]]
        i_to = [implicit_recall(B, s, "no_category", B.of_type(t), DATASETS)[0] for t in ["answerable", "ambiguous", "unanswerable"]]
        P(f"| {s} | {np.mean(e):.1f} | {np.mean(i_tf):.1f} | {np.mean(i_to):.1f} | {e[1]:.1f} | {i_tf[1]:.1f} | {e[2]:.1f} | {i_tf[2]:.1f} |")


def main(argv=None):
    args = parse_args(argv)
    df = load(args.flat)
    systems = table_systems(df.system)
    B = Boot(df, bootstrap_draws(args.flat, args.questions_dir))
    P = Printer()
    explicit_and_implicit(P, B, systems)
    save(args.output_dir, "systems.md", P.text())


if __name__ == "__main__":
    main()
