"""The paper's result tables and the data of its per-subcategory figure, from the released analysis.

Every printed value, interval and bold mark comes from summary.json, the output of
`python -m analysis.results` on the main part (one source). A value is printed with one
decimal, two for Turns and TTR (tables.md prints Turns with one). Its interval is printed
as the distances from the printed value to the printed bounds (the paper's \\ci macro), so
that a reader can rebuild the released [low, high] exactly. Bold is the released bold set:
the best system and every system whose paired difference from it includes zero.

Outputs: table1.tex (Table 1, overall results), table2.tex (Table 2, category usage
modes with their scores and dialogue statistics), table_dialogue_bird_dev.tex and
table_dialogue_spider_test.tex (Appendix G's dialogue statistics per model), and
per_subcategory.json (the data of Figure 3, which subcategory_figure draws).

Usage, from the root of the code:
    python -m analysis.paper.latex_tables --summary ANALYSIS/summary.json --output-dir OUT
"""
import argparse
import hashlib
import json
import pathlib
from decimal import Decimal

from analysis.results.intervals import OVERALL_COLUMNS
from analysis.results.metrics import MODE_LABELS, MODES

DS = ['bird_dev', 'spider_test']
DSNAME = {'bird_dev': 'BIRD', 'spider_test': 'Spider'}
ORDER = [  # council first, then the held-out system and the other open systems, then the API system, as in Table 1
    ('Qwen3.5-122B-A10B-FP8', 'Qwen3.5', '122B'),
    ('gpt-oss-120b', 'GPT-OSS', '120B'),
    ('NVIDIA-Nemotron-3-Super-120B-A12B-FP8', 'Nemotron', '120B'),
    None,
    ('Qwen3.8-Flash-Next-FP8', 'Qwen3.8-Flash$^\\dagger$', '125B'),
    ('Qwen2.5-Coder-32B-Instruct', 'Qwen2.5-Coder-32B', '32B'),
    ('Qwen2.5-32B-Instruct', 'Qwen2.5-32B', '32B'),
    ('gemma-3-27b-it', 'Gemma-3-27B', '27B'),
    ('Mistral-Small-3.2-24B-Instruct-2506', 'Mistral-Small-24B', '24B'),
    ('Qwen2.5-7B-Instruct', 'Qwen2.5-7B', '7B'),
    None,
    ('claude-haiku-5-5', 'Claude Haiku 5.5$^\\ddagger$', '--'),
]


def listed(summary: dict) -> list:
    """The rows of ORDER whose system the summary has, with a separator only between two blocks of rows."""
    present = summary['overall'][DS[0]]
    rows = [row for row in ORDER if row is None or row[0] in present]
    kept = []
    for row in rows:
        if row is None and (not kept or kept[-1] is None):
            continue
        kept.append(row)
    return kept[:-1] if kept and kept[-1] is None else kept


def fmt(x, d=1):
    return f'{x:.{d}f}'


def cell(v, lo, hi, d=1, bold=False):
    """Value with the distances to the bounds of its interval, as the main analysis's tables print them."""
    pv, plo, phi = Decimal(fmt(v, d)), Decimal(fmt(lo, d)), Decimal(fmt(hi, d))
    up, down = phi - pv, pv - plo
    val = fmt(v, d)
    if bold:
        val = '\\textbf{' + val + '}'
    return f'{val}\\ci{{{up}}}{{{down}}}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--summary", required=True, help="summary.json of the released analysis")
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()
    summary_path, out_dir = args.summary, args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    S = json.load(open(summary_path))
    IV = S['intervals']

    # ---- Table 1: overall results, Predicted and Ground Truth side by side ----
    lines = ['\\begin{tabular}{@{}ll' + 'r' * 12 + '@{}}', '\\toprule',
             '& & \\multicolumn{6}{c}{\\textbf{ABISS-BIRD}} & \\multicolumn{6}{c}{\\textbf{ABISS-Spider}} \\\\',
             '\\cmidrule(lr){3-8} \\cmidrule(lr){9-14}',
             '& & & & \\multicolumn{2}{c}{\\textbf{EX}} & \\multicolumn{2}{c}{\\textbf{FB}} & & & '
             '\\multicolumn{2}{c}{\\textbf{EX}} & \\multicolumn{2}{c}{\\textbf{FB}} \\\\',
             '\\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){11-12} \\cmidrule(lr){13-14}',
             '\\textbf{Model} & \\textbf{Size} & \\textbf{Rec.} & \\textbf{Cls.} & \\textbf{Pred.} & \\textbf{GT} & '
             '\\textbf{Pred.} & \\textbf{GT} & \\textbf{Rec.} & \\textbf{Cls.} & \\textbf{Pred.} & \\textbf{GT} & '
             '\\textbf{Pred.} & \\textbf{GT} \\\\', '\\midrule']
    for row in listed(S):
        if row is None:
            lines.append('\\midrule')
            continue
        sysname, short, size = row
        cells = [short, size]
        for ds in DS:
            for m, _, _ in OVERALL_COLUMNS:
                o = IV['overall'][ds][m]
                lo, hi = o['intervals'][sysname]
                cells.append(cell(S['overall'][ds][sysname][m], lo, hi, bold=sysname in o['bold']))
        lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (out_dir / 'table1.tex').write_text('\n'.join(lines) + '\n')

    # ---- Table 2: category usage modes, scores and dialogue statistics, per dataset ----
    SCORES = ['ex_answerable', 'ex_ambiguous', 'fb']
    DIAL = [('clar_pct', 1), ('rel', 1), ('tech', 1), ('irrel', 1), ('air', 1), ('reach_rate', 1), ('ttr', 2)]
    lines = ['\\begin{tabular}{@{}ll' + 'r' * (len(SCORES) + len(DIAL)) + '@{}}',
             '\\toprule',
             '& & \\multicolumn{3}{c}{\\textbf{Scores}} & \\multicolumn{7}{c}{\\textbf{Dialogue on ambiguous questions}} \\\\',
             '\\cmidrule(lr){3-5} \\cmidrule(lr){6-12}',
             '& \\textbf{Mode} & \\textbf{EX Ans.} & \\textbf{EX Amb.} & \\textbf{FB} & \\textbf{Clar.} & \\textbf{Rel.} & '
             '\\textbf{Tech.} & \\textbf{Irrel.} & \\textbf{AIR} & \\textbf{Reach} & \\textbf{TTR} \\\\']
    for ds in DS:
        lines.append('\\midrule')
        for i, mode in enumerate(MODES):
            cells = [f'\\multirow{{4}}{{*}}{{{DSNAME[ds]}}}' if i == 0 else '', MODE_LABELS[mode]]
            for m in SCORES:
                v = S['modes'][ds][mode][m]['value']
                lo, hi = IV['modes'][ds][mode][m]
                cells.append(cell(v, lo, hi))
            for m, d in DIAL:
                v = S['interaction']['by_dataset'][ds][mode][m]['value']
                lo, hi = IV['interaction']['by_dataset'][ds][mode][m]
                cells.append(cell(v, lo, hi, d))
            lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (out_dir / 'table2.tex').write_text('\n'.join(lines) + '\n')

    # ---- Appendix tables: dialogue statistics per system and mode ----
    APP = [('interaction.avg_turns', 'avg_turns', 2), ('interaction.clar_pct', 'clar_pct', 1), ('interaction.rel', 'rel', 1),
           ('interaction.tech', 'tech', 1), ('interaction.irrel', 'irrel', 1), ('interaction.air', 'air', 1),
           ('interaction.reach_rate', 'reach_rate', 1), ('interaction.ttr', 'ttr', 2)]
    for ds in DS:
        lines = ['\\begin{tabular}{@{}ll' + 'r' * len(APP) + '@{}}', '\\toprule',
                 '& & & & \\multicolumn{3}{c}{\\textbf{Relevancy (\\%)}} & & & \\\\', '\\cmidrule(lr){5-7}',
                 '\\textbf{Model} & \\textbf{Mode} & \\textbf{Turns} & \\textbf{Clar.} & \\textbf{Rel.} & \\textbf{Tech.} & '
                 '\\textbf{Irrel.} & \\textbf{AIR} & \\textbf{Reach} & \\textbf{TTR} \\\\']
        for row in listed(S):
            if row is None:
                continue
            sysname, short, _ = row
            lines.append('\\midrule')
            for i, mode in enumerate(MODES):
                inter = S['runs'][ds][sysname][mode]['interaction']
                cells = [f'\\multirow{{4}}{{*}}{{{short}}}' if i == 0 else '', MODE_LABELS[mode]]
                for key, m, d in APP:
                    lo, hi = IV['runs'][ds][sysname][mode][key]
                    if lo is None or inter[m]['denominator'] == 0:
                        cells.append('--')
                    else:
                        cells.append(cell(inter[m]['value'], lo, hi, d))
                lines.append(' & '.join(cells) + ' \\\\')
        lines += ['\\bottomrule', '\\end{tabular}']
        (out_dir / f'table_dialogue_{ds}.tex').write_text('\n'.join(lines) + '\n')

    # ---- Figure data: per-subcategory averages with intervals ----
    fig = {}
    for ds in DS:
        for mode in ['ground_truth', 'predicted']:
            for sub, rec in S['per_subcategory'][ds][mode].items():
                lo, hi = IV['per_subcategory'][ds][mode][sub]['average']
                fig[f'{ds}|{mode}|{sub}'] = {'metric': rec['metric'], 'value': rec['average']['value'], 'lo': lo, 'hi': hi}
    (out_dir / 'per_subcategory.json').write_text(json.dumps(fig, indent=1))
    src = hashlib.sha256(open(summary_path, 'rb').read()).hexdigest()
    (out_dir / 'SOURCE.txt').write_text(f'{summary_path}\nsha256 {src}\n')
    print('written to', out_dir, 'from', src[:12])


if __name__ == "__main__":
    main()
