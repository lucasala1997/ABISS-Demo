"""Result analysis of the benchmark runs.

The package reads an explicit list of interaction result files, one per system and
dataset, and computes the paper's tables:

- the overall table: Rec., Cls., EX and FB per model and dataset, with 95% intervals and bold
  marks from one paired bootstrap over questions (intervals.py);
- the mode table: the comparison of the category uses, averaged over the chosen models;
- the interaction statistics, averaged over the chosen models and per model, with Turns to
  Relevant always reported together with its reach rate;
- the per-subcategory results, and an appendix table on hedging: answers to an ambiguous
  question that also pass the other meaning's reference.

The outputs are `summary.json`, with every number and interval, `tables.md` and, with
`--figure`, `per_subcategory.png`. Recognition and classification come from Predicted-mode
conversations only. Averages over models are means of unrounded per-model values, and
values are rounded only for display. Inputs are explicit, and the analysis refuses an output
that would overwrite an input file.

Usage (from the repository root):

    python -m analysis.results --inputs RUN.json [RUN.json ...] --average-models MODEL [MODEL ...] --output-dir DIR
    python -m analysis.results --manifest MANIFEST.json --output-dir DIR

The models to average over have no default: pass `--average-models`, or list them as
`average_models` in the manifest. `--bootstrap-rounds` (default 10,000, 0 leaves the
intervals out) and `--bootstrap-seed` set the bootstrap.
"""
