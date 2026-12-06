# Analysis

This document explains how to compute the paper's tables from the benchmark's result files, how the analysis computes its intervals, and the two controls of the feedback grading. [analysis/paper/README.md](../analysis/paper/README.md) documents the scripts that turn the analysis's output into the paper's tables and figures and that print the other numbers of the paper.

## The tables

[analysis/results/](../analysis/results) computes the paper's tables from an explicit list of result files, one per system and dataset:

```bash
python -m analysis.results \
  --inputs outputs/interaction/bird_qwen25_32b.json outputs/interaction/spider_qwen25_32b.json \
  --average-models <the models to average over> \
  --output-dir outputs/tables
```

Name the result files one by one, or list them in a manifest: a JSON file with a list `runs` of result files, relative to the manifest's folder, and an optional list `average_models`, passed with `--manifest runs.json` in place of `--inputs`. A glob such as `outputs/interaction/*.json` does not work, because the benchmark writes each result file's council-tracking file next to it, `<name>_council_tracking.json`, and the analysis refuses that file.

The output folder receives `summary.json`, with every number and interval, and `tables.md`, with the tables. `--figure` also draws `per_subcategory.png`, which needs matplotlib. The analysis refuses an output that would overwrite one of its input files.

The analysis puts result files into one table only when they share the settings that decide a number. [REPRODUCIBILITY.md](REPRODUCIBILITY.md#comparing-runs-with-the-papers) lists these settings and explains how a run of your own can share a table with the paper's runs.

## Intervals and tests

The overall table, the tables averaged over the models of `--average-models` and the per-subcategory averages in `tables.md` give a 95% interval for each score, and `summary.json` gives one for every score of every run. The per-model appendix tables of `tables.md` show no intervals, but `summary.json` holds them.

All intervals come from one paired bootstrap over questions. Each round draws the questions again inside each dataset and subcategory, keeps the two meanings of an ambiguous question and its category uses together, and scores every system and category use on the same draw. The default is 10,000 rounds, and `--bootstrap-rounds` and `--bootstrap-seed` set them. The summary records both. The datasets draw in name order, so the same seed gives the same intervals whatever the order of the input files, but an analysis of one dataset alone draws differently from an analysis of both.

Because all systems answer the same questions, a difference is read from the interval of the difference itself, not from overlapping intervals. In each column of the overall table, bold marks the best system and every system whose difference from the best has an interval that includes zero. These intervals are not corrected for multiple comparisons.

The summary also gives every pairwise difference of those columns, and the difference between the Ground Truth category use and each other category use, with a 95% interval and a bootstrap p-value. Holm's correction adjusts the p-values (`p_holm`), not the intervals, within two families: all pairs of one column of the overall table on one dataset, and the per-model rows of one metric's difference between Ground Truth and one other category use, on one dataset. The difference of the models' average has a p-value without Holm's correction.

## Hedged answers

EX accepts extra columns, so an answer with the row count of both references that carries both meanings' columns in the same rows passes either meaning of an ambiguous question. The benchmark marks each correct ambiguous answer that also passes the other meaning's reference (`hedged`), and each pair whose two references return the same number of rows (`hedgeable`), the only pairs where some answer can pass both. That share is a ceiling, not a rate that systems can reach. In Missing User Knowledge, for example, the two meanings differ in a fact that only the user knows, so no system can write both.

An appendix table of `tables.md` gives, per model and category use, the share of hedged answers, EX without them, the share of hedges without a Relevant clarification, and the share of hedgeable conversations. Each SQL answer to an ambiguous meaning also records whether it passes the other meaning's reference (`matches_other_meaning`), correct or not, so that a wrong answer that took the other reading can be told apart from a wrong query.

## Controls of the feedback grading

Two controls check whether FB accepts feedback that does not explain the question. They run on GPUs with the graders, settings and databases of a benchmark run. `--db_root_path` is needed, because the grading prompt shows the database schema.

```bash
python -m analysis.feedback_negative_control --help
```

The default control (`--control donor`) grades each unanswerable question with another question's feedback. With `--control generic`, the control grades one fixed feedback that names no reason, "The database does not contain the information needed to answer this question.", once per unanswerable question. A high acceptance in either control means that FB accepts feedback that does not explain the question. Like the benchmark, the control flags the grades of a grader that is also the tested system's model.
