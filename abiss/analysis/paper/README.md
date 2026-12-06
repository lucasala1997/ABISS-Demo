# Scripts behind the numbers of the paper

This folder holds the scripts that print the numbers of the ABISS paper (EACL 2027) that the main analysis (`python -m analysis.results`) does not print by itself. The main analysis computes every value, interval and bold mark of the result tables. This folder turns its output into the paper's tables and figures, and computes the numbers of the text: the statistics of the generated datasets, the validation funnel, the patterns of Section 6, and the checks and further results of the appendices. `NUMBERS.md` lists every number of the paper with the command that prints it.

Every command runs from the root of the code, in the environment of `requirements.txt`, which includes the pandas that `common.py` and the analyses of the subfolders use. No script searches a folder for its inputs or writes next to itself: each one reads the files that it is given and writes only to the output that it is asked for.

## Inputs

- **The benchmark's result files**: one JSON file per system and dataset for each part of the benchmark: the main benchmark (`main_*`), the floor, where the system must answer at once (`floor_*`), and the oracle, where each ambiguous question starts with a completed clarification (`oracle_*`).
- **The generated question files** (`QUESTIONS_DIR`): `bird_dev_three_models.json` and `spider_test_three_models.json`, the questions of ABISS-BIRD and ABISS-Spider with their category, writer model, style and difficulty, and the ambiguity group that joins the two meanings of an ambiguous pair.
- **The generation's council tracking files** (`TRACKING_DIR`): `{dataset}_three_models_council_tracking.json`, which record every vote of the validation pipeline.
- **The tables of the questions that the council voted on** (`CATEGORIES_DIR`), for `council_disagreement` only: `{dataset}_three_models_validation_categories.json`, which ship next to the tracking files and give the writer, category, subcategory and ambiguity group of every question that a stage of the validation voted on. The tracking files do not record a question's category, subcategory or ambiguity group, which that script needs.
- **The main analysis's summary** (`summary.json`): the output of `python -m analysis.results` on the main part of the benchmark.
- **The databases** of BIRD (dev) and Spider (test), for `unanswerable.exec_unans_sql` only.

## Order

1. Flatten the result files into the two tables that most scripts read, one line per conversation and one record per question:

   ```bash
   python -m analysis.paper.flatten --main $(ls RESULTS/main_*.json | grep -v _council_tracking) \
       --floor $(ls RESULTS/floor_*.json | grep -v _council_tracking) \
       --oracle $(ls RESULTS/oracle_*.json | grep -v _council_tracking) --output-dir FLAT
   ```

   The results folder also holds each run's council tracking file (`*_council_tracking.json`), which is not a result file, so the command leaves those files out. The output holds the main part first, then the floor and the oracle, with the result files of each part in sorted order.

2. Run any other script; its `--help` names its inputs. The scripts of `diagnosis/`, `interaction/`, `crosscuts/` and `unanswerable/` share `common.py` (the system names, the labels, the readers of the inputs, the bootstrap draws and the ratio of two sums with its value in each round) and their subfolder's `common.py`, and take the same arguments, for example:

   ```bash
   python -m analysis.paper.interaction.a2_decomposition --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
   ```

   `unanswerable.exec_unans_sql` runs no bootstrap and takes the database folders in place of `--questions-dir`, and `diagnosis.a01_reproduce` runs no bootstrap and takes no `--questions-dir`. The scripts of `crosscuts/` that only print (`dataset_differences`, `difficulty_style`, `operations` and `writer_effects`) need no `--output-dir`. The scripts of this folder that read the flat tables take the same `--flat FLAT`. Each script runs from its `main()`, so another script can import its functions: `size_groups` computes the values of its two size groups with the functions of the scripts that its docstring names.

   The scripts that read the flat tables compute every mean, pooled share, baseline and significance count over the systems that the tables hold. A system's name in the paper comes from `SYSTEM_NAMES` in `common.py`, which lists every tested system in the order of the paper's tables. Where a statistic needs what Claude Haiku 5.5 lacks, the open systems of `OPEN_SYSTEMS` take the place of the systems of the tables. Claude Haiku 5.5 has no public size, so it enters the mean over all systems of `size_groups` but neither of its two size groups. It takes no sampling seed, so `repeated_prompts` pools only the open systems, takes its largest difference over them and prints the rows of Claude Haiku 5.5 apart. `interaction.a1_interaction_stats` gives its rank correlation over all systems and again over the open systems. In `floor_dialogue_oracle`, `hedges`, `label_overrule` and `interaction/`, a table with only some systems, such as the tables of Claude Haiku 5.5 alone, gives the values of its own systems. On such a table, `interaction.a6_guesses` stops and the strong-default section of `interaction.a8_robustness` has no pair, because both take the default reading of a pair from at least ten floor answers on it, while one system gives at most eight (two meanings in four modes). Other scripts need certain systems: the two size groups need all nine open systems, the analyses of the council (`own_question_check`, `witness_check` and the writer scripts of `crosscuts/`) need the three council systems, and `own_question_check`, `crosscuts.operations` and `crosscuts.writer_effects` also need the held-out Qwen3.8-Flash. The scripts that read the summary average over its `average_models`.

   `crosscuts.writer_selection` reads the `validation_votes.json` that `crosscuts.extract_validation_votes` writes into the same output folder, so run that one first.

## Scripts

| Script | What it prints | Paper |
| --- | --- | --- |
| `flatten` | the tables of conversations and questions that the other scripts read | |
| `latex_tables` | Tables 1 and 2, the dialogue tables per model, the data of Figure 3 | Section 6, Appendix G |
| `subcategory_figure` | Figure 3, per-subcategory EX and FB | Appendix A |
| `category_figure` | the category distribution of the two datasets | Appendix D |
| `dataset_stats` | sizes, type shares, writer shares, coverage and difficulty of the datasets and the evaluated sets | Sections 4 and 6.1, Appendix D |
| `stage_funnel` | the removals of each validation stage, of the questions that enter it and of those that it checks | Section 4, Appendix B |
| `council_disagreement` | what each council member, deciding alone, would change in Stages 3 to 10, the writer's own votes on its questions, and the decisions that the writer rule changes | Appendix B |
| `mode_contrasts` | how many systems gain significantly from the Ground Truth mode | Section 6 |
| `floor_dialogue_oracle` | EX on ambiguous questions in the floor, the dialogue and the oracle | Section 6.4, Appendix J |
| `hedges`, `hedge_effects` | hedged answers, Lexical Overlap with and without them, their effect on EX | Appendix I |
| `own_question_check` | council systems on the questions that their own model wrote | Appendix I |
| `witness_check` | questions kept by a single Stage 6 witness, and whether being a witness helps | Appendix I |
| `repeated_prompts` | the conversations whose Predicted and Ground Truth modes ran the same prompt, and how often their scores differ | Appendices I and L |
| `label_overrule` | SQL written for unanswerable questions that the system's classifier misreads | Appendix J |
| `paired_comparison` | a paired comparison of two systems over the 28 scores of Tables 1 and 2 | Appendix J |
| `pair_resolution` | ambiguous pairs resolved for both users, and answers that take the other interpretation | Appendix J |
| `size_groups` | the values of the four large systems and of the other five open systems, with the mean over all systems, for the sentences that compare the two groups | Introduction, Section 6.3, Appendices A, I and J |
| `api_requests` | requests, refusals, answers without reasoning, tokens and cost of a system that answers through an API (Claude Haiku 5.5), from its result files | Appendices E and M |
| `diagnosis/` | recognition, classification and what the label supplies | Section 6.2, Appendices A, I and J |
| `interaction/` | asking, the dialogue statistics, the decomposition of the loss and the default reading | Introduction, Sections 6.3 and 6.4, Appendix J |
| `crosscuts/` | datasets, writers, difficulty, style and failures of operation | Appendices E and J |
| `unanswerable/` | SQL on unanswerable questions by subcategory, after asking and in the floor, the effect of the system's own classification on it, and what that SQL returns | Appendices A and J |
| `qwen_only/` | the Qwen-only comparison: the fixed test, the checks after it, and the data and user steps | Appendix L |
| `cost/` | tokens, time and cost of the generation and of the evaluation (needs the runs' usage logs, which do not ship) | Appendix M |
| `checks/` | the acceptance rates of the generic and donor controls of the feedback graders, from the outputs of `analysis.feedback_negative_control`, and how each council member votes on its own system, from the results' council tracking files | Appendix I |

Some scripts and sections print more than the paper uses. `crosscuts.writer_effects` and `crosscuts.writer_selection`, with the `validation_votes.json` that `crosscuts.extract_validation_votes` writes for them, are an exploratory analysis of how systems score on the questions of each writer. The paper's numbers on a council system's own questions come from `own_question_check`, which defines the advantage in another way. `diagnosis.a01_reproduce` is a check: it reproduces the per-run metrics of the main analysis and checks the recognition and classification columns that the other diagnosis scripts build. No number of the paper comes from these four scripts. Five scripts print only the sections whose numbers the paper uses: sections 2a, 5b and 6 of `unanswerable.analysis`, Spider minus BIRD per system in `crosscuts.dataset_differences`, the events per system, the budget hits of Qwen3.8-Flash by mode and type and the error rates and EX per system in `crosscuts.operations`, section 1 of `diagnosis.a05_systems` and section 2 of `diagnosis.a06_extra`. The other scripts can also print sections that the paper does not use, and `NUMBERS.md` names the script of every number.

The intervals of the paper's text use the paired bootstrap of the main analysis (`analysis.results.intervals`) where the text gives one. The intervals of `diagnosis/`, `interaction/`, `crosscuts/` and `unanswerable/` use the same draws (10,000 rounds, seed 20261114, the question as unit with both meanings of an ambiguous pair together, each dataset's subcategories as strata), which `common.py` rebuilds from the flat tables and the generated question files; the paper does not report these intervals. `council_disagreement` draws the generation's judged units instead of the evaluated questions, with the same rounds, seed and strata and one random generator per cell of its table; its docstring gives the details.

## Numbers that this folder does not print

- The rerun of the feedback graders (Appendix I) is not released; `NUMBERS.md` marks it.
- The Claude Haiku annotation (agent judgments) gives the audit of the simulated user (Appendix E), the agreement with the graders and the specificity of feedback (Appendix I), and the check of the Missing Relationships questions (Appendix J). Its judgments are data, not the output of a script.
- Run settings (models, sampling, memory, budgets) come from the code and the runs' configuration, and a few numbers describe the design of the method or cite other work; `NUMBERS.md` marks both.
