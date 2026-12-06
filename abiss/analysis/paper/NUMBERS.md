# Where each number of the paper comes from

One row per number or group of numbers, in the order of the paper. A command in code font is a script of this folder (`python -m analysis.paper.<command>`) or the main analysis. "Annotation" marks a number from the Claude Haiku annotation, which is agent judgments and not a script. Derived numbers (a difference, a share of two printed counts) cite the script that prints their inputs.

## Abstract

| Numbers | What they measure | Source |
| --- | --- | --- |
| Three interconnected gaps; three contributions; three connected problems | Rhetorical counts | a setting in the code or the run, or text |
| 8 categories | Categories of the taxonomy | stated in the text (design of the method or cited work) |
| ten-stage; ten validation stages; ten validators | Number of validation stages | stated in the text (design of the method or cited work) |
| ten models (abstract); nine open-source models and Claude Haiku 5.5 (introduction); Nine / ninth / tenth (Section 6.1) | Evaluated system models | `python -m analysis.results` (main analysis) with `latex_tables` |

## Introduction

| Numbers | What they measure | Source |
| --- | --- | --- |
| past 80% execution accuracy | Literature figure for BIRD (cited Li et al., 2023) | stated in the text (design of the method or cited work) |
| 7B to 125B | Size range of the system models | `latex_tables` |
| about half (of ambiguous questions called answerable; 46.8% over the ten systems) | Share of ambiguous questions that the system's own classifier predicts answerable, Predicted mode | `interaction.a1_interaction_stats` |
| 53.7% to 64.6% | Ambiguous EX, Predicted to Ground Truth mode, ABISS-BIRD, mean over 10 systems | `python -m analysis.results` (main analysis) with `latex_tables` |
| 82.4% to 89.7% | FB, Predicted to Ground Truth mode, ABISS-BIRD | `python -m analysis.results` (main analysis) with `latex_tables` |
| within 4 points of this oracle | Oracle minus main EX after a Relevant reply, on the same conversations: the largest group mean over the four modes (the four large systems, 3.3 in Pred. and 3.7 in Tax.-Only; the other five at most 2.9) | `size_groups` |

## Related Work / Synthetic Data Generation

| Numbers | What they measure | Source |
| --- | --- | --- |
| fixed four-turn conversation | PractiQ's conversation length (related work) | stated in the text (design of the method or cited work) |

## Taxonomy / Taxonomy

| Numbers | What they measure | Source |
| --- | --- | --- |
| eight; eleven; two (Answerable); thirteen | Problematic categories, problematic subcategories, answerable subcategories, all subcategories | `python -m analysis.results` (main analysis) with `latex_tables` |
| at most three clarification turns | Clarification limit (figure caption) | a setting in the code or the run, or text |

## Automated Generation Pipeline

| Numbers | What they measure | Source |
| --- | --- | --- |
| four fields; three question styles; four SQL difficulty levels; four modes | Design counts of the pipeline and the protocol | stated in the text (design of the method or cited work) |

## Automated Generation Pipeline / Multi-Stage Validation Pipeline

| Numbers | What they measure | Source |
| --- | --- | --- |
| 27.9% (ABISS-BIRD), 33.2% (ABISS-Spider) | Stage 2: questions removed / questions entering Stage 2 | `stage_funnel` |
| 25.4% and 19.6% | Stage 6: removed / entering | `stage_funnel` |
| 36.3% and 37.7% | Questions retained by the whole cascade / candidate questions | `stage_funnel` |

## Automated Generation Pipeline / Dataset Generation and Analysis

| Numbers | What they measure | Source |
| --- | --- | --- |
| three large models; all 13 subcategories; 11 databases (BIRD dev); 11 company-related databases (Spider release) | Generation setup | `dataset_stats` |
| one candidate (per combination) | Candidates per model × subcategory × style × difficulty × database | a setting in the code or the run, or text |
| covers all databases, styles, and difficulty levels (implicitly 11, 3 and 4) | Coverage of every subcategory | `dataset_stats` |
| 2,871; 2,984; 5,855; 11 databases | Validated questions per dataset and in total | `dataset_stats` |
| 53.8% / 52.3%; 36.7% / 38.4%; 9.4% / 9.2% | Type shares (ambiguous, unanswerable, answerable), with the two interpretations of an ambiguous question counted as two questions, ABISS-BIRD / ABISS-Spider | `dataset_stats` |
| 4 per subcategory (52); 99.0%; 92.7%; 92.3%; 87.5%; 75.0%; 78.1% | Human evaluation: style conformance, question realism, category correctness, disambiguation correctness, SQL correctness, feedback accuracy | the human evaluation (annotators' judgments, not a script) |

## ABISS: Interaction-Based Simulation / Evaluation Protocol

| Numbers | What they measure | Source |
| --- | --- | --- |
| the three question types | Types described in every system prompt | prompts appendix rendering |

## ABISS: Interaction-Based Simulation / Simulated User Agent

| Numbers | What they measure | Source |
| --- | --- | --- |
| after three such attempts | Leak re-sampling limit of the simulated user | a setting in the code or the run, or text |

## Experiments / Interaction Evaluation

| Numbers | What they measure | Source |
| --- | --- | --- |
| 3 clarification turns | Clarification limit | a setting in the code or the run, or text |
| five families; three large models (council); a tenth (Claude Haiku 5.5) | Model families of the 9 systems; council size; the system that answers through Anthropic's API and enters every mean except four statistics (size groups, repeated-prompt bound, Haiku annotation and simulator audit, cost per system) | `python -m analysis.results` (main analysis) with `latex_tables` |
| 1,548 simulated-user turns; 95.5% | Stand-in simulator audit (Claude Haiku annotation, weighted back to all 31,891 turns of the nine open systems' runs): audited turns; relevancy-label correctness | annotation (Haiku judgments, aggregated) |
| 988; 1,066 | Balanced evaluated set sizes | `dataset_stats` |
| 76 and 82 | Questions per subcategory in the balanced sets | `dataset_stats` |
| 95% | Interval level of the paired bootstrap | `python -m analysis.results` (main analysis) with `latex_tables` |
| Table 1: all Rec., Cls., EX Pred./GT, FB Pred./GT cells and their `ci` distances to the 95% interval bounds | Overall results | `python -m analysis.results` (main analysis) with `latex_tables` |
| Table 1: the Claude Haiku 5.5 row (79.0 to 95.0, with intervals and bold marks) and the bold marks of the nine rows | Overall results of the tenth system; the bold marks compare all ten systems | `python -m analysis.results` (main analysis) on the main part's result files with Claude Haiku 5.5's added, with `latex_tables` |
| Size column: 122B, 120B, 120B, 125B, 32B, 32B, 27B, 24B, 7B | Model sizes | `latex_tables` |

## Experiments / Overall Results

| Numbers | What they measure | Source |
| --- | --- | --- |
| about 90% | Cls./Rec.: correct subcategory among questions with a correct type, mean over systems | `diagnosis.a02_claims` |
| about half | Ambiguous questions called answerable | `diagnosis.a02_claims` |

## Experiments / Impact of Category Knowledge

| Numbers | What they measure | Source |
| --- | --- | --- |
| Table 2: EX Ans., EX Amb., FB, Clar., Rel., Tech., Irrel., AIR, Reach, TTR cells and their `ci` distances | Category usage modes and dialogue statistics, mean over 10 systems | `latex_tables` |
| for every model (ambiguous EX); seven of the ten (FB); answerable EX unchanged | Systems whose GT − Pred. difference is positive and Holm-significant | `mode_contrasts` |
| about half | Ambiguous questions called answerable | `interaction.a1_interaction_stats` |
| 15% versus 80% | Ask rate on ambiguous questions that the classifier calls answerable: Pred. vs GT | `interaction.a1_interaction_stats` |
| ρ = −0.67; 0.8% and 3.0%; 89.5% and 59.6% | Ask rate in Predicted mode on the ambiguous questions that the system's own classifier calls answerable, per system, both datasets: Spearman correlation with Rec. over the ten systems (−0.57 over the nine open systems); Qwen3.8-Flash and Claude Haiku 5.5, and their ask rate on the same questions in Ground Truth mode | `interaction.a1_interaction_stats` |
| raises FB over the Taxonomy-Free mode | Table 1 FB, Pred. minus Tax.-Only and minus Tax.-Free, per dataset, group means with the 95% bootstrap interval: the four large systems +1.7 [−0.1, +3.6] and +0.8 [−0.8, +2.5] over Tax.-Only, +5.6 and +5.1 over Tax.-Free; the other five +9.3 and +8.6 over Tax.-Only, +8.4 and +7.8 over Tax.-Free | `size_groups` |

## Experiments / Interaction Analysis

| Numbers | What they measure | Source |
| --- | --- | --- |
| from 20.3% to 64.6% and 72.4% (ABISS-BIRD); from 24.8% to 78.9% and 84.6% (ABISS-Spider) | GT-mode ambiguous EX of the floor part, the main part (dialogue) and the oracle part, mean over 10 systems | `floor_dialogue_oracle` |
| 1.8 to 2.8 points | Oracle − main EX after a Relevant reply, on the same conversations, mean over systems, range over the modes (GT 1.8, Pred. 2.7, Tax.-Only 2.8, Tax.-Free 2.6) | `interaction.a2_decomposition` |
| 96% | Qwen3.8-Flash ask rate on ambiguous questions, GT, both datasets pooled | `interaction.a1_interaction_stats` |
| at least five models; 94.0% | Agreement of systems on the default reading (259 pairs) | `interaction.a6_guesses` |
| TTR is 1.01 in every mode | Turns to Relevant | `interaction.a1_interaction_stats` |
| 7% and 17% | First clarification labelled Technical / Irrelevant later followed by a Relevant reply, all modes pooled | `interaction.a3_labels` |
| a quarter | SQL right after a first Technical / Irrelevant reply that is in the other interpretation | `interaction.a3_labels` |

## Appendix A (Per-Subcategory Analysis)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 95% | interval level of Figure 3's error bars | `python -m analysis.results` (main analysis) with `latex_tables` |
| all bars and error bars (13 subcategories x GT/Pred x 2 datasets) | per-subcategory EX (answerable, ambiguous) and FB (unanswerable), mean of 10 systems, with 95% bootstrap intervals | `python -m analysis.results` (main analysis) with `latex_tables` |
| 95% (caption) | same | `python -m analysis.results` (main analysis) with `latex_tables` |
| "a quarter ... or fewer" | Predicted-mode type recall (recognized as ambiguous) of Attachment and Scope Ambiguity: mean over 10 systems: BIRD 13.7 and 10.3, Spider 12.4 and 24.6 | `diagnosis.a04_confusions` |
| 13 to 25 points | GT minus Predicted EX of Attachment and Scope Ambiguity, both datasets | `python -m analysis.results` (main analysis) with `latex_tables` |
| 14% to 51%; 5% to 20% | Predicted-mode share recognized as ambiguous of Attachment, Scope, Entity Ambiguity and Lexical Overlap, both datasets, range over the four: the four large systems (14.4 to 51.1); the other five (4.6 to 20.4) | `size_groups` |
| 13% to 38% | Type recall (recognized as ambiguous), Predicted mode, mean over 10 systems: Attachment 13.0, Scope 17.7, Lexical Overlap 18.6, Entity 37.5 | `diagnosis.a04_confusions` |
| 3 to 4 points; 18 to 19 points | GT minus Predicted FB of Missing Relationships, per dataset: the four large systems (4.3 and 2.7); the other five (17.9 and 19.3) | `size_groups` |
| 17% (ABISS-BIRD) and 12% (ABISS-Spider) | share of Missing Relationships conversations in GT mode that end in SQL (mean over 10 systems) | `unanswerable.analysis` |
| about a third | Taxonomy-Free share of Missing External Knowledge and Missing Relationships conversations that end in SQL, both datasets pooled | `unanswerable.analysis` |
| 64% | share of SQL answers to MEK questions (main part, all modes, both datasets) that compare with a number absent from the question and its evidence | `unanswerable.exec_unans_sql` |
| 1,000 (in "an amount above 1,000 for high-value transactions") | example of an invented threshold in a system's SQL | `unanswerable.exec_unans_sql` |
| 78% | share of the Missing External Knowledge SQL answers with an invented number that return rows (544 of 696) | `unanswerable.exec_unans_sql` |
| 62.4% to 74.1% (ABISS-BIRD), 74.8% to 83.5% (ABISS-Spider) | MEK FB in Taxonomy-Free (`no_taxonomy`) and Taxonomy-Only (`no_category`) | `python -m analysis.results` (main analysis) with `latex_tables` |
| 93.9% and 94.1% | MEK FB in GT mode | `python -m analysis.results` (main analysis) with `latex_tables` |

## Appendix B (Validation Stage Details)

| Numbers | What they measure | Source |
| --- | --- | --- |
| ten stages / "The ten validation stages" | number of validation stages | run record (launch script or run metadata), not a script |
| "two remaining council members", "1--1 tie" | council of three minus the writer | run record (launch script or run metadata), not a script |
| 3-second scoring limit | SQL time limit of scoring and of the challengers of Stages 5-7 | a setting in the code, not a script |
| 1.5 seconds, half of the scoring limit | Stage 2 time limit of Ground Truth SQL | a setting in the code, not a script |
| at most 25 columns | Stage 2 column limit | a setting in the code, not a script |
| "top 10%", "three rows" | illustrative example, not a measurement | a setting in the code, not a script |
| first five rows | rows shown in the result preview | a setting in the code, not a script |
| longer than 100 characters | truncation of text values in the preview | a setting in the code, not a script |
| three attempts | tries of a council answer before the run stops | a setting in the code, not a script |
| 2.1/2.6, 27.9/33.2, 7.4/7.4, 15.2/13.7, 2.5/2.2, 25.4/19.6, 4.7/3.1, 1.5/1.3, 2.3/2.1, 2.0/1.6 | questions a stage removes / questions entering it, BIRD/Spider | `stage_funnel` |
| 2.1/2.6, 34.7/41.2, 7.4/7.4, 20.5/19.1, 46.0/47.9, 36.9/29.5, 11.3/7.5, 4.0/3.3, 2.5/2.3, 2.0/1.6 | questions removed / questions the stage checks (length of the stage's `validities`), BIRD/Spider | `stage_funnel` |
| 0.1% to 2.8% (Stages 3, 7 to 10); 1.7% to 7.0% (Stage 4); 6.7% to 11.7% (Stages 5 and 6) | divergence: share of a council member's units (those it did not write) on which it alone would decide otherwise than the council, range over members | `council_disagreement` |
| 75.8% and 10.6% (Stage 4); 76.5% and 6.0% (Stage 10) | council removals that one member alone would have kept: Qwen3.5 and GPT-OSS at Stage 4, GPT-OSS and Nemotron at Stage 10 | `council_disagreement` |
| 647 of the 921 (Stage 4); 69 of the 76 (Stage 10) | removals that rest on one counted member, because the two counted members decide differently | `council_disagreement` |
| 93.5% to 100% (Stages 3, 4, 8, 9, 10) | writers' keep rate on their own units, from their uncounted votes | `council_disagreement` |
| −2.3 to +3.1 (Stages 3, 7 to 10); −2.9 to +12.0 (Stage 4); +2.6 to +14.6 (Stage 6); −11.7 to 0.0 (Stage 5) | writer's keep rate minus each other member's on the writer's units, points | `council_disagreement` |
| +0.5 to +7.3, four of six intervals above zero (Stage 4); +6.5 to +10.1, all six above zero (Stage 6); −1.1 to +1.7, two of 30 intervals exclude zero (Stages 3, 7 to 10); every interval includes zero (Stage 5) | adjusted gap: the gap minus the two members' difference on the third member's units, with 95% bootstrap intervals | `council_disagreement` |
| 1,587 of the 33,938 | decisions of Stages 3 to 10 that counting the writer's vote as a third vote would change | `council_disagreement` |
| 547 (Stage 4) and 66 (Stage 10); 29 (Stage 5) and 137 (Stage 7) | removals that a majority of all three votes would have kept; keeps that counting every vote would have removed | `council_disagreement` |
| 268 Conflicting Knowledge questions | Stage 9 questions without a competitor, kept without votes (table caption) | `council_disagreement` |
| 95%; 10,000 rounds; fewer than 30 discordant units | interval level, bootstrap rounds and the threshold for the exact McNemar p of the council table (caption) | `council_disagreement` |
| Top part: Units, Removed, Changed, Removals kept and Divergence (three members), Stages 3 to 10 | the council table's top part, both datasets together | `council_disagreement` |
| Bottom part: Own and the gap to each other member, with its 95% interval or McNemar p, Stages 3 to 10 | the council table's bottom part, both datasets together | `council_disagreement` |

## Appendix C (Relaxed SQL Equivalence Criteria)

| Numbers | What they measure | Source |
| --- | --- | --- |
| ten significant digits | float rounding of the equivalence check | a setting in the code, not a script |

## Appendix D (Dataset Composition and Human Evaluation)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 2,098 and 2,203 | distinct questions (ambiguous pair counted once) | `dataset_stats` |
| 50.2% and 52.1%; 36.8% and 35.5%; 12.9% and 12.5% | type shares over distinct questions | `dataset_stats` |
| all 11 databases, all three styles, all four levels | coverage of each subcategory | `dataset_stats` |
| 1,175 and 1,191 of the 1,716 combinations | filled (subcategory, database, style, level) cells / all cells | `dataset_stats` |
| between 211 and 332; between 192 and 319 | questions per database (each interpretation counted) | `dataset_stats` |
| GPT-OSS 34.1/33.7, Qwen3.5 31.5/33.9, Nemotron 34.4/32.4 | writer shares of all questions (interpretations counted) | `dataset_stats` |
| 35.6, 31.7, 32.7 (BIRD); 35.8, 37.3, 26.8 (Spider) | writer shares of the balanced subsets (988 and 1,066 questions) | `dataset_stats` |
| 55.0% and 58.1%; 25.9% and 25.7%; 19.2% and 16.1% | measured level equal to / lower than / higher than the requested level, evaluated solvable questions | `dataset_stats` |
| 1,980 candidates per level and dataset | candidates written per requested level | `dataset_stats` |
| 49.8/53.3, 38.0/36.6, 30.4/33.4, 26.9/27.4 | share of the 1,980 candidates per requested level that pass | `dataset_stats` |
| 39.0/45.3, 45.2/40.1, 7.2/5.7, 8.6/8.9 | measured-level distribution, solvable questions of the balanced subsets | `dataset_stats` |
| bar heights per subcategory | questions per subcategory and dataset (each interpretation counted) | `category_figure` |
| 92.7, 99.0, 92.3, 87.5, 75.0, 78.1 | Human evaluation of 52 questions | the human evaluation (annotators' judgments, not a script) |

## Appendix E (Simulated User Agent, Evaluated Models and Compute Details)

| Numbers | What they measure | Source |
| --- | --- | --- |
| "two stages", "all three labels", "the same three large models" | design of the simulated user | a setting in the code, not a script |
| after three leaking attempts | leak retries before the next council member answers | a setting in the code, not a script |
| 1,548 turns; 51 strata; 31,891 turns | audit of the simulated user (Claude Haiku annotation): judged turns, strata, all turns of the nine open systems' main part | annotation (Haiku judgments, aggregated) |
| six dimensions | judged dimensions | annotation (Haiku judgments, aggregated) |
| 71.4% vs 99.2% | label correctness, split vs unanimous council votes (weighted) | annotation (Haiku judgments, aggregated) |
| 74.5% vs 99.0% | label correctness on Technical vs Relevant labels | annotation (Haiku judgments, aggregated) |
| 155 turns; 85.8% | second annotator's turns and label agreement | annotation (Haiku judgments, aggregated) |
| each of the three leaks | turns judged as leaking, each naming a table | annotation (Haiku judgments; count read from the judgments) |
| 1,548; 31,891 | audited simulated-user turns; all turns of the nine open systems' runs, to which the audit is weighted | annotation (Haiku judgments, aggregated) |
| 95.5, 97.1, 99.0, 99.9, 99.8, 99.9 | weighted shares: label, grounding, completeness, no leakage, natural style, consistent style | annotation (Haiku judgments, aggregated) |
| two NVIDIA H200 NVL GPUs | hardware of generation and benchmark | run record (launch script or run metadata), not a script |
| vLLM 0.32.0 | engine version | run record (launch script or run metadata), not a script |
| tensor parallelism 2 | engine setting | run record (launch script or run metadata), not a script |
| 32,768 tokens | context length of every engine | a setting in the code, not a script |
| 85% of each GPU's memory per engine; 75% for the five smaller tested systems | `gpu_memory_utilization` | run record (launch script or run metadata), not a script |
| 8,192 tokens for every role | free-answer budget | run record (launch script or run metadata), not a script |
| up to three attempts; a single attempt per turn | council tries; tested-system tries | a setting in the code, not a script |
| GPT-OSS 1.0/1.0; Qwen3.5 1.0/0.95/20/pres. 1.5; Nemotron 1.0/0.95; Qwen3.8-Flash 1.0/0.95/20 | sampling of the free answer (temperature/top-p/top-k/penalty) | run record (launch script or run metadata), not a script |
| Qwen2.5-32B and Coder-32B 0.7/0.8/20/rep. 1.05; Gemma 1.0/0.95/64; Mistral-Small 0.15; Qwen2.5-7B 0.7/0.8/20/rep. 1.05 | sampling of the free answer (temperature/top-p/top-k/penalty) | run record (launch script or run metadata), not a script |
| Claude Haiku 5.5: -- (no sampling values) | sampling of the API system, which Anthropic's API does not take | run record (launch script or run metadata), not a script |
| 7B to 125B parameters | size range of the tested systems | a setting in the code or the run, or text |
| 6B of 125B core; 51B n-gram tables; 4B MTP head | Qwen3.8-Flash parameter counts | a setting in the code or the run, or text |
| 216 of its 8,216 conversations (2.6%) | Qwen3.8-Flash conversations with a budget hit | `crosscuts.operations` |
| 0.3 (GT) to 3.5 points (Taxonomy-Free) | FB loss on unanswerable questions, vs its other conversations of the same subcategory | `crosscuts.operations` |
| 0.8 to 1.2 points | EX cost of Qwen3.8-Flash's budget hits, answerable and ambiguous questions together, vs its other conversations of the same subcategory | `crosscuts.operations` |
| tenth system; one request per answer; effort "high" | Claude Haiku 5.5's protocol: Anthropic's Messages API, output constrained to the step's JSON format, requested reasoning effort | run record (launch script or run metadata), not a script |
| 1.6% to 2.8%; 5% to 6% | Claude Haiku 5.5's answers that record zero reasoning tokens (refused requests, which give no answer, left out): main part and floor per dataset (1.6, 2.0, 2.2, 2.8); oracle (5.0, 6.1) | `api_requests` on Claude Haiku 5.5's result files |
| six requests, all on ABISS-BIRD; one classification and two responses in the main part and in the floor | Claude Haiku 5.5's requests that Anthropic's safety classifier refused (finish reason "refusal") | `api_requests` on Claude Haiku 5.5's result files |
| seven other tested systems | roles table caption: the tested systems outside the council, Claude Haiku 5.5 included | a setting in the code or the run, or text |
| 3-second scoring limit | SQL time limit of scoring and of the challengers of Stages 5-7 | a setting in the code, not a script |

## Appendix F (Comparison with Related Systems)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 3,007 dialogues; ~2,800 conv.; 600 tasks | sizes of CoSQL, PractiQ, BIRD-Interact (literature) | stated in the text (design of the method or cited work) |
| 5,855 questions | ABISS size, both datasets, each interpretation counted | `dataset_stats` |

## Appendix G (Detailed Dialogue Statistics)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 95% intervals | interval level of Tables 9-10 | `python -m analysis.results` (main analysis) with `latex_tables` |
| Table 9 (ABISS-BIRD), all cells: Turns, Clar., Rel., Tech., Irrel., AIR, Reach, TTR and their `ci` distances | dialogue statistics on ambiguous questions, per system and mode | `python -m analysis.results` (main analysis) with `latex_tables` |
| the Claude Haiku 5.5 rows of Tables 9-10 (all cells with intervals) | dialogue statistics of the tenth system on ambiguous questions | `python -m analysis.results` (main analysis) on the main part's result files with Claude Haiku 5.5's added, with `latex_tables` |
| Table 10 (ABISS-Spider), all cells: the columns of Table 9 and their `ci` distances | dialogue statistics on ambiguous questions, per system and mode | `python -m analysis.results` (main analysis) with `latex_tables` |
| 13 | number of subcategories | run record (launch script or run metadata), not a script |
| "here two" | turns in the shown example | prompts appendix rendering |
| five rows; 100 characters | result preview limits | a setting in the code, not a script |
| three clarification questions | clarification limit (`max_steps`) | run record (launch script or run metadata), not a script |

## Appendix I (Checks of the Scores)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 97.1% and 98.6% | Graders' acceptance of feedback given on unanswerable questions, min and max over the 8 dataset × mode cells, pooled over the ten systems | `diagnosis.a03_conditional` |
| 80.9% to 94.0% (ABISS-BIRD) | Share of unanswerable questions that end in feedback, Taxonomy-Free vs Ground Truth | `diagnosis.a03_conditional` |
| 83.9% to 96.0% (ABISS-Spider) | Same, ABISS-Spider | `diagnosis.a03_conditional` |
| 97.4% | Haiku annotation agrees with the graders' majority, weighted over the 19,751 graded feedbacks of the nine open systems | annotation (Haiku judgments, aggregated by scripts that do not ship) |
| 1.7 to 2.1 points | Drop of accepted feedback on unanswerable questions when Haiku verdicts replace the graders', per mode (pooled over datasets and systems) | annotation (Haiku judgments, aggregated by scripts that do not ship) |
| 99.5% | Share of grader verdicts that a second run repeats (weighted) | reruns of the graders (not released) |
| 97.4% (BIRD) and 96.3% (Spider) | Generic sentence accepted on Improper Questions | `checks.controls` |
| 34.2% and 19.5% | Generic sentence accepted on Missing External Knowledge | `checks.controls` |
| at most 9.2% | Generic sentence accepted on Missing Schema Elements (MEA 9.2/4.9, MR 5.3/1.2) | `checks.controls` |
| 1.6% and 2.7% of the nine open systems' pairs | Feedback of a random other question accepted (donor control) | `checks.controls` |
| 0.7% and 1.7% of Claude Haiku 5.5's | Donor control, accepted share of the pairs of Claude Haiku 5.5's feedback against a random other question, ABISS-BIRD (1,133 pairs) and ABISS-Spider (1,263 pairs) | `checks.controls` (with Claude Haiku 5.5's control files beside the main benchmark's control files) |
| order of the systems over all modes and datasets does not change | Ranking of systems after the Haiku substitution | annotation (Haiku judgments, aggregated by scripts that do not ship) |
| 300; 295; 5; none | Haiku specificity of 300 accepted feedbacks (200 MEK, 100 IQ): specific, partly, generic | annotation (Haiku judgments, aggregated by scripts that do not ship) |
| 11,286 pairs (the nine open systems' runs); 1,542 pairs, +0.6 and −0.4 points (Claude Haiku 5.5, no seed) | pairs of main-part conversations whose Predicted and Ground Truth modes ran the same prompt (correct classification) | `repeated_prompts` |
| 4.1%; 239 and 224 | pairs whose two scores differ; only the Ground Truth run scores / only the Predicted run scores | `repeated_prompts` |
| at most 2.4 points | largest difference between the two runs' scores of a system on a dataset, on these pairs | `repeated_prompts` |
| 61% vs 45% (Qwen3.5), 60% vs 63% (GPT-OSS), 22% vs 32% (Nemotron) | When the two other members disagree and one of them votes Relevant, share of the member's deciding votes that are Relevant, own system vs the other nine systems | `checks.self_votes` on the main council-tracking files of the ten systems |
| about 19 of 3,143 | Qwen3.5 turns that would get another label at its rate on the other systems (its 120 deciding votes × (73/120 − 938/2,076) = 18.8) | `checks.self_votes` on the main council-tracking files of the ten systems |
| 97% to 100% | Feedback votes favourable, own system and others (97.3% to 99.7%) | `checks.self_votes` on the main council-tracking files of the ten systems |
| about a third each | Writer shares of the council models | `own_question_check` |
| +1.8, −0.2, −1.1 | Own-question advantage vs the seven outside systems: GPT-OSS, Qwen3.5, Nemotron | `own_question_check` |
| 95% intervals all include zero | Per-system intervals | `own_question_check` |
| +0.2 (−0.8 to +1.1) | Mean of the three advantages | `own_question_check` |
| +0.2 (−1.0 to +1.5) | Same with the other three large systems as baseline | `own_question_check` |
| −2.0 (−4.5 to +0.6) | Qwen3.8-Flash on Qwen3.5's questions | `own_question_check` |
| about one point | Upper end of the mean interval | `own_question_check` |
| 24.8% and 17.9% | Solvable questions kept by a single Stage 6 witness, BIRD and Spider | `witness_check` |
| the easiest for every system | EX on ambiguous BIRD GT interpretations is highest with 3 reproducing council models, for each of the 10 systems | `size_groups` |
| 81.1%, 56.5%, 41.2% | Council systems' EX on ambiguous BIRD GT by 3, 2, 1 reproducing council models | `witness_check` |
| 71.9%, 39.8%, 36.1% | Same for the seven outside systems | `witness_check` |
| +4.5, +1.9, +0.0 | Witness advantage net of the outside systems' gap: GPT-OSS, Qwen3.5, Nemotron | `witness_check` |
| +2.1 (−4.5 to +8.8) | Mean of the three | `witness_check` |
| 69 of the 79 | Hedgeable Lexical Overlap pairs, both datasets | `hedges` (hedgeable share per subcategory, times the 79 pairs) |
| 34 to 47 of the 79 | Hedgeable pairs in Conflicting Knowledge (34), Entity Ambiguity (36), Missing User Knowledge (47) | `hedges` (hedgeable share per subcategory, times the 79 pairs) |
| at most 3 | Hedgeable pairs in Attachment (3), Lexical Vagueness (2), Scope (0) | `hedges` (hedgeable share per subcategory, times the 79 pairs) |
| 4.7% (1,340 of 28,387) | Hedges among correct ambiguous answers, all modes | `hedges` |
| 29.9% (1,295 of 4,333) | Hedges among correct Lexical Overlap answers | `hedges` |
| at most 0.8% | Hedge share in every other subcategory (max Attachment 24/2,883) | `hedges` |
| 97% | Hedges in conversations without a Relevant reply | `hedge_effects` |
| 18.4 of 82.9 | Qwen3.5's Lexical Overlap GT EX points due to hedges | `hedges` |
| 1.9 of 75.3 | Same, Qwen2.5-32B | `hedges` |
| second to eighth; rises to second (ten systems, with Claude Haiku 5.5: 80.4, 66.5, 22 hedges) | Ranks of Qwen3.5 and Qwen2.5-32B without hedges | `hedges` |
| 5.8 to 6.6; 2.2; at most 0.9 | Hedge effect on mean ambiguous EX: Spider outside GT, Spider GT, BIRD | `hedge_effects` |
| 15.2 instead of 10.9 | Spider GT − Pred ambiguous EX without and with hedges | `hedge_effects` |
| 158 | Lexical Overlap conversations per system in GT, both datasets | `hedges` |
| 83.5, 75.3, 13 | Qwen3.8-Flash: LO EX, w/o hedges, hedges | `hedges` |
| 82.9, 64.6, 29 | Qwen3.5 | `hedges` |
| 77.2, 68.4, 14 | GPT-OSS | `hedges` |
| 75.3, 65.2, 16 | Nemotron | `hedges` |
| 75.3, 73.4, 3 | Qwen2.5-32B | `hedges` |
| 73.4, 68.4, 8 | Gemma-3-27B | `hedges` |
| 72.8, 66.5, 10 | Qwen2.5-Coder-32B | `hedges` |
| 70.9, 59.5, 18 | Mistral-Small-24B | `hedges` |
| 51.3, 44.3, 11 | Qwen2.5-7B | `hedges` |

## Appendix J (Further Results)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 10,000; 95%; ten systems | Bootstrap rounds, interval level, Holm family example | `python -m analysis.results` (main analysis) |
| 90.0% (BIRD) and 90.2% (Spider) | Cls/Rec: correct subcategory given a correct type, mean over systems | `diagnosis.a02_claims` |
| 23% | Uniform subcategory choice within the correct type | `diagnosis.a02_claims` |
| 98% to 99%; 86% to 89% | Type recall (Predicted, pooled): answerable, unanswerable | `diagnosis.a02_claims` |
| 58% and 59%; 36% and 42% | Type recall of ambiguous questions (Predicted), ABISS-BIRD and ABISS-Spider: the four large systems (57.5, 58.8); the other five (36.4, 41.6) | `size_groups` |
| 53.8% (twice) | Ambiguous share of each evaluated set = Rec. of a constant "ambiguous" | `diagnosis.a02_claims` |
| 51.6% and 56.1% | Qwen2.5-7B Rec., BIRD and Spider | `python -m analysis.results` (main analysis) with `latex_tables` |
| 64%; 39%; 60% and 58% | Ambiguous: first-turn clarification without a label (Taxonomy-Free) and classifier recall, both datasets: the other five (64.2, 39.1); the four large systems (60.1, 58.2) | `size_groups` |
| 0.8% to 28.4% | Ask rate in Predicted mode on the ambiguous questions that the system's own classifier calls answerable, range over the ten systems, both datasets | `interaction.a1_interaction_stats` |
| 10%, against 15% to 20%; 18%, against 45% to 47% | Same ask rate in Pred. (in Tax.-Only and Tax.-Free), both datasets, plain means over systems: the four large systems; the other five | `size_groups` (Appendix J, Diagnosis) |
| ρ = −0.57; −0.67 | Spearman correlation between the Predicted-mode ask rate on the ambiguous questions that the system's own classifier calls answerable and Rec., per system: over the nine open systems; over the ten systems | `interaction.a1_interaction_stats` |
| for the smaller systems, over both label-free modes; for the large ones, over the Taxonomy-Free mode | Table 1 FB, Pred. minus Tax.-Only and minus Tax.-Free, per dataset, group means with the 95% bootstrap interval: the four large systems +1.7 [−0.1, +3.6] and +0.8 [−0.8, +2.5] over Tax.-Only, +5.6 and +5.1 over Tax.-Free; the other five +9.3 and +8.6 over Tax.-Only, +8.4 and +7.8 over Tax.-Free | `size_groups` |
| 87%; 70% | Unanswerable: classifier recall vs first-turn feedback (Taxonomy-Free) | `diagnosis.a05_systems` |
| three of the four; the best open system in the fourth | GPT-OSS's bold marks in the Predicted EX and FB columns of Table 1, and its ABISS-Spider Predicted EX (75.6), the highest of the 9 open systems | `python -m analysis.results` (main analysis) on the main part's result files with Claude Haiku 5.5's added, with `latex_tables` |
| 0.8% vs 89.5% | Qwen3.8-Flash asks on ambiguous questions it classifies answerable, Pred vs GT | `diagnosis.a06_extra` |
| 83.9% vs 84.3% | Qwen3.8-Flash EX after a Relevant reply (GT) vs its oracle on the same conversations | `interaction.a2_decomposition` |
| 9 to 24 EX points | Spider − BIRD ambiguous EX in GT, range over systems | `crosscuts.dataset_differences` |
| for any system in the GT and Predicted modes | FB, Spider − BIRD per system: no 95% interval excludes zero (0 of 10 in each of the two modes) | `crosscuts.dataset_differences` |
| 0.5% to 1.5% | SQL errors + time-outs, share of solvable conversations, four large systems | `crosscuts.operations` |
| 4.3% to 15.7% | Same, other five systems | `crosscuts.operations` |
| 88% versus 73% | Simple or moderate SQL: ambiguous interpretations vs answerable questions, evaluated sets of both datasets | `crosscuts.difficulty_style` |
| 9.4 vs 5.2 points | Ambiguous − answerable EX, GT, BIRD, reweighted vs raw | `crosscuts.difficulty_style` |
| 3 of 28 comparisons; better once | Qwen2.5-Coder-32B vs Qwen2.5-32B, Holm over 28 | `paired_comparison` |
| 77.1% and 77.9% | Ambiguous EX, Pred. vs GT, on conversations whose own classification is ambiguous, pooled over systems and datasets (5,533 per mode) | `interaction.a1_interaction_stats` |
| 10.5% vs 2.0% | SQL on unanswerable questions the own classifier calls unanswerable, TaxFree vs Pred, both datasets | `unanswerable.analysis` |
| up to 18 points more or 15 less | Taxonomy-Only − Taxonomy-Free ask rate per system (Qwen2.5-7B +17.9, Mistral −15.3) | `interaction.a1_interaction_stats` |
| 50% and 41%; 3% | GT conversations ending in SQL on misread unanswerable questions: GPT-OSS, Nemotron; Qwen2.5-32B | `label_overrule` |
| 9 of the 158 | Missing Relationships questions judged answerable by the automatic check | `label_overrule` |
| 43% and 34% | Same shares without the 9 | `label_overrule` |
| r = 0.95; 0.95 | Correlation across systems of the FB gain from the correct label with misread share × followed share; the same without the 9 Missing Relationships questions | `label_overrule` |
| 58% to 60%; 30% to 32% | Floor, GT: feedback on ambiguous questions, ABISS-BIRD and ABISS-Spider: the four large systems (58.4, 59.8); the other five (29.7, 32.1) | `size_groups` |
| 4.0 of 6.7 points | GT oracle − main gap and the part from conversations without a clarification | `interaction.a2_decomposition` |
| 13 to 15 of 16 to 18 points | Same, other modes | `interaction.a2_decomposition` |
| 1 to 2 points | Part from conversations with no Relevant reply | `interaction.a2_decomposition` |
| 26.7% and 30.3%; 71.8% and 84.0%; 81.2% and 90.9% | Claude Haiku 5.5's ambiguous EX in GT: floor, dialogue, oracle, ABISS-BIRD and ABISS-Spider | `floor_dialogue_oracle` on the tables that `flatten` writes from Claude Haiku 5.5's result files |
| 5.5 of its 8.1 points | Claude Haiku 5.5's GT oracle − main gap and the part from conversations without a clarification, both datasets | `interaction.a2_decomposition` on Claude Haiku 5.5's flattened result files (unrounded sums of its paths) |
| 2.3 to 3.7 points; 1.0 to 2.9 points | Oracle − main EX after a Relevant reply, on the same conversations, range over the modes: the four large systems (GT 2.8, Pred. 3.3, Tax.-Only 3.7, Tax.-Free 2.3); the other five (1.0, 1.9, 2.2, 2.9) | `size_groups` |
| 12% to 23% | GPT-OSS, Nemotron, Qwen3.5 answer without asking, GT, per dataset | `interaction.a8_robustness` |
| 4.0 to 8.6 of 8.7 to 12.0 points | Their no-ask contribution and their gap to their own oracle | `interaction.a8_robustness` |
| 65% to 95%; 15% to 37% | First clarification uses a word that distinguishes the two interpretations' hidden knowledge: Relevant vs non-Relevant first clarifications, Attachment, Entity, Lexical Overlap and Scope questions | `interaction.a8_robustness` |
| 3% to 4% | Ask rate on answerable questions with a label (GT, Pred), per dataset, mean over systems | `interaction.a5_overasking` |
| 4% to 7%; 22% to 27% | Same without a label (Tax.-Only, Tax.-Free), per dataset: the four large systems (4.4 to 6.7); the other five (22.1 to 26.6) | `size_groups` |
| from 2% for Qwen3.8-Flash to 42% for Qwen2.5-7B | Same, Taxonomy-Free, per system | `interaction.a5_overasking` |
| 51% vs 22%; at least 90% | No-ask rate on strong-default pairs vs other pairs, all modes | `interaction.a8_robustness` |
| 1.7%; about half Qwen2.5-7B's | Ambiguous conversations that reach the three-clarification limit | `interaction.a4_turns` |
| 51% against 24% | SQL on unanswerable questions where the system asked: main vs floor on the same system, mode and question, all modes and both datasets, mean over the 10 systems | `size_groups` (`unanswerable.analysis` prints the per-system shares and the pooled 45.2 versus 30.2) |
| 0.1% and 0.3%; 20.3% and 24.8% | floor, Ground Truth mode: ambiguous pairs resolved for both users (both conversations right, a hedge not), ABISS-BIRD and ABISS-Spider; EX on ambiguous questions; mean over systems | `pair_resolution` |
| 8.7% and 10.5%; 40.3% and 47.7% | Predicted mode: resolved Attachment and Scope Ambiguity pairs (mean of the two datasets); their EX (mean of the two datasets); mean over systems | `pair_resolution` |
| about half; a quarter or less | resolved pairs over the independence null (pairs that two independently answered interpretations would resolve at each system's share of right conversations), Attachment and Scope Ambiguity, mean of the two datasets: the four large systems (0.50, 0.53); the other five (0.21, 0.25) | `size_groups` (`pair_resolution` prints the null over the 10 systems, 17.7% and 23.2%) |
| at most 0.9%; 31% to 37% | main part: conversations that take the other interpretation after a Relevant reply / without a clarification, per dataset and mode, mean over systems (printed 30.9% to 37.4%) | `pair_resolution` |

## Appendix K (Metric Definitions)

| Numbers | What they measure | Source |
| --- | --- | --- |
| (no measured number; indicator 1/0, positions counted from 1) | Formal definitions of Rec., Cls., EX, FB, AIR, TTR | definition in analysis/results/metrics.py |

## Appendix L (Qwen-Only Comparison)

| Numbers | What they measure | Source |
| --- | --- | --- |
| 988; 76 per subcategory | Qwen-only evaluated set | `qwen_only.qwen_only_test` |
| three samples per generation request | Qwen-only generation setting | a setting of the Qwen-only generation (three samples per request) |
| 95% | Interval level of the fixed test | `qwen_only.qwen_only_test` |
| 988 | Questions in each set (caption) | `qwen_only.qwen_only_test` |
| −1.6, +6.8, −4.3; +8.4 [+3.5, +13.1]; +11.2 [+6.2, +16.1]; holds | EX, GT: changes and Qwen3.5's change minus others' | `qwen_only.qwen_only_test` |
| −2.0, +0.3, −3.3; +2.3 [−2.5, +7.1]; +3.6 [−1.2, +8.6]; undecided | EX, Pred | `qwen_only.qwen_only_test` |
| −3.0, −2.2, −7.0; +0.8 [−3.7, +5.2]; +4.8 [−0.5, +10.0]; undecided | FB, GT | `qwen_only.qwen_only_test` |
| −5.3, −3.6, −8.5; +1.7 [−3.1, +6.5]; +4.8 [−0.5, +10.1]; undecided | FB, Pred | `qwen_only.qwen_only_test` |
| eight intervals; [+1.9, +14.8] and [+4.2, +18.0] | Bonferroni-corrected (99.375%) GT EX intervals | `qwen_only.qwen_only_test` |
| 73.7% → 87.5%; 86.2% → 80.3%; 84.9% → 77.0% | Answerable EX, GT, main → Qwen-only: Qwen3.5, GPT-OSS, Nemotron | `qwen_only.qwen_only_test` |
| about half | Ambiguous part of Qwen3.5's EX gain in GT | `qwen_only.qwen_only_test` |
| 73.7% vs 79.6% | Qwen3.5 main answerable EX, GT vs Pred | `python -m analysis.results` (main analysis) with `latex_tables` |
| 145 of the 152; 73.8% and 80.7% | Qwen3.5's answerable ABISS-BIRD questions on which both modes ran the same prompt; EX of the Ground Truth and the Predicted run on them | `repeated_prompts` |
| 92.6% | Relevant share of the three systems' clarifications on ambiguous questions, GT: Qwen3.5 alone (1,328 of 1,434) and the council on the main set (1,284 of 1,387) | `qwen_only.qwen_only_test` |
| −3.7, +5.4, −2.6; +9.0 [+4.1, +14.0]; +8.0 [+2.8, +13.2]; yes | EX GT data step | `qwen_only.data_and_user_steps` |
| +2.1, +1.5, −1.7; −0.7 [−5.0, +3.6]; +3.2 [−1.3, +7.8]; undecided | EX GT user step | `qwen_only.data_and_user_steps` |
| −3.9, +0.7, −0.6; +4.6 [−0.2, +9.5]; +1.3 [−3.5, +6.1]; undecided | EX Pred data step | `qwen_only.data_and_user_steps` |
| +1.9, −0.4, −2.7; −2.3 [−5.9, +1.4]; +2.3 [−1.6, +6.3]; undecided | EX Pred user step | `qwen_only.data_and_user_steps` |
| −5.5, +0.3, −5.2; +5.8 [+1.1, +10.5]; +5.6 [+0.7, +10.4]; yes | FB GT data step | `qwen_only.data_and_user_steps` |
| +2.5, −2.5, −1.7; −5.0 [−8.9, −1.5]; −0.8 [−5.2, +3.4]; undecided | FB GT user step | `qwen_only.data_and_user_steps` |
| −6.7, −1.0, −8.6; +5.6 [+0.9, +10.4]; +7.5 [+2.1, +12.7]; yes | FB Pred data step | `qwen_only.data_and_user_steps` |
| +1.4, −2.6, +0.1; −3.9 [−8.1, +0.3]; −2.7 [−7.0, +1.7]; undecided | FB Pred user step | `qwen_only.data_and_user_steps` |

## Appendix M (Token Use and Cost)

| Numbers | What they measure | Source |
| --- | --- | --- |
| two H200 GPUs | Hardware of the generation (caption) | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 2,871; 455.1M (179.8M); 84.3M; 158,527; 29,353; 20.7 | Generation, ABISS-BIRD | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 2,984; 213.6M (57.8M); 79.4M; 71,584; 26,599; 14.5 | Generation, ABISS-Spider | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 5,855; 668.7M (237.6M); 163.6M; 114,217; 27,949; 17.6 | Generation, both | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 3,046; 180.8M (61.9M); 68.6M; 59,349; 22,506; 14.6 | Qwen-only generation | `cost.generation_cost` (needs the usage logs, which do not ship) |
| about 114,000 and 28,000 | Tokens per retained question, both datasets | `cost.generation_cost` (needs the usage logs, which do not ship) |
| about twice | BIRD vs Spider input per retained question | `cost.generation_cost` (needs the usage logs, which do not ship) |
| $0.15/$0.60; $0.26/$2.08; $0.08/$0.45 | Provider prices per million input/output tokens: GPT-OSS, Qwen3.5, Nemotron | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 15 November 2026 | Date prices were read | the date in `cost/prices_2026-11-15.json` |
| $350; $0.060 | Generation cost of both datasets through API providers, total and per retained question | `cost.generation_cost` (needs the usage logs, which do not ship) |
| $268 | Qwen3.5's share of the generation cost | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 100.1M of the 163.6M | Qwen3.5's output tokens vs all output tokens | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 28.6 H200 GPU-hours; $5.99; $171; $0.029 | Own-hardware time and cost of the generation | `cost.generation_cost` (needs the usage logs, which do not ship) |
| $0.022; $0.43; $0.86 | Per-question cost at Haiku 5.5 / GPT-6 Luna, Sonnet 5.5 / GPT-6.1 Sol, Opus 5.5 prices | `cost.generation_cost` (needs the usage logs, which do not ship) |
| $0.062; $0.069 | Per-question provider cost: Qwen-only generation vs three-model BIRD generation | `cost.generation_cost` (needs the usage logs, which do not ship) |
| 8,216 | Conversations per evaluated system | `cost.benchmark_cost` (needs the usage logs, which do not ship) |
| 36.0M and 17.0M; 4,380 and 2,063 | Simulated user + graders tokens per evaluated system and per conversation | `cost.benchmark_cost` (needs the usage logs, which do not ship) |
| $35.5; $11; $219; $438 | Cost of that side at council, Haiku/Luna, Sonnet/Sol, Opus prices | `cost.benchmark_cost` (needs the usage logs, which do not ship) |
| 66M to 97M; 1.6M to 16.2M | An open tested system's own input and output tokens, range over the 9 systems | `cost.benchmark_cost` (needs the usage logs, which do not ship) |
| $26.62; 202.5M and 12.7M; $13.82 (main part alone) | Claude Haiku 5.5 as a tested system: cost through Anthropic's API of the main part, the floor and the oracle of both datasets (of the main part alone), and their input and output tokens | `api_requests` on Claude Haiku 5.5's result files, at the Haiku price of `cost/prices_2026-11-15.json` |
| about 5.8 GPU-hours | Main benchmark part per evaluated system, own inference included | `cost.benchmark_cost` (needs the usage logs, which do not ship) |
| 15 November 2026 | Price reading date (Caveats) | the date in `cost/prices_2026-11-15.json` |
