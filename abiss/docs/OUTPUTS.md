# Output files

This page documents every file that the two pipelines write: what each file holds, which code writes it, and how to read it in Python. The generation ([do_question_generation.py](../do_question_generation.py)) writes a question file and its council-tracking file, and it keeps a run manifest and one checkpoint per step in its intermediate folder. The benchmark ([do_interaction.py](../do_interaction.py)) writes one result file and one council-tracking file per tested system, and it keeps one rolling checkpoint in its intermediate folder. Both pipelines append to a usage log and a trace log when the environment variables `ABISS_USAGE_LOG` and `ABISS_TRACE_LOG` name them.

Every file is JSON, except the two logs, which hold one JSON object per line. The field names below are the stored keys. A type such as "string or null" means that the key is always present and that its value can be null. The loaders of this code read every key that the code writes, so a file of another format fails to load instead of loading with guessed values.

The code writes every JSON file atomically: it writes a temporary file in the same folder and then replaces the target. So a reader sees either the old file or the complete new one. The two logs only grow, one appended line at a time.

```mermaid
flowchart LR
    gen["do_question_generation.py"]
    bench["do_interaction.py"]
    subgraph genout["generation output folder"]
        qfile["question file (output_path)"]
        gtrack["NAME_council_tracking.json"]
    end
    subgraph genint["generation intermediate folder"]
        manifest["generation_manifest.json"]
        gckpt["intermediate_LABEL.json, one per step"]
    end
    subgraph benchout["benchmark output folder"]
        result["one result file per system (output_paths)"]
        btrack["NAME_council_tracking.json per system"]
    end
    subgraph benchint["benchmark intermediate folder"]
        bckpt["intermediate_latest.json"]
    end
    subgraph logs["log files"]
        usage["usage log (ABISS_USAGE_LOG)"]
        trace["trace log (ABISS_TRACE_LOG)"]
    end
    gen --> qfile
    gen --> gtrack
    gen --> manifest
    gen --> gckpt
    qfile --> bench
    bench --> result
    bench --> btrack
    bench --> bckpt
    gen --> usage
    gen --> trace
    bench --> usage
    bench --> trace
```

The table lists the files with their place, the moment the code writes them and the function that reads them.

| File | Pipeline | Location | Written | Python loader |
| --- | --- | --- | --- | --- |
| [Question file](#question-file) | generation | `--output_path` | once, at the end | `question_from_dict` per record, or `load_questions` for a whole file |
| [Generation council-tracking file](#generation-council-tracking-file) | generation | next to the question file | once, at the end | `GenerationTrackingReport.load` |
| [Run manifest](#run-manifest) `generation_manifest.json` | generation | `--intermediate_results_folder` | at the start of every launch | `load_manifest` in [generators/checkpoint.py](../generators/checkpoint.py) |
| [Checkpoints](#generation-checkpoints) `intermediate_<label>.json` | generation | `--intermediate_results_folder` | after every step | `load_checkpoint` in [generators/checkpoint.py](../generators/checkpoint.py) |
| [Result file](#result-file) | benchmark | each `--output_paths` entry | once, at the end | `Results.from_dict` |
| [Benchmark council-tracking file](#benchmark-council-tracking-file) | benchmark | next to each result file | once, at the end | `BenchmarkTrackingReport.from_dict` |
| [Rolling checkpoint](#rolling-checkpoint) `intermediate_latest.json` | benchmark | `--intermediate_results_folder` | replaced after every part of a run | `read_checkpoint` in [benchmarks/checkpoint.py](../benchmarks/checkpoint.py) |
| [Usage log](#usage-log) | both | the file that `ABISS_USAGE_LOG` names | appended per event | `json.loads` per line |
| [Trace log](#trace-log) | both | the file that `ABISS_TRACE_LOG` names | appended per batch of answers | `json.loads` per line |

A council-tracking file always sits next to its question file or result file. Its name is that file's path with `_council_tracking.json` in place of the extension (`tracking_path_for` in [utils/run_records.py](../utils/run_records.py)). Without `--intermediate_results_folder`, neither pipeline writes a manifest or checkpoints. The generation then records neither its settings nor its environment, and it cannot resume. The benchmark still records both in the `run_metadata` of each result file.

[CONCEPTS.md](CONCEPTS.md) defines the terms of this page, such as *meaning*, *writer*, *free step*, *copy* and *stated answer*.

## Generation

### Question file

The generation writes the kept questions to `--output_path` (default `dataset.json`) after the last validation step, with indentation 4. The file is a JSON array with one record per question object. An answerable question gives one record. An ambiguous question gives two records, one per meaning, which share `question` and `ambiguity_group_id`. An unanswerable question gives one record without a reference SQL.

The order of the records carries no meaning. Each validation step puts the questions that it did not check before the checked questions that passed, so the order changes from step to step. Join records by `question_id`.

`question_from_dict` in [dataset_dataclasses/question.py](../dataset_dataclasses/question.py) reads one record. It builds a `Question` for an answerable category and a `QuestionUnanswerable` for every other category. It raises an error for a record that lacks a field or names an unknown category. It also raises an error for an answerable record that holds a field of `QuestionUnanswerable`, and for an `is_solvable` that contradicts the category. `load_questions` in [benchmarks/run_setup.py](../benchmarks/run_setup.py) reads a whole file and lists every record that does not load.

```python
import json
from dataset_dataclasses.question import question_from_dict

with open("outputs/question_generation/bird_questions.json", encoding="utf-8") as f:
    questions = [question_from_dict(record) for record in json.load(f)]
```

| Field | Type | Meaning |
| --- | --- | --- |
| `db_id` | string | The database of the question, a folder name under the database root. |
| `question` | string | The question text. The two meanings of an ambiguous question share it. |
| `evidence` | string or null | The evidence that comes with the question. Null for a category without evidence. |
| `sql` | string or null | The reference SQL. Null for an unanswerable question. |
| `category` | object | The question's category (see the table below). |
| `question_style` | string | `formal`, `colloquial` or `interrogative`. |
| `question_difficulty` | string | `simple`, `moderate`, `complex` or `highly_complex`. For a question with a reference SQL, the level that `classify_sql_difficulty` measures from that SQL. For an unanswerable question, the requested level. |
| `requested_difficulty` | string or null | The level that the writer's prompt asked for. Null only for a question built outside the generation. |
| `generator_model` | string or null | The writer: the folder name of its model path. Null only for a question built outside the generation. |
| `question_id` | string or null | `q_<hash>_<position>`. The hash covers the model path, the seed, the category class, the database, the style, the requested difficulty and the sample index (`answer_hash` in [generators/generator.py](../generators/generator.py)). The position tells the two meanings apart. Null only for a question built outside the generation. |
| `hidden_knowledge` | string | Only in records of ambiguous and unanswerable questions. For a meaning, the fact that fixes the meaning, from which the simulated user answers. For an unanswerable question, the expected feedback, against which the graders judge a system's feedback. |
| `is_solvable` | boolean | Only in records of ambiguous and unanswerable questions. True for a meaning of an ambiguous question, false for an unanswerable question. It must agree with the category. |
| `ambiguity_group_id` | string or null | Only in records of ambiguous and unanswerable questions. `amb_<hash>`, with the hash of `question_id`, shared by the two meanings. Null for an unanswerable question. |

The `category` object names the category and its kind:

| Field | Type | Meaning |
| --- | --- | --- |
| `name` | string | The category name, such as `Structure Ambiguity`. |
| `subname` | string or null | The subcategory name, such as `Scope Ambiguity`, or null for a category without one. |
| `answerable` | boolean | The category's `is_answerable()`. |
| `solvable` | boolean | The category's `is_solvable()`. |

The loader finds the category by `name` and `subname` in the registry of [categories/](../categories), and it takes the two flags from the category class. The flags give the kind of a question: answerable when both are true, ambiguous when only `solvable` is true, and unanswerable when both are false.

### Generation council-tracking file

The generation writes this file once, after the question file, with indentation 2. It holds the record of every validation step that had questions to check, every answer of the writers, and the run manifest. `GenerationTrackingReport` in [dataset_dataclasses/council_tracking.py](../dataset_dataclasses/council_tracking.py) defines the format.

```python
from dataset_dataclasses.council_tracking import GenerationTrackingReport

report = GenerationTrackingReport.load("outputs/question_generation/bird_questions_council_tracking.json")
```

| Field | Type | Meaning |
| --- | --- | --- |
| `stages` | array of stage records | One entry per validation step that had questions to check, in the order of the steps. |
| `generation_answers` | array of writer-answer records | Every Phase 1 and Phase 2 answer of every writer, with its tries. |
| `run_manifest` | object or null | A copy of [`generation_manifest.json`](#run-manifest) as it stands at the end of the run. Null for a run without an intermediate folder. |

#### Stage records

Each entry of `stages` describes one validation step: the placeholder check or one of the ten stages. A step whose question types are absent from the run checks nothing and writes no entry, but it still writes its checkpoint.

Inside an entry, `question_index` and the positions in `validities` index the list of questions that the step checked. That list holds only the step's question types, in the order of its type tests. Stage 2, for example, checks the ambiguous meanings first and the answerable questions after them. The indices of two steps therefore name different questions, so join records by `question_id`.

The table of the validation steps in [ARCHITECTURE.md](ARCHITECTURE.md#validation) gives each step's `stage_name`, the questions that it checks and the records that it fills. A step's checkpoint label is `after_<stage_name>`. Every step can also hold events of kind `group_partner_removed`.

A stage record (`StageResult`) has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `stage_name` | string | The step's name (see the [table of the validation steps](ARCHITECTURE.md#validation)). |
| `validities` | array of booleans | `validities[i]` is true when the i-th checked question passed the step's own rule. False is a removal by the step. |
| `question_votes` | array of vote records | One entry per checked question, ordered by `question_index`, with the council's votes. Empty for the placeholder check and Stages 1 and 2, which have no council. |
| `events` | array of event records | One record per removal reason, and one per partner removed by the pair rule. |
| `attempt_judgments` | array of judgment records | Stage 7 only: the judges' votes on each challenger query that they judged. Empty elsewhere. |
| `challenger_attempts` | array of attempt records | Stages 5, 6 and 7 only: one record per checked question and challenger. Empty elsewhere. |

#### Votes of a question

An entry of `question_votes` (`QuestionVotes`) holds the council's votes on one question. The benchmark's council-tracking file uses the same record for the feedback grades.

| Field | Type | Meaning |
| --- | --- | --- |
| `question_index` | integer | In the generation, the question's index in the list that the step checked. In the benchmark's `feedback_votes`, the conversation's index in the result file's `conversations`. |
| `question_text` | string | The question text. |
| `votes` | array of model votes | The votes, in the order of the council models. Stage 9 lists the votes of every comparison one after the other. |
| `aggregate_result` | boolean | In the generation, the step's decision on the question, equal to `validities[question_index]`. In the benchmark, true when the graders judged the feedback explained. |
| `question_id` | string or null | The question's `question_id`. |

A model vote (`ModelVote`) holds one model's vote on one prompt:

| Field | Type | Meaning |
| --- | --- | --- |
| `model_name` | string | The model as its engine loaded it: the path or hub id that the run received. In the `question_votes` of Stages 5, 6 and 7, the challenger. |
| `vote` | boolean, integer or null | The vote. Its meaning depends on the stage (see [What a vote means](#what-a-vote-means-in-each-stage)). |
| `competitor` | string or null | Stage 9 only: the label of the competing category of this comparison, "Name (Subname)" or "Name". |
| `tries` | array of try records | The [tries](#tries-of-a-council-answer) of the judgment behind the vote. Empty for a vote that the code computes from another answer: the votes in the `question_votes` of Stages 5, 6 and 7, whose answers sit in `challenger_attempts`. |
| `own_category_first` | boolean or null | Stage 9 only: true when the first prompt showed the question's own category as Category A, false when it showed the competitor first. The order is drawn from the comparison's content. |
| `wrote_question` | boolean or null | In the generation, true when this model wrote the question, so that the writer rule leaves the vote out while another member votes. False for every other model, and for every vote on a question whose writer is not on the council. Null in the benchmark. |
| `is_tested_system` | boolean or null | The self-grading flag of the benchmark's feedback grades: true when this grader is the model of the tested system whose feedback it grades, false for every other grader. Null in the generation. |
| `confirmed_competitor` | boolean or null | Stage 9 only: true when the second answer, with the two categories swapped, chose the competitor again, false when it chose the own category. Null when no second answer was asked, because the first answer chose the own category. |
| `confirmation_tries` | array of try records | Stage 9 only: the tries of the second answer. Empty when none was asked. |

#### What a vote means in each stage

Every council vote of the generation follows the *writer rule*. The writer of a question is asked like every other council member, and its vote is recorded with `wrote_question` true. But the vote does not count while another member votes. In a council of one model, the writer is the only voter, and its vote counts (`counted_votes` in [validators/validator.py](../validators/validator.py)). A decision applies its rule to the counted votes, so the file holds what is needed to compute the decision again with every vote counted.

The table gives the meaning of `ModelVote.vote` and the rule of each step's decision. A step without a council decides by its own checks, and its records are events only.

| Step | Entries of `question_votes` | `vote` | The question passes when |
| --- | --- | --- | --- |
| placeholder check | none | none | no field of the question is a copy of the output template |
| Stage 1 | none | none | no kept question repeats it |
| Stage 2 | none | none | its reference passes every rule of the stage, and the two references of an ambiguous question give results that EX tells apart |
| Stage 3 | one per question or meaning, and the two meanings of a pair share the pair's votes | true = Yes, the question belongs to its category | the counted Yes votes outnumber the counted No votes (a tie rejects) |
| Stage 4 | one per answerable question or meaning, each meaning judged alone | true = Yes, the reference SQL answers the question | the counted Yes votes outnumber the counted No votes |
| Stage 5 | one per answerable question with evidence, one computed vote per challenger | true = the challenger's query, written without the evidence, gives the reference's result under the EX comparator. False = another result. Null = no usable SQL or no comparison result, which is no vote | no counted vote is true |
| Stage 6 | one per answerable question or meaning, each meaning checked alone, one computed vote per challenger | true = the challenger's query, written with the withheld information, gives the reference's result under the EX comparator. False = another result. Null = no usable SQL or no comparison result, which does not reach the reference | at least one counted vote is true |
| Stage 7 | one per unanswerable question, one computed vote per challenger | true = the judges accepted this challenger's query as an answer. False = not accepted, not judged because it returned no rows or only NULL values, or no usable SQL | no counted vote is true |
| Stage 8 | one per unanswerable question | true = Yes, the feedback explains why the database cannot answer the question | the counted Yes votes outnumber the counted No votes |
| Stage 9 | one per unanswerable question or meaning, with the votes of every comparison, and the two meanings of a pair share the pair's votes | integer: 0 = the judge chose the own category, in its first answer or in the swapped second answer. 1 = the judge chose the competitor in both orders | in every comparison, the counted 0 votes outnumber the counted 1 votes (a tie rejects) |
| Stage 10 | one per question or meaning, and the two meanings of a pair share the pair's votes | true = Yes, the question is written in its style | the counted Yes votes outnumber the counted No votes |

Stage 9 compares a question only with competitors of its kind, ambiguous or unanswerable, whose questions take the same shape. The shape is the parts of the record (evidence, hidden knowledge, reference SQL) and the pairing. A question without any such competitor passes with an empty `votes` list. A first answer for the competitor is asked again with the order swapped, and `vote` is 1 only when the second answer repeats it.

In Stage 7 the votes of `question_votes` summarize the judges' work. The judges' own votes sit in `attempt_judgments`, where `vote` true means Yes, the query answers the question. The writer's query is judged and recorded like the others, but an accepted query of the writer removes the question only in a council of one.

#### Removal events

An event (`StageEvent`) records one reason for one removal.

| Field | Type | Meaning |
| --- | --- | --- |
| `event` | string | The kind of the event (see the table below). |
| `db_id` | string | The question's database. |
| `question_text` | string | The question text. |
| `question_id` | string or null | The question's `question_id`. |
| `ambiguity_group_id` | string or null | The question's ambiguity group, or null for a question outside a pair. |
| `detail` | string or null | The reason in words. Every event that the pipeline writes has one. |

The constants `EVENT_*` in [dataset_dataclasses/council_tracking.py](../dataset_dataclasses/council_tracking.py) define the kinds:

| `event` | Constant | Step | `detail` |
| --- | --- | --- | --- |
| `placeholder_text` | `EVENT_PLACEHOLDER` | placeholder check | `<field>: '<text>'`, where the field is `question`, `hidden_knowledge` for a meaning or `feedback` for an unanswerable question. A question gets one event per such field. |
| `duplicate` | `EVENT_DUPLICATE` | Stage 1 | `<rule>; matches db_id=..., ambiguity_group_id=..., question='...'`, where the rule is `exact copy (same text and hidden knowledge)`, `same question text` or `same SQL template`. The other meaning of a removed pair gets `another interpretation of this question repeats a kept question`. |
| `reference_sql_failed` | `EVENT_REFERENCE_SQL_FAILED` | Stage 2 | Starts with `reference SQL` and names the reason (see [Removal reasons of Stage 2](#removal-reasons-of-stage-2)). |
| `interpretations_not_distinct` | `EVENT_SAME_RESULTS` | Stage 2 | `results are equivalent under the EX comparator (prediction '...', reference '...')`, or `the reference results could not be compared: a query failed, or the comparison reached its work limit`. Both meanings get an event. |
| `reference_reached_without_evidence` | `EVENT_REACHED_WITHOUT_EVIDENCE` | Stage 5 | `reached the reference without the evidence: ` and the counted challengers that reached it. |
| `reference_not_reached` | `EVENT_REFERENCE_NOT_REACHED` | Stage 6 | Who failed (`no council model other than the writer`, `the only council model, the question's writer, has not`, or `no council model (the writer is not on the council, so every model counts)`), then ` reached the reference: ` and each model's outcome: `reached the reference`, `another result` or `no result (<problem>)`, with a note on the writer. |
| `group_partner_removed` | `EVENT_GROUP_PARTNER_REMOVED` | every step | `its other interpretation was removed by <stage_name>`, or `the group had a wrong number of interpretations before <stage_name>`. |

The steps with a council and without events of their own, Stages 3, 4 and 7 to 10, explain their removals through their votes.

#### Counting removals per stage

A false entry of `validities` is a removal by the step's own rule, so the step's own removals are its false entries. After each step, the generator also removes the other meaning of every ambiguous question that lost one meaning in the step ([validators/ambiguity_groups.py](../validators/ambiguity_groups.py)). This pair rule records each such removal as an event of kind `group_partner_removed`, while `validities` still shows the partner as passed. The total loss of a step is therefore its false entries of `validities` plus its events of kind `group_partner_removed`.

Every other event kind gives the reason for a removal that `validities` already counts, so do not add those events to the count. One question can have several events, for example one `placeholder_text` event per placeholder field. A step without an entry in `stages` removed nothing, and the questions that entered it pass on unchanged. The entry of the placeholder check lists every generated question, so its `validities` has one entry per question that the writers wrote.

```python
from dataset_dataclasses.council_tracking import EVENT_GROUP_PARTNER_REMOVED, GenerationTrackingReport

report = GenerationTrackingReport.load("outputs/question_generation/bird_questions_council_tracking.json")
for stage in report.stages:
    own = stage.validities.count(False)
    partners = sum(1 for event in stage.events if event.event == EVENT_GROUP_PARTNER_REMOVED)
    print(f"{stage.stage_name}: {len(stage.validities)} checked, {own + partners} removed")
```

#### Removal reasons of Stage 2

Stage 2 gives the kind `reference_sql_failed` to every reference that it removes on its own, whatever the reason, and the event's `detail` tells the reasons apart. Count Stage 2's removals by their `detail`, not by their kind, when the reason matters. A pair whose two references EX cannot tell apart has its own kind, `interpretations_not_distinct`. The stage compares a pair only when both references passed the rules below.

The stage checks a reference against these rules, in this order, and records the first reason that applies:

1. The SQL reads the current date or time. The stage checks this before it runs the SQL.
2. The SQL returns more columns than `MAX_REFERENCE_COLUMNS`.
3. The SQL averages or sums a column whose values are words.
4. A LIMIT cuts through rows that tie on the ORDER BY.
5. The rows depend on the order in which SQLite reads the tables.
6. The SQL does not finish within `REFERENCE_SQL_TIME_LIMIT_SECONDS`.
7. The SQL fails.
8. The SQL returns only NULL values.
9. The SQL returns no rows.

The `detail` of `reference_sql_failed` is `reference SQL` followed by the reason's text. `SQLExecutability.validate` in [validators/sql_executability.py](../validators/sql_executability.py) writes these texts, and `rows_left_open` in the same file gives the texts of rules 4 and 5. Some texts hold values of the reference, such as its column count or the SQLite error. To count the removals by reason, match the start of each `detail` against the fixed start of each text in the code. Let the longest match decide, because two of the texts begin with the same words.

#### Challenger attempts

In Stages 5, 6 and 7, every council model writes SQL for each checked question. It writes without the evidence in Stage 5, with the withheld information in Stage 6, and with the question and its evidence in Stage 7. Each stage keeps one record (`ChallengerAttemptRecord`) per checked question and challenger, question by question and model by model, also for an attempt that gave no vote. A record is not a removal by itself. The vote of the same model in the stage's `question_votes` gives the outcome of the attempt.

| Field | Type | Meaning |
| --- | --- | --- |
| `question_index` | integer | The question's index in the list that the stage checked. |
| `question_id` | string or null | The question's `question_id`. |
| `model_name` | string | The challenger. |
| `sql` | string or null | The SQL of the challenger's answer. Null when the answer holds an empty query. |
| `problem` | string or null | Why the attempt gave no usable result, or null when its SQL ran with result columns, read a table and, in Stages 5 and 6, was compared with the reference. |
| `row_count` | integer or null | The number of rows that the SQL returned. Null when the SQL did not run: an empty query, an error or the time limit. |
| `tries` | array of try records | The [tries](#tries-of-a-council-answer) of the challenger's answer. Questions with the same prompt share one answer, so their records repeat the same tries. |

The `problem` of an attempt is one of these texts:

| `problem` | Effect |
| --- | --- |
| `no SQL (the answer holds an empty query)` | no vote in Stage 5, not reached in Stage 6, not solved in Stage 7 |
| `no SQL (the query returns no result columns, as a comment-only query does)` | the same |
| `no SQL (the query reads no table of the database)` | the same |
| `time limit of 3 seconds exceeded` | the same |
| `error: <message>` | the same |
| `the comparison with the reference result has no result: the reference SQL failed, or the comparison reached its work limit` | Stages 5 and 6 only: no vote in Stage 5, not reached in Stage 6 |

In Stage 7, an attempt with a null `problem` goes to the judges only when it returned at least one value that is not NULL. An attempt that returned no rows or only NULL values counts as not solved without a judgment.

#### Judgments of Stage 7

Stage 7 keeps one record (`AttemptJudgment`) per challenger query that the judges saw. A judge sees the question as a user asks it, with its evidence and the challenger's SQL, and without the explanation of why the question is unanswerable.

| Field | Type | Meaning |
| --- | --- | --- |
| `question_index` | integer | The question's index in the list that the stage checked. |
| `question_id` | string or null | The question's `question_id`. |
| `question_text` | string | The question text. |
| `attempt_model` | string | The challenger whose query the judges saw. |
| `attempt_sql` | string | The challenger's SQL. |
| `judge_votes` | array of model votes | One vote per judge: true = Yes, the query answers the question. Each vote keeps its tries and `wrote_question`. |
| `accepted` | boolean | True when the counted Yes votes outnumber the counted No votes. |

#### Writer answers

`generation_answers` holds one record (`GenerationAnswerRecord`) per answer of a writer. Phase 1 gives one record per sample of each question request, and Phase 2 one record per SQL request. The records cover every written question, also the questions that the validation removed.

| Field | Type | Meaning |
| --- | --- | --- |
| `model_name` | string | The writer as its engine loaded it: the path given with `--model_names`. The question's `generator_model` holds the folder name of this path. |
| `step` | string | `question` for a Phase 1 answer, `sql` for a Phase 2 answer. |
| `question_ids` | array of strings | Phase 1: the questions built from this answer, one or the two meanings of an ambiguous question. Phase 2: the one question whose SQL the answer gives. |
| `tries` | array of try records | The [tries](#tries-of-a-council-answer) of the answer. |

### Generation checkpoints

The generation writes a checkpoint after every step into `--intermediate_results_folder`, as `intermediate_<label>.json` with indentation 4. Each checkpoint holds the questions after the step together with the stage records up to that step, in one file, so that the two always agree. A resume with `--resume` loads each writer's generation checkpoint, then continues the validation after the last validation label that it finds ([generators/generator.py](../generators/generator.py)). A writer with only its Phase 1 checkpoint runs only Phase 2 again. Every step writes its checkpoint, so a resume stops when a step has none while a later step has one: the steps changed since the run started, or a file was deleted. A resume of a folder without a run starts from the beginning, with a warning.

| Label | Written | Questions |
| --- | --- | --- |
| `gen_<index>_<folder>_questions` | after Phase 1 of one writer | the writer's questions without SQL. `question_difficulty` still holds the requested level. |
| `gen_<index>_<folder>` | after Phase 2 of one writer | the writer's questions with their references and measured difficulty |
| `initial` | before the validation | the questions of every writer, in the order of `--model_names` |
| `after_placeholder_check` to `after_style_conformance` | after each validation step | the questions that the step kept. The label is `after_<stage_name>`, with the names of the [table of the validation steps](ARCHITECTURE.md#validation). |

In the labels of the writers, `<index>` counts from 0 in the order of `--model_names`, and `<folder>` is the folder name of the writer's model path. The index keeps two writers with the same folder name apart. `load_checkpoint(folder, label)` in [generators/checkpoint.py](../generators/checkpoint.py) returns the questions, the stage records and the writer answers of one checkpoint, or None when the file does not exist.

| Field | Type | Meaning |
| --- | --- | --- |
| `format_version` | integer | The format of the checkpoints and their records (`CHECKPOINT_FORMAT_VERSION` in [generators/checkpoint.py](../generators/checkpoint.py)). |
| `label` | string | The checkpoint's label. |
| `questions` | array of question records | The questions after the step, as in the [question file](#question-file). |
| `tracking` | array of stage records | The [stage records](#stage-records) of every validation step up to this one. Empty for the labels of the writers and for `initial`. |
| `generation_answers` | array of writer-answer records | The [writer answers](#writer-answers) of one writer: its Phase 1 answers in the label that ends in `_questions`, and its Phase 1 and Phase 2 answers in the other. Empty for `initial` and the validation labels. |

### Run manifest

At the start of every launch, the generation writes or updates `generation_manifest.json` in the intermediate folder (`prepare_run_folder` in [generators/checkpoint.py](../generators/checkpoint.py)). A new run records its settings and its first attempt. A resume compares its settings with the recorded ones, refuses any difference, and appends its own attempt. A new run refuses a folder that already holds a manifest. The council-tracking file repeats the manifest under `run_manifest`. `load_manifest(folder)` returns it, or None for a folder without one.

| Field | Type | Meaning |
| --- | --- | --- |
| `format_version` | integer | `CHECKPOINT_FORMAT_VERSION`. A resume refuses a manifest of another version. |
| `settings` | object | The settings that a resume must match exactly (`run_settings` in [generators/generator.py](../generators/generator.py)). |
| `attempts` | array of objects | One record per launch of the run, oldest first. |

The `settings` record maps each field to the option, variable or file that sets it:

| Field | Type | Option, variable or file |
| --- | --- | --- |
| `db_name` | string or null | `--db_name` |
| `db_root_path` | string | `--db_root_path`, as an absolute path |
| `db_ids` | array of strings | `--db_ids`, or every database under the root |
| `database_sha256` | object | the SHA-256 of each SQLite file, by database id |
| `column_descriptions_sha256` | object | by database id, the SHA-256 of the CSV files in the database's `database_description/` folder, in name order, or null for a database without them |
| `categories` | array of strings | the class names of `--categories`, or of every category |
| `styles`, `difficulties` | array of strings | `--styles`, `--difficulties` |
| `validation_categories` | array of strings | the class names of the competitors of Stage 9: every category, or with `--limit_categories` the categories of `--categories` |
| `generator_models`, `validator_models` | array of strings | `--model_names`, in the same order |
| `generator_sampling`, `validator_sampling` | array of objects | each model's resolved free-step sampling: the values of its `generation_config.json` and the sampling file (`--sampling_overrides`, by default `configs/sampling.json` for a vLLM council), with `max_tokens` from `--generator_max_tokens` or `--validator_max_tokens`, `seed` from `--seed` and, for the writers, `n` from `--n_samples`. A council behind OpenAI's or Anthropic's API records no seed. |
| `generator_quantization`, `validator_quantization` | array of strings or nulls | `--quantization`, null for a model without one or behind an API |
| `model_files_sha256` | object | by model: the SHA-256 of its configuration, tokenizer and chat-template files, and `hub_commits`, the Hugging Face commits of the folder when it tells them. Empty for a model given as a hub id. |
| `n_samples`, `seed` | integer | `--n_samples`, `--seed` |
| `decoding` | object | `copy_max_tokens` from `--copy_max_tokens`, and for a council behind an API `council_backend`, its backend, server and reasoning settings |
| `schema_rows` | integer | `--schema_rows` |

An attempt record describes the code, libraries and machine of one launch. The fields `started_at` to `cuda_visible_devices` come from `collect_environment` in [utils/run_records.py](../utils/run_records.py), which the benchmark's attempts share.

| Field | Type | Meaning |
| --- | --- | --- |
| `started_at` | string | The UTC start time of the launch, ISO 8601 to the second. |
| `hostname` | string | The machine's host name. |
| `command` | array of strings | The command line of the launch. |
| `python` | string | The Python version. |
| `platform` | string | The operating system. |
| `sqlite_version` | string | The SQLite library version. |
| `library_versions` | object | The version of each library that can change prompts, decoding or scoring (`RECORDED_LIBRARIES`), or null for one that is not installed. |
| `git` | object | `commit`, `dirty` (the tree had changes) and `diff_sha256` (the SHA-256 of `git diff HEAD`, untracked files excluded). Each is null when git cannot tell. |
| `gpus` | array of strings or null | One line per GPU from `nvidia-smi`: name, memory and driver. Null without `nvidia-smi`. |
| `cuda_visible_devices` | string or null | The value of `CUDA_VISIBLE_DEVICES`. |
| `engine_kwargs` | object | vLLM council only: each model's engine settings, its entry in `MODEL_ENGINE_SETTINGS` with the shared settings of `get_engine_kwargs` and the run's `--tensor_parallel_size`, `--max_num_seqs`, `--gpu_memory_utilization` and `--quantization`. |
| `council_api` | object | API council only: `api_key_env` (the name of the key's variable, never the key), `timeout_seconds`, `max_retries` and `max_concurrency`. |
| `usage_log`, `trace_log` | string or null | The absolute paths that `ABISS_USAGE_LOG` and `ABISS_TRACE_LOG` named, or null. |
| `sampling_sources` | object | By model: `source`, where its sampling values came from, and `overrides`, its entry in the sampling file. |
| `run_config` | object | `protocol_file`, `protocol_sha256`, `machine_file` and `machine_sha256` of `--config` and `--machine` (null without the file), and `arguments`, every resolved option. |

The quickest way to rebuild a run is `attempts[0].run_config`, which holds every resolved option and the hashes of the protocol and machine files. A resume refuses any difference in `settings`. The code, the library versions, the engine settings and the GPUs may change between attempts, and each attempt records them. A resume logs a warning when the code, the library versions or SQLite differ from the previous attempt, as the benchmark's resume does.

## Benchmark

### Result file

The benchmark writes one result file per tested system, at the path of its `--output_paths` entry, after the evaluation. `write_outputs` in [benchmarks/run_setup.py](../benchmarks/run_setup.py) writes it with indentation 4. It refuses an existing file without `--overwrite`, except on a resume of a run that stopped after its evaluation. The file holds one `Results` record ([dataset_dataclasses/benchmark.py](../dataset_dataclasses/benchmark.py)).

```python
import json
from dataset_dataclasses.benchmark import Results

with open("outputs/interaction/bird_qwen25_32b.json", encoding="utf-8") as f:
    results = Results.from_dict(json.load(f))
```

| Field | Type | Meaning |
| --- | --- | --- |
| `agent_name` | string | The system's name: its `--system_names` entry, or the folder name of its model. |
| `user_name` | string | The simulated user: the folder names of the council models, joined by `+`. |
| `dataset_name` | string | `--db_name`. |
| `conversations` | array of conversations | One conversation per question and category use, the category uses of a question in the order of `--category_uses`. |
| `run_metadata` | object | The run's settings and the record of every launch (see [Run metadata](#run-metadata)). |

#### Conversations

A conversation (`Conversation`) holds one question in one category use, every turn, the final answer and the metric fields. There are four *category uses*. In `ground_truth` the system sees the question's category, and in `predicted` its own predicted category. In `no_category` it sees the whole taxonomy, and in `no_taxonomy` neither. A system without classification runs only `no_category` and `no_taxonomy`.

| Field | Type | Meaning |
| --- | --- | --- |
| `question` | object | The question record, as in the [question file](#question-file). |
| `category_use` | string | `ground_truth`, `predicted`, `no_category` or `no_taxonomy`. |
| `interactions` | array of turns | The turns in order (see below). |
| `predicted_category` | object or null | The system's classification of the question, as a [category object](#question-file). Every category use of a system that classifies carries it. Null for a system without classification, and in every category use of a question that the system declined to classify, such as a refused one. For the built-in system, `classification_record` shows the refusal. |
| `predicted_sql` | string or null | The SQL of the turn that ended the conversation with SQL. |
| `predicted_feedback` | string or null | The feedback of the turn that ended the conversation with feedback. |
| `recognition` | boolean or null | Recognition (see [Metrics](#metrics)). |
| `classification` | boolean or null | Classification. |
| `solved` | boolean or null | EX. |
| `explained` | boolean or null | FB. |
| `hedgeable` | boolean or null | For a meaning of an ambiguous question: true when the references of the two meanings return the same number of rows, so that one answer could pass both. Null for a question that is not ambiguous, when the other meaning is not in the run, or when a reference gives no result. |
| `hedged` | boolean or null | For a correct answer to a meaning: true when the answer also passes the other meaning's reference. EX still counts it as correct. Null for an answer that is not correct and wherever `matches_other_meaning` is null. |
| `matches_other_meaning` | boolean or null | For every SQL answer to a meaning whose other meaning is in the run, correct or not: true when the answer passes the other meaning's reference under EX. A comparison without a result counts as false. Null without SQL, for a question that is not ambiguous, and when the other meaning is not in the run. |
| `ex_status` | string or null | Why EX gave its verdict: `match`, `mismatch`, `error` (the predicted SQL failed to run and did not time out), `timeout` (it ran out of time on its last execution) or `no_result` (no result for another reason, such as a failing reference or the comparison's work limit). `solved` is true exactly for `match`. Null when EX compared nothing: no predicted SQL, or no reference SQL. |
| `ex_seconds` | number or null | The elapsed seconds of the predicted query's execution that counted for `ex_status`: the second one after a timeout, because EX runs a query that timed out once more. Null when `ex_status` is null. |
| `classification_record` | object or null | How the system obtained its category answer: an [answer record](#answer-records-of-a-tested-system) for the built-in system, whatever a plug-in system reports, or null. |

A conversation ends with the first turn that holds SQL or feedback, or with a failed turn. A *failed turn* is a response that does not hold exactly one valid action. The benchmark clears all its action fields, and the conversation ends without an answer. The Predicted-mode conversation of a question that the system declined to classify starts with one failed turn, which has no `response_record`, so it ends before the first step.

#### Turns

Each entry of `interactions` (`Interaction`) is one turn: the system's response and, after a clarification question, the simulated user's answer.

| Field | Type | Meaning |
| --- | --- | --- |
| `system_response` | object | The system's response (see below). |
| `user_response` | string or null | The simulated user's answer to the clarification question. An Irrelevant label, and every clarification question on an unanswerable question, gets the style's fixed sentence. Null for the turn that ended the conversation. |
| `relevance` | string or null | The turn's final label: `Relevant`, `Technical` or `Irrelevant`. Null where `user_response` is null. |

With `--oracle_knowledge`, the first turn of every conversation is a completed clarification turn: the question `Could you clarify what you mean?`, answered with the meaning's hidden knowledge and labelled `Relevant`. The simulated user never runs in that condition.

| Field | Type | Meaning |
| --- | --- | --- |
| `system_question` | string or null | The clarification question of the turn. |
| `system_sql` | string or null | The SQL of the turn. |
| `system_feedback` | string or null | The feedback of the turn. |
| `response_record` | object or null | How the system obtained the response: an [answer record](#answer-records-of-a-tested-system) for the built-in system, whatever a plug-in system reports, or null. |
| `check_results` | object or null | The benchmark's check of the response ([benchmarks/response_check.py](../benchmarks/response_check.py)): `{"one_action": {"passed": ..., "problems": [...]}}`. The problems are `no action: every field is empty`, `<n> actions: <fields>` and `a clarification question on the final turn`. Null for the completed turn of the oracle condition. |
| `received_fields` | object or null | The three action fields as the system gave them, kept only when the check changed them: a failed turn has all three cleared, and text such as `None`, `null` or blank text becomes null. Null when the check changed nothing. |

#### Answer records of a tested system

The built-in system (`SystemLLM` in [agents/system_llm.py](../agents/system_llm.py)) records how it obtained each answer in `response_record` and `classification_record`. The answer itself is the response's action, or the conversation's `predicted_category`. A classification that the provider refused has no `predicted_category`: its record says `copy_failed` with the finish reason `refusal`. Any other classification without a category stops the run. A tested system answers once, without retries.

| Field | Type | Meaning |
| --- | --- | --- |
| `status` | string | `stated` (the stated answer fit the format, so no copy ran), `copied` (the copy gave a valid answer) or `copy_failed` (no valid answer). |
| `forced_closure` | boolean | True when the free output ended inside its reasoning, which the adapter closed before the copy. |
| `free_answer` | string or null | The free answer. Null after a forced closure. |
| `tokens` | object or null | The answer's [token counts](#token-counts), or null from an adapter that does not count them. |
| `trace_id` | string or null | The id of the answer's line in the [trace log](#trace-log), or null when the run wrote no trace log. |
| `finish_reason` | string or null | How the free step ended: `stop`, `length` or another reason of the engine. The OpenAI and Anthropic backends report `stop`, `length`, `refusal` or the provider's own reason. |

#### Run metadata

`run_metadata` holds the settings of the run, which a resume must match except for the input records, and the record of every launch. The result files of one launch share it, except `system_index` and `system_key`.

| Field | Type | Meaning |
| --- | --- | --- |
| `db_name` | string | `--db_name`. |
| `db_root_path` | string | `--db_root_path`, as an absolute path. |
| `question_paths` | array of strings | The question files (`--question_path`), as absolute paths. |
| `categories` | array of objects | The taxonomy that the systems see (`--categories`): `name`, `subname` and `class_name` of each category. |
| `db_ids` | array of strings | The databases of the run, sorted. |
| `balanced`, `balance_by`, `balance_cap` | boolean, string, integer or null | `--balanced`, `--balance_by` (`category` or `group`) and `--balance_cap`. |
| `max_steps` | integer | `--max_steps`: the clarification turns that a system may take before its final turn. |
| `system_models` | array of strings | Each system's model, as an absolute path when it exists on the machine. |
| `system_agents` | array of strings | Each system's name. |
| `council_models` | array of strings | The simulated-user council (`--model_names`). |
| `user_agent_name` | string | The same value as `user_name`. |
| `feedback_models` | array of strings | The feedback graders: `--feedback_models`, or the council. |
| `system_max_tokens`, `council_max_tokens`, `copy_max_tokens` | integer | The budgets of the free step and the copy allowance. |
| `seed` | integer | `--seed`. |
| `system_sampling` | array of objects | One sampling record per system with a model: `model`, `source`, `overrides` and `resolved`, the free-step values with `max_tokens` and, except behind OpenAI's or Anthropic's API, `seed`. |
| `council_sampling` | array of objects | The same record for each distinct council or grader model. |
| `question_file_sha256` | array of strings | The SHA-256 of each question file. |
| `database_sha256` | object | The SHA-256 of each database file that the questions use. |
| `large_references` | array of objects | Each evaluated reference that returns more than 100,000 rows (`QUERY_CACHE_MAX_ROWS`), as `{"question_id": ..., "rows": ...}`. |
| `excluded_clock_references` | array of strings | The `question_id` of each question left out because a reference of its unit reads the current date or time. A pair leaves together. |
| `column_descriptions_sha256` | object | The SHA-256 of each database's column descriptions, as in the generation's manifest, or null for a database without them. |
| `model_files_sha256` | object | The file hashes of every model, as in the generation's manifest. |
| `system_class` | object | Only with `--system_class`: `spec` and `module_sha256`, the SHA-256 of the file that defines the class. |
| `system_backend` | object | Only for systems behind an API: the backend's `name`, `base_url` and the settings that decide the answers. |
| `category_uses` | array of strings | The category uses of the run. |
| `recusal` | string | The stored identifier of the benchmark's self-vote rule (`RECUSAL_RULE` in [benchmarks/benchmark.py](../benchmarks/benchmark.py)): every council member counts, and the self-grading flag only marks the votes. |
| `oracle_knowledge` | boolean | `--oracle_knowledge`. |
| `question_count` | integer | The questions of the run after selection and balancing. |
| `questions_sha256` | string | The SHA-256 of those question records as JSON with sorted keys. |
| `system_index` | integer | The system's position among the systems of the launch. |
| `system_key` | string | `<system_index>:<agent_name>`, the system's key in the rolling checkpoint. |
| `attempts` | array of objects | One record per launch of the run, oldest first. |

A resume compares the settings with each model reduced to its folder name, and it refuses any difference. It only warns when a record of the inputs changed: `db_root_path`, `question_paths`, `question_file_sha256`, `database_sha256`, `column_descriptions_sha256`, `model_files_sha256` and `large_references` (`RECORDED_ONLY_KEYS` in [benchmarks/checkpoint.py](../benchmarks/checkpoint.py)).

An attempt record holds the fields `started_at` to `cuda_visible_devices` of the [generation's attempt record](#run-manifest), and these fields of the benchmark:

| Field | Type | Meaning |
| --- | --- | --- |
| `engine_kwargs` | object | The vLLM engine settings of each model, keyed `council:<model>` or `system:<model>`. A system behind an API has no entry. |
| `max_num_seqs`, `tensor_parallel_size` | integer or null | `--max_num_seqs`, `--tensor_parallel_size`. |
| `system_max_batch_size`, `council_max_batch_size`, `user_chunk_size` | integer | The batch sizes of the launch. |
| `usage_log`, `trace_log` | string or null | The absolute paths that `ABISS_USAGE_LOG` and `ABISS_TRACE_LOG` named, or null. |
| `sampling_overrides`, `system_sampling_overrides` | string or null | The sampling files of the council and of the tested systems, as absolute paths. |
| `run_config` | object | The protocol and machine files with their hashes, and every resolved option, as in the generation. |
| `system_api` | object | Only for systems behind an API: `api_key_env`, `timeout_seconds`, `max_retries` and `max_concurrency`. |

A resume warns when `git`, `library_versions` or `sqlite_version` differ from the previous attempt. Both attempts stay in the record, so a reader can see that the conversations come from two versions.

### Metrics

The evaluators in [evaluators/](../evaluators) set the four metric fields of every conversation after the last turn. The analysis ([analysis/results/metrics.py](../analysis/results/metrics.py)) reads each metric per category use, as the share of true among the values that are not null. It reads Recognition and Classification in Predicted mode only. A null value means that the metric does not apply to the conversation.

| Metric | Evaluator class | Field | true | false | null |
| --- | --- | --- | --- | --- | --- |
| Recognition | `Recognition`, [evaluators/recognition.py](../evaluators/recognition.py) | `recognition` | Predicted mode: the predicted category has the kind of the question's category (answerable, ambiguous or unanswerable) | Predicted mode: the kinds differ, or the system declined to classify the question (no predicted category) | every other category use |
| Classification | `Classification`, [evaluators/classification.py](../evaluators/classification.py) | `classification` | Predicted mode: the predicted category is the question's category (same name and subname) | Predicted mode: another category, or no predicted category because the system declined to classify the question | every other category use |
| EX | `ExecutionAccuracy`, [evaluators/execution_accuracy.py](../evaluators/execution_accuracy.py) | `solved` | the predicted SQL's result matches the reference's under the EX comparator (`ex_status` is `match`) | an answerable or ambiguous question without SQL (feedback or a failed turn), SQL for a question without a reference, a mismatch, or a comparison without a result | an unanswerable question that received no SQL |
| FB | `Feedback`, [evaluators/feedback.py](../evaluators/feedback.py) | `explained` | an unanswerable question with feedback that the graders judged explained: the Yes grades outnumber the No grades | feedback on an answerable or ambiguous question, an unanswerable question without feedback, or a graded feedback without a Yes majority (a tie counts as not explained) | an answerable or ambiguous question without feedback |

The graders of FB see the database schema, the question, the expected feedback and the system's feedback, but not the question's category. Every grade counts, also the grade of a grader that is the tested system's own model, which only carries the self-grading flag. `ExecutionAccuracy` also sets `ex_status`, `ex_seconds` and the three hedge fields. The hedge fields never change `solved`.

### Benchmark council-tracking file

The benchmark writes one council-tracking file next to each result file, with indentation 2, in the same call as the result files. It holds every turn of the simulated user and every grade of the feedback graders on that system's conversations (`BenchmarkTrackingReport` in [dataset_dataclasses/council_tracking.py](../dataset_dataclasses/council_tracking.py)).

```python
import json
from dataset_dataclasses.council_tracking import BenchmarkTrackingReport

with open("outputs/interaction/bird_qwen25_32b_council_tracking.json", encoding="utf-8") as f:
    tracking = BenchmarkTrackingReport.from_dict(json.load(f))
```

| Field | Type | Meaning |
| --- | --- | --- |
| `relevancy_votes` | array of turn records | One record per turn of the simulated user, fixed refusals included, by turn and then by conversation. Empty in the oracle condition. |
| `feedback_votes` | array of vote records | One [vote record](#votes-of-a-question) per graded feedback, by conversation. `question_index` is the conversation's index in the result file's `conversations`, `aggregate_result` is the verdict, and each vote is one grader's grade: true = Yes, the feedback explains why the question cannot be answered. Each vote carries the self-grading flag `is_tested_system`. |

The benchmark has no writer rule. Every council member counts in every label, answer and grade. The self-grading flag `is_tested_system` marks the labels and grades of the tested system's own model, so that its weight can be measured. Turns and grades with identical prompts within one call get copies of one record, so their tries and trace ids repeat.

#### Turns of the simulated user

A turn record (stored key `relevancy_votes`) holds the labels, the final label and the answer of one turn of the simulated user. Every council member labels the clarification question, the label with the most votes wins, and a tie gives Irrelevant. Under a Relevant or Technical final label, one member answers. It is the first of an order drawn from the question and the turn, or a later member after an answer that leaked in all its tries ([users/simulated_user.py](../users/simulated_user.py)).

| Field | Type | Meaning |
| --- | --- | --- |
| `question_index` | integer | The conversation's index in the result file's `conversations`. |
| `interaction_step` | integer | The turn's index in the conversation's `interactions`. |
| `per_model_labels` | array of `[model, label]` pairs | Every member's label. Empty for a fixed refusal. |
| `winning_label` | string | The turn's final label: `Relevant`, `Technical` or `Irrelevant`. A Technical vote without a reference line records `Irrelevant`. |
| `unanimous` | boolean | True when every member voted the same label. A fixed refusal, which has no votes, counts as unanimous. |
| `fixed_refusal` | boolean | True for a turn on an unanswerable question, which gets the style's fixed sentence without any council call. An Irrelevant council turn gets the same sentence but keeps this field false. |
| `label_records` | array of label records | Every member's label with its tries (see below). Empty for a fixed refusal. |
| `resolved_fragments` | array of strings | The reference lines of a Technical turn, built from the SQL nodes that the Technical voters selected. Empty for every other turn. |
| `technical_without_node` | boolean | True when the vote gave Technical but the selected nodes gave no reference line, so the turn became Irrelevant. |
| `answer_order` | array of strings | The council members in the turn's drawn order. Empty for a fixed refusal and an Irrelevant turn. |
| `answer_records` | array of answer records | The answer of every member that the turn asked, in drawn order. Empty for a fixed refusal and an Irrelevant turn. |
| `all_answers_leaked` | boolean | True when every asked member's answer leaked in all its tries, so the answer with the fewest problems was used. |
| `answer_model` | string or null | The member whose answer the turn used. Null for a fixed refusal and an Irrelevant turn. |

A label record (`UserLabelRecord`) holds one member's label for one turn:

| Field | Type | Meaning |
| --- | --- | --- |
| `model_name` | string | The council member. |
| `label` | string | `Relevant`, `Technical` or `Irrelevant`. |
| `node_ids` | array of integers | The SQL nodes of the reference that the member selected. Only the nodes of Technical voters form the turn's reference lines. |
| `tries` | array of try records | The [tries](#tries-of-a-council-answer) of the label. |
| `is_tested_system` | boolean or null | The self-grading flag: true when this member is the model of the tested system that asked the question. |

An answer record (`UserAnswerRecord`) holds one member's answer for one turn:

| Field | Type | Meaning |
| --- | --- | --- |
| `model_name` | string | The council member. |
| `answer` | string | The member's answer: its first try that passed every check, else its try with the fewest problems, the earliest on a tie. |
| `violations` | array of strings | The problems that the answer check found in `answer`. |
| `clean` | boolean | True when a try passed every check, so the turn asks no later member. |
| `tries` | array of try records | Every try, at most three. Each try with text holds the check's result under `checks.leak_check`. |

### Rolling checkpoint

The benchmark keeps one checkpoint, `intermediate_latest.json` in `--intermediate_results_folder`, with indentation 4 ([benchmarks/checkpoint.py](../benchmarks/checkpoint.py)). It replaces the file after each system's classification and each system's answers of a turn. It also replaces it after each chunk of the simulated user's work, each completed turn and the evaluation. A resume continues from the checkpoint's phase, and it asks no finished system again. A new run refuses a folder that already holds a checkpoint. A resume of a folder without a checkpoint starts the run from the beginning, with a warning. The run never deletes the folder, so the checkpoint stays after the result files are written.

| Field | Type | Meaning |
| --- | --- | --- |
| `format_version` | integer | `CHECKPOINT_FORMAT_VERSION` of [benchmarks/checkpoint.py](../benchmarks/checkpoint.py). A resume refuses another version. |
| `run_metadata` | object | The run's settings, as in the result file's `run_metadata` without `system_index`, `system_key` and `attempts`. |
| `phase` | string | How far the run got (see the table below). |
| `step` | integer or null | The turn of the phase. Null in the classification phases and in `evaluated`. |
| `next_user_chunk_start` | integer | In `during_user_step`, the first conversation of the simulated user's next chunk. 0 in the other phases. |
| `systems` | object | By system key `<index>:<agent_name>`: `results`, the system's `Results` record with `run_metadata` null, and `relevancy_votes`, its turn records so far. In the phase `evaluated`, also `feedback_votes`. During the classification, only the systems that have classified. |
| `user_council_state` | object or null | In `during_user_step`, the simulated user's resumable state (see below). Null in the other phases. |
| `attempts` | array of objects | The attempt record of every launch, oldest first. |
| `systems_done` | integer or null | In `during_classification` and `during_system_step`, how many systems, in their order, finished the phase's work. Null in the other phases. |

| `phase` | State of the run |
| --- | --- |
| `during_classification` | The first `systems_done` systems have classified. |
| `after_classification` | Every system has classified. |
| `during_system_step` | The first `systems_done` systems have answered the turn. |
| `after_system_step` | Every system has answered the turn, and the simulated user has not started. |
| `during_user_step` | The simulated user has finished the chunks before `next_user_chunk_start`. |
| `after_step` | The turn is complete. |
| `evaluated` | Every evaluator has scored every system. A resume in this phase only writes the result files again. |

The simulated user's state (`UserCouncilState` in [users/simulated_user.py](../users/simulated_user.py)) has two parts, the labelling and the answering:

| Field | Type | Meaning |
| --- | --- | --- |
| `stage` | string | `labelling` during the labelling, `answering` during the answering, `done` at the end. |
| `model_index` | integer | The position, in the part's order of members, of the member whose chunks are in progress. |
| `next_chunk_start` | integer | The first pending conversation of the member's next chunk. |
| `pending_count` | integer | The conversations of the turn that need the council. A conversation on an unanswerable question gets its fixed sentence without the council. |
| `model_names` | array of strings | The council members. |
| `label_records` | array of arrays | Per pending conversation and member, the [label record](#turns-of-the-simulated-user) or null. |
| `final_labels` | array of strings or nulls | Per pending conversation, the final label once the labelling is done. |
| `resolved_fragments` | array | Per pending conversation, the reference lines of a Technical turn, or null. |
| `answer_orders` | array of arrays of integers | Per pending conversation, the drawn order of the members by index. Empty for an Irrelevant turn. |
| `answer_records` | array of arrays | Per pending conversation and member, the [answer record](#turns-of-the-simulated-user) or null. |

## Records shared by both pipelines

### Tries of a council answer

Every council answer is sampled again after a model error, up to three tries (`MAX_TRIES` in [models/model.py](../models/model.py)), and an answer without a valid try stops the run. The tracking files keep every try of every council answer as a try record (`AnswerTryRecord`). Try records sit in the writer answers, the votes, the challenger attempts and the Stage 9 confirmations, and in the benchmark's labels, answers and grades.

| Field | Type | Meaning |
| --- | --- | --- |
| `retry_index` | integer | 0 for the first try, r for the r-th retry. Try r of sample i samples with the seed base + r·n + i, where n is the number of samples per prompt. |
| `status` | string | How the try fared: `accepted` (a valid answer that passes the caller's check), `rejected` (a valid answer that fails the caller's check, such as a leaking answer of the simulated user, sampled again but not a model error), `copy_failed` (the copy did not validate, a model error) or `empty` (the answer has an empty required text, a model error for the writers and the simulated user's answers). |
| `copy` | any JSON value or null | The validated answer as JSON: an object, or the bare value of a format whose root is not an object. It is the stated answer when that already fit the format, otherwise the copy. Null when the copy failed. |
| `free_answer` | string or null | The free answer. Null after a forced closure. |
| `forced_closure` | boolean | True when the free output ended inside its reasoning, which the adapter closed before the copy. |
| `tokens` | object or null | The try's [token counts](#token-counts), or null from an adapter that does not count them. |
| `trace_id` | string or null | The id of the try's line in the [trace log](#trace-log), or null when the run wrote no trace log. |
| `checks` | object | The caller's checks by name, each `{"passed": ..., "problems": [...]}`. The simulated user's answers hold `leak_check`. Empty when the caller checks nothing or the try has no text. |
| `answer_path` | string or null | `stated` (the stated answer fit the format, so no copy ran), `copied` or `copy_failed`. |

Retries stop at the first accepted try, so only the last try of an answer can be accepted.

### Token counts

The `tokens` object of a try record, an answer record and a trace line counts the tokens of one answer of the two-step call (`TokenCounts` in [models/model.py](../models/model.py)).

| Field | Type | Meaning |
| --- | --- | --- |
| `free_input_tokens` | integer | The prompt tokens of the free request. With n samples per prompt, every answer of the prompt repeats this count. |
| `free_cached_input_tokens` | integer or null | The prompt tokens that the engine read from its prefix cache, or null when it does not report them. |
| `free_output_tokens` | integer | The tokens of the free output, reasoning included. |
| `copy_input_tokens` | integer | The prompt tokens of the copy request: the free prompt, the free output and the suffix. 0 when no copy ran. |
| `copy_cached_input_tokens` | integer or null | The copy's prompt tokens read from the prefix cache, or null, also when no copy ran. |
| `copy_output_tokens` | integer | The tokens of the copy. 0 when no copy ran. |
| `free_reasoning_tokens` | integer or null | Only for models behind OpenAI's or Anthropic's API: the reasoning tokens within `free_output_tokens`, or null when the provider does not report them. |

## Logs of both pipelines

Both pipelines write two logs when the environment variables name their files: the usage log (`ABISS_USAGE_LOG`) and the trace log (`ABISS_TRACE_LOG`). Without the variable, the code writes nothing to that log. Each log is a JSON-lines file: one JSON object per line, appended. Several launches can append to one file, and the field `pid` of the usage log tells their lines apart. The attempt records of the manifest and of `run_metadata` name both files.

```python
import json

with open("outputs/logs/usage.jsonl", encoding="utf-8") as f:
    usage = [json.loads(line) for line in f]
```

### Usage log

The usage log keeps one line per model load, engine sleep, wake-up, connection to an API, call of a batch and resolved set of sampling values. It ends each attempt with one end line ([utils/run_records.py](../utils/run_records.py) and the model backends in [models/](../models)). Every line holds `time`, the UTC time stamp in ISO 8601 with milliseconds, `pid`, the process id, and `event`, the kind of the line.

| `event` | Written | Other fields |
| --- | --- | --- |
| `sampling_defaults` | when a model's sampling values are resolved, before any model loads | `model`, `source` (the path of its `generation_config.json`, null without one, or for a provider's model `provider defaults` with or without `and overrides file`), `file_values` (the values of that file), `overrides` (its entry in the sampling file) and `resolved` (the free-step values with `max_tokens` and, except for a provider's model, `seed`) |
| `load` | when a vLLM engine starts | `model`, `stage`, `elapsed_s`, `max_model_len`, `sampling_kwargs`, `copy_max_tokens`, `reasoning_markers`, `end_of_turn_ids`, `newline_ids`, `model_kwargs` (the engine settings) and `sleep_level` |
| `sleep`, `wake` | when an engine with a sleep level sleeps or wakes | `model`, `stage`, `sleep_level` and `elapsed_s` |
| `connect` | when a model behind an API is initialized | `backend`, `model`, `stage`, `base_url` and `sampling_kwargs`, with `copy_max_tokens` for `openai_compatible`, or `sdk`, `api_version`, `reasoning` and `reasoning_effort` for `openai` and `anthropic` |
| `generate` | once per call of a batch (see below) | the call's counts |
| `end` | when an attempt ends | `outcome` (`finished` or `stopped`), `error_type`, `error` (the message, cut to 2,000 characters), and `stage`, the tag of the call that failed for an error that names one |

The field `stage` holds the tag of the pipeline step that made the call, not a validation stage number. The tags are:

| Pipeline | Tags |
| --- | --- |
| generation | `question_generation` (Phase 1), `sql_generation` (Phase 2), `category_conformance`, `gt_satisfaction`, `evidence_necessity`, `information_sufficiency`, `unsolvability_verification_challenger` (the challengers' SQL of Stage 7), `unsolvability_verification` (the judges of Stage 7), `feedback_quality_check`, `category_consistency`, `category_consistency_confirmation` (the swapped second answers of Stage 9), `style_conformance` |
| benchmark | `system_classification`, `system_response`, `user_label`, `user_answer`, `feedback_grading` |

A `generate` line covers one call of a batch. A model on vLLM writes two lines per call, `call` `free` and `call` `copy`. A model behind a chat-completions server (`backend` `openai_compatible`) also writes a `free` and a `copy` line. A model behind OpenAI's or Anthropic's API writes one line with `call` `structured`, because it answers in one request.

| Field | Backends | Meaning |
| --- | --- | --- |
| `call` | all | `free`, `copy` or `structured`. |
| `backend` | API only | `openai_compatible`, `openai` or `anthropic`. |
| `model`, `stage` | all | The model and the call's tag. |
| `retry_index` | all | 0 for first tries, r for the r-th retry. |
| `sample_index` | vLLM | The sample that a retry draws, or null for a call that draws every sample of each prompt. |
| `requests` | all | The requests of the call. A `copy` line counts only the copies that ran. |
| `input_tokens`, `output_tokens` | all | The summed prompt and output tokens. |
| `max_input_tokens`, `cached_input_tokens` | vLLM | The longest request of the call, and the prompt tokens read from the prefix cache, or null. |
| `output_lengths` | all | The output length of every request. |
| `finish_reasons` | all | The count of each finish reason. |
| `max_tokens` | all | The budget of the free step, or the copy allowance in a `copy` line. |
| `samples_per_prompt`, `seed` | vLLM, `free` line | The samples per prompt and the seed of the call. |
| `forced_closures` | `free` and `structured` lines | The outputs that ended inside their reasoning. |
| `early_closures` | vLLM, `free` line | The forced closures of outputs that ended before their budget. |
| `failed_copies`, `stated_answers` | `copy` lines | The copies that did not validate, and the answers whose stated answer fit the format, so that no copy ran. |
| `stated_left_out_nulls` | vLLM, `copy` line | The stated answers that left out a field that allows only null. |
| `reasoning_tokens`, `failed_answers`, `stated_answers`, `unreasoned_answers` | `structured` line | The reported reasoning tokens (or null), the answers without a valid answer (a refusal, a cut answer or JSON that does not fit the format), the valid answers, and the answers without reasoning. |
| `elapsed_s` | all | The call's wall time in seconds. |
| `request_seconds` | API only | The summed time of the requests, which overlap. |

Each entry point writes the `end` line from a block that starts after its first checks. In the generation the block starts after the database root and the API settings are read. In the benchmark it starts after the questions and the reference SQL are checked. An attempt that stops before that block, for example on an option that the parser refuses, writes no `end` line. An operator's interrupt counts as a stop.

### Trace log

The trace log keeps one line for every answer of every model call, retries included. A line holds the free output, the free answer and the copy as the model wrote it, also when the copy failed. On vLLM the free output is whole, reasoning included. The prompt is not written, only a hash of it. The records of the tracking files, the checkpoints and the result files keep only the free answer and the parsed copy. They point to their line by `trace_id`. A full run may write several gigabytes.

| Field | Type | Meaning |
| --- | --- | --- |
| `trace_id` | string | A random 32-character hex id, which the records name. |
| `time` | string | The UTC time stamp of the batch's write, the same for every line of one batch. |
| `stage` | string or null | The call's tag (see the [usage log](#usage-log)). |
| `model` | string | The model. |
| `retry_index` | integer | 0 for a first try, r for the r-th retry. |
| `sample_index` | integer | The answer's sample within its prompt. |
| `seed` | integer or null | The seed that drew the answer. Null for OpenAI's and Anthropic's APIs, which take no seed. |
| `prompt_index` | integer | The prompt's place in this call. A retry call holds only the retried prompts, so `prompt_sha256` is what joins a line to its prompt. |
| `prompt_sha256` | string | On vLLM, the SHA-256 of the prompt's token ids, written in decimal and joined by commas. Behind an API, the SHA-256 of the request's messages as JSON with sorted keys. |
| `free_output` | string or null | On vLLM, the whole free output decoded with its special tokens, so that the reasoning and its markers stay visible. Behind an API, the visible output. |
| `free_answer` | string or null | The free answer. Null after a forced closure. |
| `forced_closure` | boolean | True when the free output ended inside its reasoning. |
| `free_finish_reason` | string or null | How the free step ended, such as `stop` or `length`. |
| `copy_text` | string or null | The copy as the engine wrote it, also when it failed. Null when no copy ran. |
| `copy_status` | string | `stated`, `copied`, `copy_failed`, or on vLLM `not_run` when the run stopped before the copy. |
| `copy_finish_reason` | string or null | How the copy ended, or null when no copy ran. |
| `tokens` | object or null | The answer's [token counts](#token-counts). Null when the run stopped before the answer's copy. |

The lines of the API backends also hold `backend`, `free_reasoning`, `free_refusal` and `response_ids`. They are the reasoning text or summary that the server returns, the refusal text, and the ids of the server's responses. The lines of OpenAI's and Anthropic's APIs further hold `provider_stop_reason`, `provider_stop_details` and `reasoned`, which is true when the answer shows reasoning. A model behind OpenAI's or Anthropic's API keeps its reasoning hidden, so `free_output` holds only the visible JSON answer.

The log only grows. When an attempt stops before its checkpoint, its lines stay in the log, but no record points to them. When a chunk stops before its copies, the vLLM backend still writes the chunk's free outputs, with `copy_status` `not_run` for the answers without a stated answer.

### Following a record to its trace line

These records carry a `trace_id`:

- every try record (`tries`, `confirmation_tries`) of both council-tracking files and of the generation checkpoints
- `response_record.trace_id` of every system response in a result file
- `classification_record.trace_id` of every conversation in a result file

The trace log can be large, so read it line by line and keep only the lines that you need:

```python
import json

wanted = {t.trace_id for answer in report.generation_answers for t in answer.tries if t.trace_id}
lines = {}
with open("outputs/logs/trace.jsonl", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        if record["trace_id"] in wanted:
            lines[record["trace_id"]] = record
```
