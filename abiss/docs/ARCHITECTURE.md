# Architecture

This document maps the code: what each folder and module does, how the two entry points use them, and the table of the validation stages. [CONCEPTS.md](CONCEPTS.md) explains the terms, and [OUTPUTS.md](OUTPUTS.md) documents the files that a run writes.

## Top-level layout

| Path | Contents |
| --- | --- |
| [do_question_generation.py](../do_question_generation.py) | the entry point of the generation |
| [do_interaction.py](../do_interaction.py) | the entry point of the benchmark |
| [categories/](../categories) | the taxonomy: one class per category, and the registry `get_all_categories()` |
| [generators/](../generators) | the generation pipeline: the `Generator`, its prompts, its checkpoints and the difficulty of a reference |
| [validators/](../validators) | the placeholder check and the ten validation stages, with their prompts |
| [agents/](../agents) | the tested systems: the interface, the built-in `SystemLLM`, its prompts, and the plug-in loader |
| [users/](../users) | the simulated user: labelling, answering, the draw of the answering member and the leak check |
| [benchmarks/](../benchmarks) | the benchmark runner, its checkpoint and the loading of the questions |
| [evaluators/](../evaluators) | the metrics: Recognition, Classification, EX and FB |
| [dataset_dataclasses/](../dataset_dataclasses) | the records: questions, conversations and the tracking files |
| [db_datasets/](../db_datasets) | SQLite access, schema prompts, column descriptions and the EX comparator |
| [models/](../models) | the model backends: vLLM, a chat-completions server, OpenAI's and Anthropic's APIs |
| [utils/](../utils) | per-model settings, the protocol and machine files, balancing, run records and prompt helpers |
| [analysis/](../analysis) | the tables of the paper ([ANALYSIS.md](ANALYSIS.md)) |
| [configs/](../configs) | the protocol files of the paper's runs, a machine-file template and the sampling values ([configs/README.md](../configs/README.md)) |
| [scripts/](../scripts) | the launchers of the paper's runs ([REPRODUCIBILITY.md](REPRODUCIBILITY.md)) |
| [examples/](../examples) | an example plug-in system ([guides/ADD_SYSTEM.md](guides/ADD_SYSTEM.md)) |
| [annotation_tool/](../annotation_tool) | the human annotation tool ([annotation_tool/README.md](../annotation_tool/README.md)) |
| [tests/](../tests) | the CPU tests, the contract tests and the opt-in GPU suite ([TESTING.md](TESTING.md)) |
| `requirements.txt`, `requirements-gpu.txt`, `requirements-api.txt` | the Python packages: the code and the CPU tests, vLLM, and the optional providers' SDKs |

## How the generation runs

`do_question_generation.py` reads the protocol and machine files and the command line ([utils/run_config.py](../utils/run_config.py)), builds the council models and the database, and calls `Generator.run`. The generator writes a checkpoint after each step into the intermediate folder, so a stopped run resumes after its last finished step.

```mermaid
flowchart TD
    E["do_question_generation.py<br/>options, protocol and machine files"] --> G["Generator.run<br/>generators/generator.py"]
    G --> P1["Phase 1: each writer model writes candidates per recipe<br/>generators/prompts/generator_prompt.py"]
    P1 --> P2["Phase 2: the same writer writes the references<br/>generators/prompts/sql_prompt.py"]
    P2 --> V["validation_steps: placeholder check, Stages 1 to 10<br/>validators/"]
    V --> O1[question file]
    V --> O2[council-tracking file]
    G -.-> C["checkpoints and generation_manifest.json<br/>intermediate folder"]
```

[generators/generator.py](../generators/generator.py) holds the whole pipeline. It gives each question its `question_id` and `ambiguity_group_id` (`answer_hash`), sets the difficulty measured from each reference with `classify_sql_difficulty` ([generators/sql_difficulty.py](../generators/sql_difficulty.py)), applies each validation step to the question kinds that it checks, and removes the other meaning of an ambiguous question that lost one. It also builds the run settings that a resume must match (`run_settings`). [generators/checkpoint.py](../generators/checkpoint.py) writes the checkpoints and the run manifest and refuses a resume with other settings.

## How the benchmark runs

`do_interaction.py` loads and balances the questions ([benchmarks/run_setup.py](../benchmarks/run_setup.py), [utils/balancing.py](../utils/balancing.py)), builds the tested systems, the simulated user and the evaluators, and runs the `Benchmark` of [benchmarks/benchmark.py](../benchmarks/benchmark.py). The benchmark replaces one rolling checkpoint after every part of a run ([OUTPUTS.md](OUTPUTS.md#rolling-checkpoint) lists the parts), so a stopped run resumes where it stopped.

```mermaid
flowchart TD
    E["do_interaction.py<br/>options, protocol and machine files"] --> L["load and balance the questions<br/>benchmarks/run_setup.py, utils/balancing.py"]
    L --> K["classification step of each system<br/>for the Predicted category use"]
    K --> T["turns: each system acts once per conversation<br/>agents/"]
    T --> U["simulated user labels and answers<br/>users/"]
    U --> T
    T --> X["evaluators: Recognition, Classification, EX, FB<br/>evaluators/"]
    X --> R1[result file per system]
    X --> R2[council-tracking file per system]
    R1 --> A["analysis/results: tables"]
    T -.-> C["intermediate_latest.json<br/>intermediate folder"]
```

## Generation

### Taxonomy

- [categories/category.py](../categories/category.py): the category interface, `Category`
- [categories/__init__.py](../categories/__init__.py): the registry, `get_all_categories()`, and the lookup of a category by its class name or by its name and subname
- one file per category in [categories/](../categories)

### Generation pipeline

- [generators/generator.py](../generators/generator.py): the `Generator`, described above
- [generators/checkpoint.py](../generators/checkpoint.py): the checkpoints, the run manifest (`generation_manifest.json`) and the check of a resume
- [generators/sql_difficulty.py](../generators/sql_difficulty.py): `classify_sql_difficulty`, the difficulty that a reference shows by the criteria of the writer's prompt
- [generators/prompts/generator_prompt.py](../generators/prompts/generator_prompt.py): the Phase 1 prompt
- [generators/prompts/sql_prompt.py](../generators/prompts/sql_prompt.py): the SQL prompt, which Phase 2 and the challengers of Stages 5 to 7 share

### Validation

The validation steps live in [validators/](../validators). A placeholder check runs first, and then the ten stages. The `Generator`'s list `validation_steps`, built in its constructor ([generators/generator.py](../generators/generator.py)), holds their order and the question types that each step checks, and each class sets its `stage_name`. The table below follows that list. It gives each step's names in the code and in the files, and the records that the step fills in its stage record ([OUTPUTS.md](OUTPUTS.md#stage-records)). The column `stage_name` names the step's entry in the `stages` list of the generation's tracking file. The checkpoint label, always `after_<stage_name>`, names the file `intermediate_<label>.json` in the intermediate folder, which holds the questions after the step. Every step can also hold events of kind `group_partner_removed`.

| Stage | Name in the paper | Class and file | `stage_name` | Questions checked | Records filled | Event kinds |
| --- | --- | --- | --- | --- | --- | --- |
| before 1 | placeholder check | `PlaceholderCheck`, [validators/placeholder_check.py](../validators/placeholder_check.py) | `placeholder_check` | all | `events` | `placeholder_text` |
| 1 | Duplicate removal | `DuplicateRemoval`, [validators/duplicate_removal.py](../validators/duplicate_removal.py) | `duplicate_removal` | all | `events` | `duplicate` |
| 2 | SQL executability | `SQLExecutability`, [validators/sql_executability.py](../validators/sql_executability.py) | `sql_executability` | ambiguous, then answerable | `events` | `reference_sql_failed`, `interpretations_not_distinct` |
| 3 | Category conformance | `CategoryConformance`, [validators/category_conformance.py](../validators/category_conformance.py) | `category_conformance` | all | `question_votes` | none |
| 4 | Ground truth satisfaction | `GTSatisfaction`, [validators/gt_satisfaction.py](../validators/gt_satisfaction.py) | `gt_satisfaction` | ambiguous, then answerable | `question_votes` | none |
| 5 | Evidence necessity | `EvidenceNecessity`, [validators/evidence_necessity.py](../validators/evidence_necessity.py) | `evidence_necessity` | answerable questions with evidence | `question_votes`, `events`, `challenger_attempts` | `reference_reached_without_evidence` |
| 6 | Information sufficiency | `InformationSufficiency`, [validators/information_sufficiency.py](../validators/information_sufficiency.py) | `information_sufficiency` | ambiguous, then answerable | `question_votes`, `events`, `challenger_attempts` | `reference_not_reached` |
| 7 | Unsolvability verification | `UnsolvabilityVerification`, [validators/unsolvability_verification.py](../validators/unsolvability_verification.py) | `unsolvability_verification` | unanswerable | `question_votes`, `attempt_judgments`, `challenger_attempts` | none |
| 8 | Feedback quality | `FeedbackQualityCheck`, [validators/feedback_quality_check.py](../validators/feedback_quality_check.py) | `feedback_quality_check` | unanswerable | `question_votes` | none |
| 9 | Category consistency | `CategoryConsistency`, [validators/category_consistency.py](../validators/category_consistency.py) | `category_consistency` | ambiguous, then unanswerable | `question_votes` | none |
| 10 | Style conformance | `StyleConformance`, [validators/style_conformance.py](../validators/style_conformance.py) | `style_conformance` | all | `question_votes` | none |

What each stage checks:

- Stage 1 removes a repeated question within one database, and across the databases of a run for a category whose questions do not depend on their database (Improper Question). It keeps the first copy, in the order of `--model_names`.
- Stage 2 executes each reference. It removes a reference that reads the current date or time, fails, does not finish within the time limit, or returns no rows or only NULL values. It also removes a reference that returns more than 25 columns, averages or sums a column whose values are words, or returns rows that its SQL does not fix: a LIMIT through tied rows, or rows that depend on the scan order. Last, it removes an ambiguous pair whose two references EX cannot tell apart.
- Stage 3 asks the council whether the question fits its category. The two meanings of an ambiguous question are judged together, in one prompt that shows both.
- Stage 4 asks the council whether the reference answers the question.
- Stage 5 removes an answerable question with evidence when a counted challenger reaches its reference without the evidence.
- Stage 6 keeps a question only when a counted challenger reaches each reference with the withheld information: the evidence and, for a meaning, its hidden knowledge.
- Stage 7 removes an unanswerable question when its judges accept a counted challenger's query as an answer.
- Stage 8 asks the council whether the feedback explains why the question cannot be answered.
- Stage 9 compares the question with each competing category of its kind. A judge's vote for the competitor counts only when it repeats with the two categories shown in the other order. A competitor is skipped when its questions never take the question's shape (evidence, hidden knowledge, reference SQL, pair).
- Stage 10 asks the council whether the question text has its requested style. The two meanings of an ambiguous question share one verdict.

A step records each removal as an event with its reason in `detail`. After every step, the generator also removes the other meaning of each ambiguous question that lost one meaning in that step, with an event of kind `group_partner_removed`. A stage without events of its own records its decisions in `question_votes`. [OUTPUTS.md](OUTPUTS.md) explains these records, and how to count the removals of each stage.

Shared validation code:

- [validators/validator.py](../validators/validator.py): the stage interface and the writer rule
- [validators/council.py](../validators/council.py): council votes, with up to three tries per judge and a stop when a judge gives no valid answer
- [validators/challenger_sql.py](../validators/challenger_sql.py): the challengers' SQL of Stages 5, 6 and 7
- [validators/ambiguity_groups.py](../validators/ambiguity_groups.py): keeps or removes the two meanings of an ambiguous question together
- [validators/prompts/](../validators/prompts): the judges' prompts. The SQL judges of Stages 4 and 7 share [validators/prompts/sql_judge_prompt.py](../validators/prompts/sql_judge_prompt.py). The judges of Stages 3, 4, 7 and 9 see a query's result through one preview ([validators/prompts/result_preview.py](../validators/prompts/result_preview.py)): its row count, its column names, its first five rows and the sizes of the tables that it reads.

## Benchmark

### Tested systems

- [agents/system.py](../agents/system.py): the interface of a tested system, `System`
- [agents/system_llm.py](../agents/system_llm.py): `SystemLLM`, the system of the paper, which builds the paper's prompts around one model
- [agents/prompts/system_category_prompt.py](../agents/prompts/system_category_prompt.py): the prompt of the classification step
- [agents/prompts/system_response_prompt.py](../agents/prompts/system_response_prompt.py): the prompt of each turn
- [agents/question_view.py](../agents/question_view.py): the gold-free view of a question and its conversation that every tested system receives
- [agents/plugin.py](../agents/plugin.py): loads a plug-in class (`--system_class`) and builds it
- [examples/single_turn_system.py](../examples/single_turn_system.py): an example plug-in

### Simulated user

- [users/simulated_user.py](../users/simulated_user.py): the simulated user, `SimulatedUser`: labelling and answering
- [users/council_schedule.py](../users/council_schedule.py): how the council members are loaded and asked: each member once per part (`run_model_major`), and each identical request once (`SharedRequests`). A member loads only for the parts in which it has work, and FB grades the feedback of every system in one call, so each grader loads once per run.
- [users/answer_draw.py](../users/answer_draw.py): the seeded order of the members that answer a turn
- [users/sql_ast.py](../users/sql_ast.py): the SQL fragments of a reference, written as text for the Technical answers
- [users/answer_check.py](../users/answer_check.py): the check that an answer reveals no SQL or schema names
- [users/prompts/](../users/prompts): the labelling and answering prompts, and the fixed refusal sentences ([users/prompts/fixed_refusals.py](../users/prompts/fixed_refusals.py))

### Runner and metrics

- [benchmarks/benchmark.py](../benchmarks/benchmark.py): the `Benchmark`, which runs the conversations in every category use and calls the evaluators
- [benchmarks/checkpoint.py](../benchmarks/checkpoint.py): the rolling checkpoint (`intermediate_latest.json`) and the rules of a resume
- [benchmarks/run_setup.py](../benchmarks/run_setup.py): the loading and merging of the question files, the database checks, the run's environment record, and the writing of the result and tracking files
- [benchmarks/response_check.py](../benchmarks/response_check.py): the check that each system response holds exactly one allowed action
- [evaluators/](../evaluators): one class per metric, `Recognition`, `Classification`, `ExecutionAccuracy` and `Feedback`, on the interface `Evaluator` ([evaluators/evaluator.py](../evaluators/evaluator.py)), and FB's grading prompt in [evaluators/prompts/](../evaluators/prompts)

## Shared code

### Records

- [dataset_dataclasses/question.py](../dataset_dataclasses/question.py): the question classes, the styles and difficulties, the strict loader of a question record (`question_from_dict`), the question kinds (`is_answerable`, `is_ambiguous`, `is_unanswerable`) and the ambiguity group of a meaning (`group_id_of`, `EXPECTED_GROUP_SIZE`)
- [dataset_dataclasses/benchmark.py](../dataset_dataclasses/benchmark.py): conversations, turns and the category uses
- [dataset_dataclasses/council_tracking.py](../dataset_dataclasses/council_tracking.py): the records of both tracking files, and `GenerationTrackingReport.load`, which reads a generation tracking file

### Databases

- [db_datasets/db_dataset.py](../db_datasets/db_dataset.py): `DBDataset`, the access to the databases of a dataset: schema prompts, read-only queries under a time limit, and the EX comparator with its time limits
- [db_datasets/sql_schema_prompts.py](../db_datasets/sql_schema_prompts.py): the schema prompt of a database and the read-only connection
- [db_datasets/column_descriptions.py](../db_datasets/column_descriptions.py): the column descriptions in BIRD's format ([guides/ADD_DATASET.md](guides/ADD_DATASET.md))
- [db_datasets/sql_clock.py](../db_datasets/sql_clock.py): `reads_the_clock`, the check that a query reads the current date or time

### Model backends

- [models/model.py](../models/model.py): the backend interface `Model`, the answer types and the retry rule of a council answer
- [models/model_vllm.py](../models/model_vllm.py): `ModelVLLM`, the local vLLM backend with the two-step decoding and the sleep levels
- [models/stated_answer.py](../models/stated_answer.py): the stated-answer rule, which every backend shares
- [models/api_backends.py](../models/api_backends.py): the backend choice and its options, for the tested systems (`--system_backend`) and the generation's council (`--council_backend`)
- [models/api_transport.py](../models/api_transport.py): what the API backends share: the server settings, the concurrency helper, the JSON schemas sent to a server and the generic backend's HTTP client
- [models/model_openai_compatible.py](../models/model_openai_compatible.py): the backend for a chat-completions server (`openai_compatible`)
- [models/model_provider_api.py](../models/model_provider_api.py): the backends for OpenAI's Responses API (`openai`) and Anthropic's Messages API (`anthropic`)

### Utilities

- [utils/model_configs.py](../utils/model_configs.py): per-model engine, sampling and reasoning settings, the budgets and the context length
- [utils/run_config.py](../utils/run_config.py): the protocol and machine files that both entry points read
- [utils/run_records.py](../utils/run_records.py): the environment record of a run (the code's git state, the library versions, the hardware, the hashes of a run's input files and model folders, and the warning when a resume runs in another environment), the usage log and the trace log, and the atomic file write
- [utils/balancing.py](../utils/balancing.py): the balanced draw of the benchmark's questions
- [utils/prompt_utils.py](../utils/prompt_utils.py): prompt helpers, the schema sections and the texts that several prompts share
- [utils/style_and_difficulty_utils.py](../utils/style_and_difficulty_utils.py): the definitions of the question styles and difficulties
- [utils/dataclass_utils.py](../utils/dataclass_utils.py): serialization helpers
