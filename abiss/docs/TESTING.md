# Testing

The tests have three parts. The CPU tests need no GPU and run in about 20 seconds. The contract tests, a subset of the CPU tests, check the rules that every category, prompt and model entry must follow. The opt-in GPU suite runs real models.

## CPU tests

Run `pytest` from the repository root. It runs every test of `tests/` that needs no GPU, and it never collects the GPU suite. `pytest annotation_tool/tests` runs the annotation tool's tests, which need Streamlit.

The CPU tests need the packages of `requirements.txt` and `pytest`, including `torch`, but not a working vLLM: where vLLM is not installed, the tests use a stub in its place. The tests of the provider backends send their requests through the SDKs of `requirements-api.txt` to a server on this machine, and they are skipped, with the reason, where an SDK is missing or too old. Two tests read real tokenizer files from the local Hugging Face cache. They are marked `model_files` and are skipped unless you pass `--model-files`. The grammar tests of the JSON formats need `xgrammar`, which comes with vLLM, and are skipped where it is not installed.

### The whole pipeline on the CPU

[tests/test_pipeline.py](../tests/test_pipeline.py) runs both entry points end to end. It builds a small SQLite database and runs `do_question_generation.py` with a council of three fake models over every category of the taxonomy. It then runs `do_interaction.py` with one fake tested system in every category use, and reads the result with [analysis/results/](../analysis/results). The fake models stand in for `ModelVLLM`, so the test exercises every validation stage, the simulated user, every evaluator and every record without a GPU. The checks of the outputs are in [tests/pipeline_checks.py](../tests/pipeline_checks.py), and the GPU suite runs the same checks on real models.

The test also shows the files that a run writes. pytest keeps the run folders of a test when you give it a base folder, which it empties at the start of every run:

```bash
mkdir -p outputs
pytest tests/test_pipeline.py --basetemp=outputs/demo
```

In `outputs/demo/pipeline0/`, the generation wrote the question file `questions.json`, its tracking file `questions_council_tracking.json`, and its checkpoints and manifest in `generation_run/`. The benchmark wrote the result file `system.json`, its tracking file `system_council_tracking.json`, and its checkpoint in `benchmark_run/`. The other files come from the tests of resumes, plug-ins and API backends. [OUTPUTS.md](OUTPUTS.md) explains each file.

## Contract tests

A change to the taxonomy, a prompt, a question style or difficulty, or a model's entries should be checked with:

```bash
pytest tests/contracts        # the rules that every category, prompt and model entry must follow
pytest tests/test_pipeline.py # every category of the registry through generation and the benchmark, with fake models
```

The contract tests read the live registry and the per-model tables, so they check your changes without any edit to the tests. Each failure names the category, table or model, and what to fix. A category added to `get_all_categories()` is included in both runs without any change to the tests. The pipeline test expects every category to keep at least one question when the council accepts everything, so a category whose output, questions or prompts break a stage fails there. After a new model, also run the GPU suite with that model.

## Where each behaviour is tested

Every behaviour has one test file. The end-to-end run is in [tests/test_pipeline.py](../tests/test_pipeline.py), the rules that every category, prompt and model entry must follow are in [tests/contracts/](../tests/contracts), and the shared fakes and builders are in [tests/helpers/](../tests/helpers).

| Part | Behaviour | Test file |
| --- | --- | --- |
| Generation | what each generated question records, a writer's retry, a crashed generation's resume, the setup checks before any model loads | [test_gen_generation.py](../tests/test_gen_generation.py) |
| Generation | the order of the validation steps, which questions each one checks, the two meanings kept or removed together, the checkpoints and resumes | [test_gen_pipeline.py](../tests/test_gen_pipeline.py) |
| Generation | the steps without a model: the placeholder check, duplicate removal, every rule of Stage 2, and a query's measured difficulty | [test_val_rules.py](../tests/test_val_rules.py) |
| Generation | the council stages that judge a question: Stages 3, 4, 8, 9 and 10 | [test_val_council.py](../tests/test_val_council.py) |
| Generation | the council stages that write SQL: Stages 5, 6 and 7 | [test_val_challengers.py](../tests/test_val_challengers.py) |
| Generation | the query result that the judges see | [test_val_result_preview.py](../tests/test_val_result_preview.py) |
| Generation | the sample rows of the schema prompts (`--schema_rows`) | [test_schema_rows.py](../tests/test_schema_rows.py) |
| Both | the writer rule of the generation and the self-grading flag of the benchmark | [test_recusal.py](../tests/test_recusal.py) |
| Benchmark | the entry point's options, the category uses and the floor and oracle conditions | [test_bench_entry_point.py](../tests/test_bench_entry_point.py) |
| Benchmark | the checks around a run: clock references, databases and references, system names, output files | [test_bench_run_setup.py](../tests/test_bench_run_setup.py) |
| Benchmark | the balanced draw and its refusals | [test_bench_balancing.py](../tests/test_bench_balancing.py) |
| Benchmark | the rolling checkpoint and every resume | [test_bench_resume.py](../tests/test_bench_resume.py) |
| Benchmark | the tested systems' classification step | [test_system_classification.py](../tests/test_system_classification.py) |
| Benchmark | the tested systems' answers and what each category use shows them | [test_system_response.py](../tests/test_system_response.py) |
| Benchmark | plug-in systems and their gold-free view | [test_plugin_systems.py](../tests/test_plugin_systems.py) |
| Benchmark | the simulated user's labelling, answering, answer draw and model loads | [test_sim_user_council.py](../tests/test_sim_user_council.py) |
| Benchmark | the simulated user's prompts | [test_user_prompts.py](../tests/test_user_prompts.py) |
| Benchmark | the leak check of the simulated user's answers | [test_sim_answer_check.py](../tests/test_sim_answer_check.py) |
| Benchmark | the SQL nodes and reference lines of a reference | [test_sql_ast.py](../tests/test_sql_ast.py) |
| Benchmark | the metrics: EX, FB, Recognition and Classification | [test_evaluators.py](../tests/test_evaluators.py) |
| Shared | question records and their loader | [test_question_records.py](../tests/test_question_records.py) |
| Shared | single categories and the category lookup | [test_categories.py](../tests/test_categories.py) |
| Shared | database access: read-only queries under a time limit, the cache, the read-only open, the schema prompt | [test_db_execution.py](../tests/test_db_execution.py) |
| Shared | the EX comparator | [test_db_comparison.py](../tests/test_db_comparison.py) |
| Shared | column descriptions, in the schema prompts and in the simulated user's reference lines | [test_column_descriptions.py](../tests/test_column_descriptions.py) |
| Shared | the model base class: retries of council calls and the end of the usage log | [test_model_base.py](../tests/test_model_base.py) |
| Shared | the vLLM adapter: the two-step call, the retry seeds, the usage and trace logs | [test_models_vllm.py](../tests/test_models_vllm.py) |
| Shared | the stated-answer rule | [test_stated_answer.py](../tests/test_stated_answer.py) |
| Shared | the JSON escapes that each response format lets the copy write | [test_copy_schemas.py](../tests/test_copy_schemas.py) |
| Shared | each model's engine settings and sampling values | [test_model_configs.py](../tests/test_model_configs.py) |
| Shared | the chat-completions backend | [test_openai_compatible.py](../tests/test_openai_compatible.py) |
| Shared | the OpenAI and Anthropic backends | [test_provider_api.py](../tests/test_provider_api.py) |
| Shared | the protocol and machine files and the launchers | [test_run_config.py](../tests/test_run_config.py) |
| Shared | the structure of every prompt and the byte pins of the paper's prompts | [test_prompt_structure.py](../tests/test_prompt_structure.py) |
| Analysis | which result files share a table, and how the tables count and average | [test_analysis.py](../tests/test_analysis.py) |
| Analysis | the paired bootstrap and the bold marks | [test_intervals.py](../tests/test_intervals.py) |
| Analysis | the controls of the feedback grading | [test_feedback_negative_control.py](../tests/test_feedback_negative_control.py) |

## GPU suite

[tests/gpu/](../tests/gpu) checks real models on a GPU. It is opt-in: `pytest tests/gpu` without `--gpu` skips every test with a message. Run it in its own `pytest` call, not together with the CPU tests, and choose the GPUs with `CUDA_VISIBLE_DEVICES`. Every model must be a key of `MODEL_ENGINE_SETTINGS` in [utils/model_configs.py](../utils/model_configs.py) and have sampling values: its `generation_config.json`, or an entry in a sampling overrides file.

```bash
CUDA_VISIBLE_DEVICES=0,1 pytest tests/gpu --gpu \
  --council /models/gpt-oss-120b,/models/Qwen3.5-122B-A10B-FP8,/models/NVIDIA-Nemotron-3-Super-120B-A12B-FP8 \
  --systems /models/Qwen2.5-7B-Instruct \
  --db-root datasets/bird_dev/dev_databases --db-name bird_dev --db-id california_schools \
  --tensor-parallel-size 2 --engine-overrides engine_overrides.json --gpu-out outputs/gpu_smoke
```

The suite has two parts:

- [tests/gpu/test_models.py](../tests/gpu/test_models.py) loads each council model and tested system once. It checks that the model reads its end-of-turn and newline tokens, and that a short JSON request gets a valid answer within three tries. It checks that a free answer cut by a tiny budget is copied and never read as the answer, and that a retry samples with the next seed. It also checks that a request longer than the context is refused before it is sent, and that every answer points to its line in the trace log.
- [tests/gpu/test_runs.py](../tests/gpu/test_runs.py) runs a tiny generation (one database, one sample, one style, one difficulty) and a tiny benchmark in all four category uses, on every question of the generation, or on the questions of `--questions` balanced with two questions per category. It checks their outputs with the same checks as the CPU pipeline test, and that every record points to a trace line.

Before any model loads, the suite checks that it can run (vLLM, a GPU for each tensor-parallel rank, the models, the option files and the database) and stops with one message that lists every problem. The lists of models are comma-separated. Without `--systems` the benchmark is skipped, and without `--db-root` both runs are skipped. The suite keeps the logs and run folders in `--gpu-out` (a new folder), or in a pytest temporary folder.

### Engine overrides

`--gpu-memory-utilization` sets the GPU memory share of every model. `--engine-overrides` names a file of engine settings for this machine, which the suite passes to both entry points as their `--engine_overrides` ([REPRODUCIBILITY.md](REPRODUCIBILITY.md#engine-settings-of-your-machine) explains the file), for example:

```json
{
  "Qwen3.5-122B-A10B-FP8": {"gpu_memory_utilization": 0.97, "max_num_seqs": 32},
  "NVIDIA-Nemotron-3-Super-120B-A12B-FP8": {"max_num_seqs": 32}
}
```

Each run folder of the suite keeps a copy of the overrides in `engine_overrides.json`, and each run's manifest records the engine settings that every model received.
