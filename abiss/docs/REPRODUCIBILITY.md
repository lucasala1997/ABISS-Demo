# Reproducibility

This document explains how to run the paper's generation and benchmark again, which settings and constants decide the results, what each run records about itself, and when a run of your own can share a table with the paper's runs. The protocol and machine files are documented in [configs/README.md](../configs/README.md), and the files that a run writes in [OUTPUTS.md](OUTPUTS.md).

## The paper's setup

The paper's runs used Python 3.11.10 and the package versions that `requirements.txt` and `requirements-gpu.txt` pin, on two H200 NVL GPUs (141 GB each) with tensor parallelism 2. The council has three models: `gpt-oss-120b`, `Qwen3.5-122B-A10B-FP8` and `NVIDIA-Nemotron-3-Super-120B-A12B-FP8`. The benchmark tests ten systems: the three council models, `Qwen2.5-32B-Instruct`, `Qwen2.5-Coder-32B-Instruct`, `gemma-3-27b-it`, `Mistral-Small-3.2-24B-Instruct-2506`, `Qwen2.5-7B-Instruct`, the held-out `Qwen3.8-Flash-Next-FP8`, and `claude-haiku-5-5` (Anthropic's Claude Haiku 5.5) behind its provider's API. The table gives the Hugging Face repository and the revision of each model that the paper's runs used. A run records a model folder's commit in its manifest only when the folder tells it (`hub_commits`, see [OUTPUTS.md](OUTPUTS.md)), so the table holds the revision of every model.

| Model | Role in the paper's runs | Repository | Revision |
| --- | --- | --- | --- |
| `gpt-oss-120b` | council, tested system | `openai/gpt-oss-120b` | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` |
| `Qwen3.5-122B-A10B-FP8` | council, tested system | `Qwen/Qwen3.5-122B-A10B-FP8` | `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` |
| `NVIDIA-Nemotron-3-Super-120B-A12B-FP8` | council, tested system | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` | `7d7e5797b8a3c7abbab54033b6004e93e8b6bc91` |
| `Qwen2.5-32B-Instruct` | tested system | `Qwen/Qwen2.5-32B-Instruct` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` |
| `Qwen2.5-Coder-32B-Instruct` | tested system | `Qwen/Qwen2.5-Coder-32B-Instruct` | `381fc969f78efac66bc87ff7ddeadb7e73c218a7` |
| `gemma-3-27b-it` | tested system | `google/gemma-3-27b-it` | `005ad3404e59d6023443cb575daa05336842228a` |
| `Mistral-Small-3.2-24B-Instruct-2506` | tested system | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | `95a6d26c4bfb886c58daf9d3f7332c857cb27b43` |
| `Qwen2.5-7B-Instruct` | tested system | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `Qwen3.8-Flash-Next-FP8` | held-out tested system | `Qwen/Qwen3.8-Flash-Next-FP8` | `236dfdf285828023ca3bcd3f37366c58a3469b13` |
| `claude-haiku-5-5` | tested system behind an API | Anthropic's API | none: the provider serves the model id |

Download a model at its revision into a folder that carries the model's name, because the engine and sampling settings find a model by its folder name ([guides/ADD_MODEL.md](guides/ADD_MODEL.md)):

```bash
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/Qwen2.5-7B-Instruct
```

`google/gemma-3-27b-it` is a gated repository: its download needs a Hugging Face account that has accepted the model's licence.

Claude Haiku 5.5 ran through the `anthropic` backend ([guides/API_BACKENDS.md](guides/API_BACKENDS.md)) at reasoning effort `high`, with the council and the questions of the other systems. Each part of the paper adds its flags to the same command: none for the main part, `--max_steps 0` for the floor, and `--oracle_knowledge --max_steps 1 --category_uses ground_truth` for the oracle, as [scripts/benchmark/run_full_benchmark.sh](../scripts/benchmark/run_full_benchmark.sh) sets them for the other systems.

```bash
export ANTHROPIC_API_KEY=...   # never on the command line
python do_interaction.py --config configs/paper/benchmark_bird.toml --machine my_machine.toml \
  --question_path <the generation's bird_dev questions> \
  --system_backend anthropic --api_key_env ANTHROPIC_API_KEY --api_reasoning_effort high \
  --system_models claude-haiku-5-5 --output_paths outputs/main_bird_dev_sys_claude-haiku-5-5.json
```

A request that the provider's safety classifier refuses counts as a failure: a refused response is a failed turn, and a refused classification ends that question's Predicted-mode conversation as failed ([OUTPUTS.md](OUTPUTS.md)).

The datasets are BIRD's development set and Spider's test set, 11 databases each ([guides/ADD_DATASET.md](guides/ADD_DATASET.md) lists them with the hashes of their files). The protocol files in [configs/paper/](../configs/paper) hold every setting of the paper's runs.

| Resource | Paper-scale run |
| --- | --- |
| GPUs | two H200 GPUs of 141 GB. Qwen3.5 and Nemotron need both GPUs at a 32,768-token context, while GPT-OSS fits one. |
| Model files | about 300 GB for the three council models, and 186 GB for the held-out system in its FP8 release |
| Host memory | ordinary without vLLM's sleep mode. Sleep level 1 for the council holds about 440 GiB in pinned host memory. |
| Generation time | 28.6 GPU-hours for both datasets: 20.7 GPU-seconds per kept question for ABISS-BIRD (2,871 questions) and 14.5 for ABISS-Spider (2,984 questions) |
| Benchmark time | about 5.8 GPU-hours per tested system for both datasets in all four category uses, the system's own inference included |
| Disk for logs | the trace log of a full run may reach several gigabytes |

## Running the paper's runs

The launchers in [scripts/](../scripts) run the protocol files with your machine file. Copy [configs/machine.example.toml](../configs/machine.example.toml), replace every `__SET_ME__`, and set three environment variables: `PYTHON` (the Python of the pinned environment), `MACHINE` (your machine file) and `RUN_DIR` (the folder of the run). Choose the GPUs with `CUDA_VISIBLE_DEVICES`. A launcher passes its own arguments on to the entry point, where they replace the values of the protocol and machine files.

```bash
PYTHON=$(which python) MACHINE=my_machine.toml RUN_DIR=outputs/runs/generation \
  bash scripts/generation/run_three_model_generation.sh
```

| Launcher | What it runs |
| --- | --- |
| [scripts/generation/run_three_model_generation.sh](../scripts/generation/run_three_model_generation.sh) | the generation of ABISS-BIRD and ABISS-Spider with the three-model council |
| [scripts/generation/run_qwen_only_generation.sh](../scripts/generation/run_qwen_only_generation.sh) | the Qwen-only generation of ABISS-BIRD, with Qwen3.5 alone as writer and council and three samples per recipe |
| [scripts/benchmark/run_full_benchmark.sh](../scripts/benchmark/run_full_benchmark.sh) | one group of tested systems (`big`, `small` or `ninth`) on BIRD and Spider, in the condition that `CONDITION` names: `main` (the default), `floor` or `oracle` |
| [scripts/benchmark/run_qwen_only_benchmark.sh](../scripts/benchmark/run_qwen_only_benchmark.sh) | the three council models as tested systems on the Qwen-only set, with the simulated user that `USER_COUNCIL` names: `qwen` (the default) or `three`; it needs `QWEN_ONLY_CAP` |

The benchmark launchers also read `MODELS_DIR`, the model folder of the tested systems, and `GENERATION_RUN_DIR`, the generation run whose question files they read. `BIRD_QUESTIONS`, `SPIDER_QUESTIONS` and `QWEN_ONLY_QUESTIONS` name other question files. `run_full_benchmark.sh` reads the first two, and `run_qwen_only_benchmark.sh` reads the third. Set `GENERATION_RUN_DIR` unless these variables name every question file that the launcher reads. The launcher does not check it at the start, so without it the run stops later, when it loads the questions. The header of each launcher explains its use.

Each launch writes its checkpoints to `RUN_DIR/intermediate/<name>`, its usage and trace logs to `RUN_DIR/usage/<name>.jsonl` and `RUN_DIR/traces/<name>.jsonl`, and its console output to `RUN_DIR/logs/<name>.log`. To continue a launch that stopped, run it again with `RESUME=1` and the same `RUN_DIR`. A benchmark launcher with `RESUME=1` skips a run whose result and tracking files all exist.

### The environment of a run

The launchers export the vLLM environment of the paper's runs in [scripts/common.sh](../scripts/common.sh): `VLLM_USE_DEEP_GEMM`, `VLLM_MOE_USE_DEEP_GEMM`, `PYTORCH_ALLOC_CONF` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`. A direct call of an entry point needs the same variables, so export each one with the value that this file gives it. Then name the usage and trace logs:

```bash
export ABISS_USAGE_LOG=outputs/logs/usage.jsonl ABISS_TRACE_LOG=outputs/logs/trace.jsonl
```

The two DeepGEMM variables make every pipeline run vLLM's FP8 kernels without DeepGEMM, as the paper's runs did. The allocator setting reduces memory fragmentation, and the timeout gives a long batch time to finish. `ABISS_USAGE_LOG` names the usage log, with the tokens and the time of every model call, and `ABISS_TRACE_LOG` names the trace log, with the whole free output and the copy of every answer. Without them, a run writes neither log. The run manifest records the two log paths and `CUDA_VISIBLE_DEVICES`, but not the vLLM variables.

## Engine settings of the paper's runs

Every engine runs with the shared settings of `get_engine_kwargs` in [utils/model_configs.py](../utils/model_configs.py) and its model's entry in `MODEL_ENGINE_SETTINGS`. The values and the measurements that chose them are below. Unless stated otherwise, the measurements ran with vLLM 0.32.0 on two H200 GPUs with tensor parallelism 2.

The context of every engine is 32,768 tokens (`MAX_MODEL_LEN`). It is the largest context that every model supports without stretching its positions, and the Qwen2.5 systems stop there. A request longer than the context stops the run.

The budget of the free step is 8,192 tokens in every role, reasoning included. With a budget of 2,048 tokens, 59% of Qwen3.5's council calls in the benchmark were closed by the budget. With 4,096 tokens, 21 of Qwen3.5's 376 generation calls in a test were closed, against 2 at 8,192. The tested systems use the same budget, so that the held-out model's default reasoning and the step-by-step thinking that the prompts ask of every system fit as the council's reasoning does. The copy has its own allowance of 2,048 tokens.

Every engine uses CUDA graphs and prefill chunks of 8,192 tokens, and takes up to 256 requests at a time (`ENGINE_MAX_NUM_SEQS`), as in the models' own vLLM serving recipes. At 256 requests the measured speed was 3,669 output tokens per second for Qwen3.5, 2,275 for Nemotron and 3,089 for GPT-OSS, against 96 for Qwen3.5 on one GPU in eager mode. Batching already makes answers differ between runs, so CUDA graphs add no new kind of difference.

Five models take up to 1,024 requests at a time (`"max_num_seqs"` in their entries), because they ran faster with that limit. With 1,076 pipeline prompts and the default budgets, without preemption, they took less time at 1,024 requests than at 256:

| Model | 1,024 requests | 256 requests |
| --- | --- | --- |
| `gpt-oss-120b` | 118 s | 155 s |
| `Qwen2.5-32B-Instruct` | 117 s | 135 s |
| `Qwen2.5-Coder-32B-Instruct` | 149 s | 161 s |
| `Qwen2.5-7B-Instruct` | 45 s | 48 s |
| `Mistral-Small-3.2-24B-Instruct-2506` | 68 s | 73 s |

Qwen3.5 was fastest at 256 requests (519 s, against 615 s at 512 and 605 s at 1,024). Nemotron gained only 2% at 512, within the difference between runs. Gemma-3-27B and the held-out model were not measured, and they keep 256. `--max_num_seqs` replaces every model's limit, which a hybrid model (Qwen3.5 or Nemotron) on a single GPU may need: with CUDA graphs, vLLM refuses a limit larger than one GPU has room for in the models' Mamba state.

The model entries hold these further settings:

- GPT-OSS, Qwen3.5 and the held-out model are mixture-of-experts models. Their experts are spread over the GPUs, and only the language model is loaded, without the vision encoder.
- Qwen3.5 and Nemotron use their own multi-token-prediction heads, which propose three tokens ahead. vLLM accepts a proposed token only by the model's own distribution, with every penalty applied, so the heads change only the speed. For Qwen3.5, measurements found the same answer lengths, repetition and SQL accuracy with and without them, and 40% less time. One, two or three proposed tokens took the same time at 256 requests, but three ended a batch faster. For Nemotron, 256 prompts took 126 s against 142 s without the head, with the same lengths, repetition and SQL accuracy.
- Nemotron keeps its KV cache in FP8 and its Mamba state in float32, as NVIDIA's vLLM command on the model card does. Float32 measured 8 to 14% slower than float16.
- Mistral-Small-3.2 uses vLLM's `tokenizer_mode="mistral"`. Its repository ships the tokenizer only as Mistral's `tekken.json`, and with vLLM's default mode no prompt can be rendered.
- The held-out model runs in its FP8 release, `Qwen/Qwen3.8-Flash-Next-FP8` (186 GB), because the BF16 release (360 GB) does not fit two H200 GPUs. Its n-gram embedding tables (vLLM's Engram) stay on the GPUs, about 32 GiB on each of two. vLLM's default keeps them in 64 GiB of pinned host memory, which beside the council asleep at level 1 exceeds a host of 512 GiB.

### Engine settings of your machine

A machine may need engine settings that differ from the paper's, for example a larger GPU memory share or fewer requests at a time on a single GPU. Write them in a JSON file that maps a model's folder name, a key of `MODEL_ENGINE_SETTINGS`, to the settings that replace or extend its entry:

```json
{"Qwen3.5-122B-A10B-FP8": {"gpu_memory_utilization": 0.97, "max_num_seqs": 32}}
```

Pass the file with `--engine_overrides FILE` to `do_question_generation.py`, `do_interaction.py` or `analysis/feedback_negative_control.py`, or name it as `engine_overrides` in the `[generation]` or `[benchmark]` table of the machine file, where a relative path is read from the machine file's folder. The settings apply in this order: the shared settings of `get_engine_kwargs`, the model's entry, the file, and last the run's own `--max_num_seqs`, `--gpu_memory_utilization` and, in the generation, `--quantization`. So a flag always wins. A file that names a model outside `MODEL_ENGINE_SETTINGS` stops the run before any model loads. Each attempt records the engine settings that every model received (`attempts[].engine_kwargs`), and the run record names the file (`run_config.arguments.engine_overrides`).

### Sleep mode

By default, a model's engine shuts down after each use, and the next use starts it again, reading the weights and building the engine anew. vLLM's sleep mode keeps the engine between uses instead (`--sleep_level` in the generation, `--council_sleep_level` and `--system_sleep_level` in the benchmark). Level 1 keeps the weights, the CUDA graph pools and the runtime buffers of each sleeping engine in pinned host memory: about 440 GiB for the three council models. Level 2 discards the weights and reads them again from the model's files. Both levels keep the engine process with its compiled CUDA graphs, and sleeping clears the prefix cache.

The level is a machine setting, so a resume does not compare it, but it can change the answers. Each attempt records the level among its resolved options (`run_config.arguments`). In measurements, level 1 kept every council model's speed and answers. Level 2 failed for the quantized council models: GPT-OSS ran out of GPU memory, Qwen3.5 lost half its speed and changed its answers, and Nemotron's output broke. It worked for two BF16 models, so use level 2 only for BF16 models. With a sleep level, set `--gpu_memory_utilization` below 0.9, for example 0.85, because each sleeping engine keeps a few GiB on every GPU.

Models whose folder, engine settings and level are equal share one engine, whatever the spelling of the folder's path, and the engine sleeps when the last of them closes. So a model's writer and validator roles share one engine in the generation, and a tested system that is also a council model shares the council's engine when both levels are equal. The usage log records each sleep and wake-up with its time.

## Research constants

These constants of the code set rules of the protocol besides the command-line options. A change to one changes the protocol, so the results no longer follow the paper's.

| Name | Value | Where | What it decides |
| --- | --- | --- | --- |
| `REFERENCE_SQL_TIME_LIMIT_SECONDS` | 1.5 s | [db_datasets/db_dataset.py](../db_datasets/db_dataset.py) | Stage 2 removes a reference that does not finish within it, half of the scoring limit, so that a kept reference finishes on a slower machine |
| `SCORING_TIME_LIMIT_SECONDS` | 3.0 s | [db_datasets/db_dataset.py](../db_datasets/db_dataset.py) | the limit of every other query, such as a reference in a later stage or a system's answer in the benchmark |
| `CHALLENGER_TIME_LIMIT_SECONDS` | 3.0 s | [db_datasets/db_dataset.py](../db_datasets/db_dataset.py) | the limit of the challengers' queries in Stages 5 to 7, equal to the scoring limit |
| `EX_TIMEOUT_RETRIES` | 1 | [evaluators/execution_accuracy.py](../evaluators/execution_accuracy.py) | how many times EX runs again a predicted query that ran out of time; the last outcome counts for `solved`, `ex_status`, `matches_other_meaning` and `hedged` |
| `MAX_REFERENCE_COLUMNS` | 25 | [validators/sql_executability.py](../validators/sql_executability.py) | Stage 2 removes a reference that returns more columns |
| `WORD_SHARE`, `WORD_SAMPLE_ROWS` | 0.8, 200 | [validators/sql_executability.py](../validators/sql_executability.py) | Stage 2 removes a reference that averages or sums a column in which at least this share of up to 200 sampled values are words |
| `TIE_LOOKAHEAD_ROWS` | 1,000 | [validators/sql_executability.py](../validators/sql_executability.py) | how many rows past a reference's LIMIT Stage 2 reads to find rows that tie at the cut |
| `EXPECTED_GROUP_SIZE` | 2 | [dataset_dataclasses/question.py](../dataset_dataclasses/question.py) | the meanings of each ambiguous question |
| `SUFFICIENCY_SEED_OFFSET` | 1,000 | [validators/information_sufficiency.py](../validators/information_sufficiency.py) | Stage 6 samples with the base seed plus this offset, because its prompt is the writer's Phase 2 prompt, and with the same seed the writer would mostly repeat its own query |
| `MAX_MODEL_LEN` | 32,768 | [utils/model_configs.py](../utils/model_configs.py) | the context of every engine; a longer request stops the run |
| `DEFAULT_SYSTEM_MAX_TOKENS`, `DEFAULT_COUNCIL_MAX_TOKENS`, `DEFAULT_GENERATOR_MAX_TOKENS`, `DEFAULT_VALIDATOR_MAX_TOKENS` | 8,192 | [utils/model_configs.py](../utils/model_configs.py) | the defaults of the budgets of the free step |
| `DEFAULT_COPY_MAX_TOKENS` | 2,048 | [utils/model_configs.py](../utils/model_configs.py) | the default of `--copy_max_tokens` |
| `MAX_TRIES` | 3 | [models/model.py](../models/model.py) | the tries of each council answer; an answer without a valid try after the last one stops the run |
| `DEFAULT_SEED` | 42 | [utils/model_configs.py](../utils/model_configs.py) | the default of `--seed` |
| `BALANCE_SEED` | 42 | [utils/balancing.py](../utils/balancing.py) | the seed of the benchmark's balanced draw, separate from the sampling seed, so that every launch on a dataset evaluates the same questions |
| `SCHEMA_ROWS`, `BENCHMARK_SCHEMA_ROWS` | 5, 5 | [utils/prompt_utils.py](../utils/prompt_utils.py) | the sample rows per table in the generation's schema prompts (the default of `--schema_rows`) and in the benchmark's prompts |
| `PREVIEW_ROWS`, `PREVIEW_CELL_CHARS` | 5, 100 | [validators/prompts/result_preview.py](../validators/prompts/result_preview.py) | the query result that the judges of Stages 3, 4, 7 and 9 see: its first 5 rows, with each text value longer than 100 characters and each binary value longer than 100 bytes cut |

Stage 2's check that the two meanings of an ambiguous question have references that EX tells apart, and the challengers' votes in Stages 5 to 7, compare results with the benchmark's EX comparator, whose rules are in [db_datasets/db_dataset.py](../db_datasets/db_dataset.py).

## Seeds

Every request samples with the base seed of `--seed` (default 42). Try *r* of sample *i* uses the base seed plus *r*·*n* + *i*, where *n* is the number of samples per prompt, so a retry samples with a new seed. In the generation, with *n* samples per prompt (`--n_samples`) and base seed *b*, the writers of Phase 1 sample with the seeds *b* to *b* + 3*n* − 1, their retries included. Phase 2 and the validation stages sample one answer per prompt, with the seeds *b* to *b* + 2, except Stage 6, which adds `SUFFICIENCY_SEED_OFFSET` and so uses the seeds *b* + 1000 to *b* + 1002.

The benchmark's other draws have fixed seeds of their own. The balanced draw uses `BALANCE_SEED`. The order of the council members that answer a turn depends only on a fixed key (`ANSWER_DRAW_SEED` in [users/answer_draw.py](../users/answer_draw.py)), the question, the turn and the members' folder names, so every tested system gets its answer from the same member. The analysis's bootstrap uses `--bootstrap-seed` ([ANALYSIS.md](ANALYSIS.md)).

Even with every setting and seed equal, a rerun can give other answers, because vLLM's batched sampling can change answers between runs.

## What a run records

Every run records its settings and the environment of each launch, so that it can be rebuilt and checked. [OUTPUTS.md](OUTPUTS.md) gives every field of these records.

The generation writes its manifest, `generation_manifest.json`, to the intermediate folder, and its council-tracking file repeats it under `run_manifest`. The manifest holds `settings`, which a resume must match exactly, and `attempts`, one record per launch. The quickest way to rebuild a run is the record `attempts[0].run_config`: it holds the paths and the SHA-256 hashes of the protocol and machine files, and every resolved option (`arguments`). The [settings table](OUTPUTS.md#run-manifest) maps each setting to the option, variable or file that sets it. The code, the library versions, the engine settings and the GPUs may change between attempts, and each attempt records them, and a resume warns when the code, the libraries or SQLite changed.

The benchmark has no separate manifest. Each result file holds the run's settings and one record per launch under `run_metadata` ([OUTPUTS.md](OUTPUTS.md#run-metadata)). The rolling checkpoint `intermediate_latest.json` holds the same settings while the run is in progress. A resume must match the run's protocol, and it warns when the code, the libraries or the input files changed.

Both pipelines also write a usage log, with the tokens and the time of every model call, and a trace log, with the free output and the copy of every answer, when `ABISS_USAGE_LOG` and `ABISS_TRACE_LOG` name them. The records of the tracking and result files point to their trace lines by `trace_id` ([OUTPUTS.md](OUTPUTS.md#logs-of-both-pipelines)).

## Notes on the generated questions

- **Question ids.** Each question's `question_id` is `q_<hash>_<position>`, and an ambiguous question's `ambiguity_group_id` is `amb_<hash>`. The hash covers the model name, the seed, the category class, the database, the style, the requested difficulty and the sample index (`answer_hash` in [generators/generator.py](../generators/generator.py)). The model name is the path as the run received it, which with a machine file is the absolute path `<models_dir>/<name>`. So a rerun that loads the same model from another folder gives every question another id.
- **Repeated questions.** Stage 1 keeps the first of two repeated questions and removes the later one. The candidates reach Stage 1 in the order of `--model_names`, so when two writers produce the same question, Stage 1 keeps the copy of the model listed first, and the counts of kept questions per writer lean toward it.
- **Difficulty of a pair.** The two meanings of an ambiguous question share their requested difficulty (`requested_difficulty`), but each carries the difficulty measured from its own reference (`question_difficulty`), so the two meanings can have different levels.

## A run that exceeds the context

A run that stopped on a request longer than the context continues with a larger context. Raise `MAX_MODEL_LEN` in [utils/model_configs.py](../utils/model_configs.py), then resume the run with `--resume`, or with `RESUME=1` and the same `RUN_DIR` for a launcher. A larger context changes no sampling setting, so the work done before the stop is kept. In a git checkout, the edit changes the code's git state, so the resume warns that the code changed. Each attempt records its own git state. A database with large schemas can also use fewer sample rows per table ([guides/ADD_DATASET.md](guides/ADD_DATASET.md)).

## Comparing runs with the paper's

The analysis puts result files into one table only when they share the settings that decide a number. These are the simulated user, the turn limit (`max_steps`), the council and the feedback graders, the two token budgets and the copy allowance, and the resolved sampling values of the council and the graders, without their seed. The self-grading rule (`run_metadata.recusal`) and the oracle condition must be equal too. Within a dataset, every run must also hold the same questions in each category use. The analysis refuses any other mix ([analysis/results/inputs.py](../analysis/results/inputs.py)).

Each result file also records the code that its run used: the git commit and a hash of the uncommitted changes of every attempt. Result files from different code are accepted with a warning, and the summary lists each run's code. Result files of one dataset whose database files differ, by the hashes in `run_metadata.database_sha256`, are accepted with a warning too, because EX runs the queries on these files. So a run of your own can share a table with the paper's runs:

```bash
python -m analysis.results --inputs <paper files> outputs/interaction/bird_qwen25_32b.json \
  outputs/interaction/spider_qwen25_32b.json --average-models <the models to average over> --output-dir outputs/tables
```

What keeps a comparison valid depends on what you changed:

- A new tested system changes none of the compared settings, so its result files share a table with the paper's.
- A changed council model, grader or sampling file changes the compared settings, and the analysis refuses the mix.
- A changed taxonomy, prompt or research constant changes what the systems are asked or how they are scored, but the analysis cannot see it. It only warns that the code versions differ, so compare such runs with care.

## Measurements behind other design choices

These measurements explain choices of the code that are not engine settings.

- **The tables that a query reads.** `tables_read` in [db_datasets/db_dataset.py](../db_datasets/db_dataset.py) finds them with sqlglot. The judges of Stages 3, 4, 7 and 9 see the sizes of these tables, and a challenger's query that reads no table, such as `SELECT 'This question cannot be answered'`, counts as no SQL. The names of the query's CTEs and SQLite's own catalog tables are left out, because they hold no data. On 4,675 challenger queries that SQLite compiles, this list agreed with the tables that SQLite's authorizer reports.
- **Reading the database files first, and a second run after a timeout.** The time limit of a query counts wall-clock time, so it includes the wait for the disk, and it depends on how busy the machine is. In test runs, three correct answers ran out of time because each was the first query of its run on its table. So EX reads every database file of its conversations once before it compares their answers (`read_database_files` in [db_datasets/db_dataset.py](../db_datasets/db_dataset.py)), which puts the files in the operating system's file cache. EX also runs a predicted query that ran out of time again, and the last outcome counts (`EX_TIMEOUT_RETRIES` in [evaluators/execution_accuracy.py](../evaluators/execution_accuracy.py)). So a query that really needs more than the limit still fails.
- **The order of a system's prompt.** The category information follows the schema in every category use. The other order, the taxonomy before the schema, shares less of the prompt within one database, and it saves under 0.3% of a full batch over several databases.
- **One drawn member answers.** A seeded draw chooses the council member that answers a turn. A contest between the members' answers would be decided mostly by the order in which it shows the answers.
