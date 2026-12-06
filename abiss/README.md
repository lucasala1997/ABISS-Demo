# ABISS: Evaluating Text-to-SQL Systems Through Agent Interaction

ABISS evaluates how Text-to-SQL systems handle questions that a single SQL query cannot simply answer: ambiguous questions, which need a clarification from the user, and unanswerable questions, which need an explanation instead of a query. This repository holds the code of the EACL 2027 paper. It has two pipelines. The generation writes and validates such questions for any SQLite database with a council of LLMs. The benchmark then tests systems in conversations with a simulated user and scores their final SQL or feedback.

![The generation pipeline and the evaluation protocol of ABISS](docs/figures/pipelines.png)

## How ABISS works

**Generation.** For every combination of category, database, question style and difficulty, each council model writes candidate questions, and then the reference SQL of each candidate that has one. A placeholder check and ten validation stages remove the candidates that fail: duplicates, references that do not execute or do not answer the question, questions that do not fit their category, and unanswerable questions that a council model can still answer. The council votes in most stages, and the vote of a question's writer counts only when no other member votes. The questions that pass every stage form the question file.

**Benchmark.** The benchmark draws a balanced set of questions and runs every tested system on each question in four *category uses*, which decide what the system's prompt says about the question's category. At each turn the system asks a clarification question, answers with SQL, or answers with feedback. The simulated user, played by the council, labels each clarification question as Relevant, Technical or Irrelevant, and one council member answers it. After at most three clarifications, the system must answer. The evaluators then score Recognition and Classification of the system's category prediction, Execution Accuracy (EX) of its SQL, and Feedback Accuracy (FB) of its feedback.

[docs/CONCEPTS.md](docs/CONCEPTS.md) explains these ideas in detail.

## Install

ABISS needs Python 3.11 or later, and the paper's runs used Python 3.11.10.

```bash
pip install -r requirements.txt       # the code, the analysis and the CPU tests
pip install -r requirements-gpu.txt   # vLLM, for every run of a pipeline (needs a CUDA GPU)
pip install -r requirements-api.txt   # only for models behind OpenAI's or Anthropic's own API
```

The files pin the versions of the paper's runs. Every run of a pipeline needs `requirements-gpu.txt`, also the benchmark of a system behind an API, because the simulated user and the feedback graders always run on vLLM. The paper's runs needed this hardware and time, and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) gives the details:

| Resource | The paper's runs |
| --- | --- |
| GPUs | two H200 GPUs of 141 GB, which Qwen3.5 and Nemotron both need at the 32,768-token context |
| Model files | about 300 GB for the three council models |
| Generation | 28.6 GPU-hours for ABISS-BIRD and ABISS-Spider together |
| Benchmark | about 5.8 GPU-hours per tested system, both datasets and all four category uses |

The databases and the models are not part of the repository: [docs/guides/ADD_DATASET.md](docs/guides/ADD_DATASET.md) explains where to get BIRD and Spider and how to lay them out.

## Try it

The pipeline test runs both entry points end to end with fake models on a small database, in a few seconds and without a GPU:

```bash
mkdir -p outputs
pytest tests/test_pipeline.py --basetemp=outputs/demo
```

pytest empties the folder of `--basetemp` at the start of every run, and then keeps every file that the runs wrote under `outputs/demo/pipeline0/`: the question file, the tracking files, the checkpoints, the manifest and the result file ([docs/TESTING.md](docs/TESTING.md) lists them, and [docs/OUTPUTS.md](docs/OUTPUTS.md) explains them). The smallest run with real models is the GPU suite, which runs a tiny generation and a tiny benchmark on one database ([docs/TESTING.md](docs/TESTING.md#gpu-suite)).

The whole pipeline also runs on one GPU with about 80 GB of memory: a generation on one BIRD database with GPT-OSS-120B as the whole council, a benchmark of a small system on the questions that it keeps, and the analysis. Copy the machine-file template and replace every `__SET_ME__`. For one GPU, set `tensor_parallel_size = 1` in its `[generation]` and `[benchmark]` tables, and in `[benchmark]` set `council_sleep_level = 1`, `system_sleep_level = 2` and `gpu_memory_utilization = 0.75` (its comments explain each value). Then, with the vLLM environment of [Generate questions](#generate-questions):

```bash
python do_question_generation.py --config configs/paper/generation_bird.toml --machine my_machine.toml \
  --db_ids california_schools --model_names /models/gpt-oss-120b --n_samples 3 \
  --intermediate_results_folder outputs/one_gpu/checkpoints/generation \
  --output_path outputs/one_gpu/questions.json
python do_interaction.py --machine my_machine.toml --db_name bird_dev \
  --model_names /models/gpt-oss-120b --system_models /models/Qwen2.5-7B-Instruct \
  --sampling_overrides configs/sampling.json \
  --question_path outputs/one_gpu/questions.json \
  --output_paths outputs/one_gpu/qwen25_7b.json \
  --intermediate_results_folder outputs/one_gpu/checkpoints/benchmark
python -m analysis.results --inputs outputs/one_gpu/qwen25_7b.json \
  --average-models Qwen2.5-7B-Instruct --output-dir outputs/one_gpu/tables
```

The generation writes three candidates for each subcategory, style and difficulty of the paper's protocol, 720 questions when the two meanings of an ambiguous candidate count apart, and validates them with the same ten stages. With GPT-OSS-120B as the only council model, it keeps about a third of the questions, in all 13 subcategories. The benchmark evaluates the tested system on every kept question in the four category uses, with GPT-OSS-120B as the simulated user and the feedback grader. On one H200 GPU, the generation takes about 18 minutes, the benchmark about 13 and the analysis a few seconds. Sleep mode keeps GPT-OSS-120B's engine in host memory between uses ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#sleep-mode)), and 128 GiB of host memory were enough.

## Generate questions

Both entry points read their settings from a *protocol file*, with the settings that define a run, and a *machine file*, with the paths and the parallelism of your machine ([configs/README.md](configs/README.md)). [configs/paper/](configs/paper) holds the protocol files of the paper's runs. Copy the machine-file template and replace every `__SET_ME__`. Then set the vLLM environment of the paper's runs: export the variables that [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#the-environment-of-a-run) names, with the values that [scripts/common.sh](scripts/common.sh) gives them. Last, name the usage and trace logs and run the generation:

```bash
cp configs/machine.example.toml my_machine.toml
# export the vLLM environment of scripts/common.sh here
export ABISS_USAGE_LOG=outputs/logs/usage.jsonl ABISS_TRACE_LOG=outputs/logs/trace.jsonl
python do_question_generation.py \
  --config configs/paper/generation_bird.toml \
  --machine my_machine.toml \
  --intermediate_results_folder outputs/checkpoints/question_generation/bird \
  --output_path outputs/question_generation/bird_questions.json
```

The command generates questions for the 11 BIRD databases of the protocol file with the three council models, validates them, and writes the question file and its council-tracking file, `bird_questions_council_tracking.json`. It writes a checkpoint after each step into the intermediate folder, so the same command with `--resume` continues the run after a stop. `python do_question_generation.py --help` lists every option.

## Run the benchmark

```bash
python do_interaction.py \
  --config configs/paper/benchmark_bird.toml \
  --machine my_machine.toml \
  --question_path outputs/question_generation/bird_questions.json \
  --system_models /models/Qwen2.5-32B-Instruct \
  --output_paths outputs/interaction/bird_qwen25_32b.json \
  --intermediate_results_folder outputs/checkpoints/interaction/bird_qwen25_32b
```

The command draws the balanced question set of the protocol file and evaluates the tested system in the four category uses, with the three council models as simulated user and feedback graders. It writes the result file and its council-tracking file, and `--resume` continues a stopped run. A tested system is a local model folder or a Hugging Face id, and its folder name must have an entry in [utils/model_configs.py](utils/model_configs.py). A system of your own, or a model behind an API, needs no entry ([docs/guides/ADD_SYSTEM.md](docs/guides/ADD_SYSTEM.md), [docs/guides/API_BACKENDS.md](docs/guides/API_BACKENDS.md)).

## Compute the tables

```bash
python -m analysis.results \
  --inputs outputs/interaction/bird_qwen25_32b.json outputs/interaction/spider_qwen25_32b.json \
  --average-models <the models to average over> \
  --output-dir outputs/tables
```

The analysis writes `summary.json`, with every score and its bootstrap interval, and `tables.md`, with the paper's tables ([docs/ANALYSIS.md](docs/ANALYSIS.md)). Name the result files one by one, because a glob of the results folder also matches the council-tracking files.

## Reproduce the paper

The launchers in [scripts/](scripts) run the paper's generation and benchmark with your machine file, and continue a stopped run with `RESUME=1`:

```bash
PYTHON=$(which python) MACHINE=my_machine.toml RUN_DIR=outputs/runs/generation \
  bash scripts/generation/run_three_model_generation.sh
```

[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) describes every launcher, the engine settings of the paper's runs and the measurements behind them, the research constants, the seeds, what each run records, and when a run of your own can share a table with the paper's runs. The generated datasets and the paper's result files are on Hugging Face, under CC BY-SA 4.0: [ABISS-BIRD](https://huggingface.co/datasets/giosullutrone/ABISS-BIRD) and [ABISS-Spider](https://huggingface.co/datasets/giosullutrone/ABISS-Spider).

## Extend ABISS

- [docs/guides/ADD_DATASET.md](docs/guides/ADD_DATASET.md): run the pipelines on other SQLite databases
- [docs/guides/ADD_MODEL.md](docs/guides/ADD_MODEL.md): add a model to the council or as a tested system
- [docs/guides/ADD_SYSTEM.md](docs/guides/ADD_SYSTEM.md): evaluate a system of your own with `--system_class`
- [docs/guides/API_BACKENDS.md](docs/guides/API_BACKENDS.md): test a model behind a chat-completions server, OpenAI's API or Anthropic's API
- [docs/guides/ADD_CATEGORY.md](docs/guides/ADD_CATEGORY.md): add or change a category of the taxonomy
- [docs/guides/EXTEND_PIPELINE.md](docs/guides/EXTEND_PIPELINE.md): add a validation stage, an evaluator or a question style

## Documentation

| Document | Contents |
| --- | --- |
| [docs/CONCEPTS.md](docs/CONCEPTS.md) | the council, the two-step decoding, the simulated user, the category uses, the metrics, and a glossary from the paper's terms to the code's |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the code map, how each entry point runs, and the table of the validation stages |
| [docs/OUTPUTS.md](docs/OUTPUTS.md) | the fields of every file that a run writes |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | the paper's setup, the launchers, the settings and constants, the seeds, the run records and comparisons with the paper |
| [docs/ANALYSIS.md](docs/ANALYSIS.md) | the tables, their intervals and the controls of the feedback grading |
| [docs/TESTING.md](docs/TESTING.md) | the CPU tests, the contract tests and the GPU suite |
| [configs/README.md](configs/README.md) | the protocol and machine files and the sampling values |
| [analysis/paper/README.md](analysis/paper/README.md) | the scripts behind the numbers, tables and figures of the paper |
| [annotation_tool/README.md](annotation_tool/README.md) | the tool for the human annotation of questions and simulated-user turns |

## Testing

```bash
pytest                    # the CPU tests, about 20 seconds
pytest tests/contracts    # the rules that every category, prompt and model entry must follow
pytest tests/gpu --gpu ...  # the opt-in GPU suite with real models
```

[docs/TESTING.md](docs/TESTING.md) explains each part and the options of the GPU suite.

## License and citation

The code is released under the MIT License ([LICENSE](LICENSE)), and the generated datasets and result files under CC BY-SA 4.0. BIRD, Spider and the model weights are not redistributed, and each is subject to its own terms. If you use ABISS, please cite the paper:

```bibtex
@inproceedings{sullutrone2027abiss,
  title     = {{ABISS}: Evaluating Text-to-{SQL} Systems Through Agent Interaction},
  author    = {Sullutrone, Giovanni and Sala, Luca and Aftar, Sania and Koutrika, Georgia and Bergamaschi, Sonia},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027}
}
```
