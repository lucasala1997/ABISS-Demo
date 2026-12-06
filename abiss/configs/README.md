# Configuration files

This folder holds the files that describe the paper's runs: the protocol files of each run in [paper/](paper), a template of a machine file, and the sampling values of every model.

## Protocol and machine files

Both entry points read two optional TOML files. `--config` names a *protocol file*, which holds the settings that define a run: the dataset, the council, the budgets, the sampling file, the seed, the balancing and the category uses. The analysis compares some of these settings before it puts two benchmark runs into one table ([docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md#comparing-runs-with-the-papers) lists them). `--machine` names a *machine file*, which holds what differs between machines: where the models and the databases are, the tensor parallelism, the batch sizes and the sleep levels of vLLM's sleep mode. These are meant to change how fast a run goes, not what it measures. But in measurements, sleep level 2 changed the answers of a quantized model ([docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md#sleep-mode)). Every other option belongs to one launch and is given on the command line: the question files, the tested systems with their names, backend and API settings, the output paths, `--resume` and the like.

Each key of a file is the name of a command-line option, so `council_max_tokens = 8192` means `--council_max_tokens 8192`. The values of both files become command-line arguments placed before your own ([utils/run_config.py](../utils/run_config.py)), so a value comes from the option's default, then the protocol file, then the machine file, then the command line, and the later source wins. A flag therefore always replaces a file value, and the parser checks a file value as it checks a flag: an unknown key, a value of the wrong type or a value outside the option's choices stops the run, and so does a top-level key that a file may not hold, such as a misspelled table name. A boolean that a file sets to `true`, such as `balanced`, cannot be turned off by a flag. Options are written in full: an abbreviation such as `--conf` is refused. Neither `--help` nor these files need vLLM, because the entry points import it only when the first model is built.

The presets of the paper's runs are:

- [paper/generation_bird.toml](paper/generation_bird.toml) and [paper/generation_spider.toml](paper/generation_spider.toml): the generation of ABISS-BIRD and ABISS-Spider with the three-model council, one sample per recipe, over the 11 databases of each dataset
- [paper/generation_bird_qwen_only.toml](paper/generation_bird_qwen_only.toml): the Qwen-only generation of ABISS-BIRD, with Qwen3.5 alone as writer and council and three samples per recipe
- [paper/benchmark_bird.toml](paper/benchmark_bird.toml) and [paper/benchmark_spider.toml](paper/benchmark_spider.toml): the benchmark with the three-model simulated user, all four category uses and the balanced question set

The launchers in [scripts/generation/](../scripts/generation) and [scripts/benchmark/](../scripts/benchmark) run these files with your machine file. A relative path in a protocol file, such as the sampling file, is read from the protocol file's folder.

A machine file starts from [machine.example.toml](machine.example.toml), which holds the values of the paper's runs on two H200 GPUs; the benchmark's sleep levels and GPU share, which the paper set by group of tested systems, are listed in its comments. A path that is still `__SET_ME__` stops the run when the run uses it, and so does a machine file without a database root for the run's dataset, unless `--db_root_path` gives one. It has `models_dir`, a folder with one subfolder per model: a bare model name of a protocol file, such as `gpt-oss-120b`, becomes `<models_dir>/gpt-oss-120b`, while a path or a Hugging Face id (`org/name`) stays as it is. On vLLM, a bare name that is no local folder, for example because `models_dir` is not set, stops the run before any model loads. Model names given on the command line, such as `--system_models`, are never changed. Its `[databases]` table gives the database root of each dataset by `--db_name`, and its `[generation]` and `[benchmark]` tables hold each entry point's machine settings, and nothing else: the parallelism, the batch sizes, the sleep levels and an optional file of engine settings for this machine (`engine_overrides`, [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md#engine-settings-of-your-machine)). A relative path is read from the machine file's folder. A protocol option in either table, such as `seed`, stops the run with the name of the option, because a machine file holds where and how fast a run goes. The sleep level is still a machine setting, although it can change the answers, as above. A machine file serves the launches of every backend, so a setting that does not apply to a launch, such as an API transport setting in a vLLM launch, is ignored.

```bash
cp configs/machine.example.toml my_machine.toml   # then replace every __SET_ME__
python do_interaction.py --config configs/paper/benchmark_bird.toml --machine my_machine.toml \
  --question_path <questions.json> --system_models <model> --output_paths <result.json> \
  --intermediate_results_folder <run folder>/intermediate
```

Every attempt of a run records, under `run_config` in its manifest, the two files' paths and SHA-256 hashes and every resolved option. A run without files records the resolved options too, with no file.

## sampling_light.json

The light council of the demonstration's booth (gemma-4-26B-A4B-it, Qwen3.6-35B-A3B-FP8 and Inkling-2-Mini) is not part of the paper's runs, so its values have a file of their own, which the booth's runs pass with `--sampling_overrides`. Each entry writes out the values of the model's `generation_config.json` (Gemma 4: temperature 1.0, top_p 0.95, top_k 64; Qwen3.6: temperature 1.0, top_p 0.95, top_k 20); Inkling 2 Mini sets temperature 1.0 only; NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, a candidate in its place, temperature 1.0 and top_p 0.95 (its `generation_config.json` and model card). `scripts/preflight_models.py` checks, before a run, that each model of a council has its folder, its engine entry, its sampling values and reasoning markers that the adapter reads.

## sampling.json

`sampling.json` holds the sampling values of the free answer step for every model of the paper's runs, in every role: tested system, simulated-user council, feedback grader, question writer and validator. The presets name it, and every vLLM model uses it by default (`DEFAULT_SAMPLING_OVERRIDES` in `utils/model_configs.py`). In the benchmark, the tested systems take the file of `--system_sampling_overrides` when one is given; otherwise a system on vLLM takes this file and a system behind an API takes none. The token budget, the seed and the number of samples are not part of it, because they come from the command line.

Each entry repeats the values of the model's own files or of its model card, and writes them out so that they can be reviewed and cited:

- Nemotron-3-Super, the three Qwen2.5 models, Mistral-Small-3.2 and Qwen3.8-Flash-Next use the values of their `generation_config.json`.
- Qwen3.5 uses the profile that its model card gives for general tasks in thinking mode. Its `generation_config.json` holds the card's profile for precise coding tasks instead, so a run that names another file without a Qwen3.5 entry samples it with the coding profile.
- The `generation_config.json` of GPT-OSS sets no sampling value, so vLLM's defaults apply. The file writes the two that matter, temperature 1.0 and top_p 1.0.
- The `generation_config.json` of Gemma 3 sets top_p 0.95 and top_k 64 but no temperature, so vLLM's default of 1.0 applies. The file writes it out.

An entry replaces the values of the model's files key by key. A model without a readable `generation_config.json` needs an entry in the sampling file of its run. The contract tests check that `sampling.json` names each model of the paper's runs (`PAPER_MODELS` in [tests/contracts/test_models.py](../tests/contracts/test_models.py)). A model added later gets its entry in a file of your own ([docs/guides/ADD_MODEL.md](../docs/guides/ADD_MODEL.md)).
