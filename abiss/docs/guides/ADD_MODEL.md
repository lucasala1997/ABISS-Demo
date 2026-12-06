# Adding a model

This guide explains how to add a model to ABISS, either to the council or as a tested system. The council writes and validates the questions in the generation, and it plays the simulated user and grades the feedback in the benchmark. A tested system answers the benchmark's questions.

## Which backend a model can use

The benchmark's council, the simulated user and the feedback graders, runs on vLLM only. Its copy step continues each free answer on its token IDs ([CONCEPTS.md](../CONCEPTS.md#two-step-decoding)), and a server cannot do that. The generation's council runs on vLLM by default, and it can run behind an API with `--council_backend`. An API council departs from the paper's two steps in the same way as a tested system behind a server.

A tested system can run on vLLM, or behind a chat-completions server, OpenAI's API or Anthropic's API (`--system_backend`). A model behind a server needs no entry in [utils/model_configs.py](../../utils/model_configs.py). [API_BACKENDS.md](API_BACKENDS.md) describes these backends and how they differ from the paper's two steps. The rest of this guide covers a model that runs on vLLM.

## Steps

1. **Find the model's key.** The per-model tables of [utils/model_configs.py](../../utils/model_configs.py) use the model's folder name: the last part of the path or Hugging Face id that you pass (`model_folder_name`). For example, `/models/Qwen2.5-7B-Instruct` has the key `Qwen2.5-7B-Instruct`. The key must equal the folder name of the model on your machine, so keep the folder name of the model's repository, or add an entry under your own folder name. Give each council model a distinct folder name, because the generation recognizes a question's writer by its folder name.

2. **Add its engine settings.** Add an entry under the key to `MODEL_ENGINE_SETTINGS`. A model that needs nothing beyond the shared settings of `get_engine_kwargs` gets an empty entry, `{}`. A run stops before any model loads when one of its models has no entry. An entry may add vLLM engine arguments, such as `"tokenizer_mode": "mistral"` or expert parallelism. It must not set `max_model_len`, `tensor_parallel_size` or `structured_outputs_config`: `MAX_MODEL_LEN` sets the context of every model, `--tensor_parallel_size` sets the GPU count, and the copy step needs the shared structured-output setting. It sets `"max_num_seqs"` when the model's limit of requests at a time should differ from `ENGINE_MAX_NUM_SEQS` (256), and `--max_num_seqs` of a run replaces it. [REPRODUCIBILITY.md](../REPRODUCIBILITY.md#engine-settings-of-the-papers-runs) explains the entries of the paper's models.

3. **Add the optional entries that the model needs**, under the same key:
   - `MODEL_REASONING_MARKERS`: the model's own pair of reasoning markers, when its tokenizer pairs other markers than `<think>` and `</think>`
   - `REASONING_OVERRIDES`: how the model's reasoning closes, when its tokenizer does not encode `<think>` and `</think>` as single tokens. The entry of GPT-OSS is the example. Its `closure` must end with its `answer_header` and `header_end`, so that the copy starts right after it.

4. **Give the model its sampling values.** A run resolves each model's sampling values for the free step in this order: the model's `generation_config.json` (from its folder, or from the Hugging Face hub for a hub id), then its entry in the sampling file. A later source replaces the earlier values key by key. The sampling file is `--sampling_overrides` for the generation's models and the benchmark's council, by default [configs/sampling.json](../../configs/sampling.json), and `--system_sampling_overrides` for a tested system, by default the same file on vLLM. An entry maps the model's key to values of `SAMPLING_CONFIG_KEYS`, for example:

   ```json
   {"My-Model-7B-Instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}}
   ```

   The token budget, the seed and the number of samples come from the command line, and the file refuses them. A model without a readable `generation_config.json` and without an entry stops the run before any model loads. [configs/sampling.json](../../configs/sampling.json) holds the values of the paper's runs, and the contract tests require an entry there for each of the paper's nine models. Leave that file as it is. For a new tested system, write its entry into a file of your own and pass it with `--system_sampling_overrides`. For a new council model, copy the paper's file, add the model's values and pass the copy with `--sampling_overrides`: a file of your own replaces the default entirely, and a run warns about each model that the paper's file covers and yours does not. [configs/README.md](../../configs/README.md) explains where each of the paper's values comes from, and a new entry's source belongs there too.

5. **Run the contract tests:** `pytest tests/contracts`. They check the per-model tables and the sampling file on a CPU, without the model's files, and each failure names the table, the model and what to fix.

6. **Run the GPU suite with the model** ([TESTING.md](../TESTING.md#gpu-suite)). Pass a council model with `--council` and a tested system with `--systems`. The suite checks that the model reads its end-of-turn and newline tokens, answers a short JSON request, copies a free answer that its budget cut, and retries with the next seed.

## Effect on comparisons with the paper

A new tested system changes none of the settings that the analysis compares, so its result files share a table with the paper's. A new or changed council model or grader changes the compared settings, and the analysis refuses the mix ([REPRODUCIBILITY.md](../REPRODUCIBILITY.md#comparing-runs-with-the-papers)).
