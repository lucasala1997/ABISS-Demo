# Adding a tested system

The benchmark tests every system through one interface, `agents.system.System`. By default each `--system_models` entry is a local model behind our own system, `SystemLLM`, which builds the paper's prompts. This guide explains the other way: a system class of your own, loaded with `--system_class`, which needs no change to the code.

## The plug-in class

A plug-in system is a subclass of [agents/system.py](../../agents/system.py) `System`. It lives in any importable module or any Python file, and `do_interaction.py` loads it from `module:Class` or `path/to/file.py:Class`:

```bash
python do_interaction.py --config configs/paper/benchmark_bird.toml --machine my_machine.toml \
  --system_class examples/single_turn_system.py:SingleTurnSystem \
  --system_models /models/Qwen2.5-7B-Instruct \
  --question_path <questions.json> --output_paths outputs/bird_single_turn.json
```

The benchmark builds one instance per `--system_models` entry with the keyword arguments of `SystemLLM`:

```python
Class(agent_name=..., model=..., db=..., categories=..., max_steps=...)
```

`agent_name` is the system's name in the result file: the entry's name in `--system_names`, or by default the entry's last path part, its model's folder name. The council flags its labels and grades on a system that runs on one of its own models by the system's model, never by this name, so a plug-in may take any name. `model` is the entry's model, built as for `SystemLLM`: with the run's backend, the system budget (`--system_max_tokens`), the model's sampling values and the base seed. Its one method is `answer_batch(prompts, constraints)`, which returns one `ConstrainedAnswer` per prompt (see [models/model.py](../../models/model.py)), in the paper's two steps on vLLM and as [API_BACKENDS.md](API_BACKENDS.md) describes for a model behind a server. Call it inside `with self.model.keep_alive():`, which loads a vLLM model before the call and closes it afterwards, and name the step for the usage log with `self.model.log_tag("<name>")`, as the example does. A tested system given as a model is a local folder or a Hugging Face id: the machine file's `models_dir` resolves only the council's bare names. A class that brings its own model or service sets the class attribute `uses_model = False`. It then gets `model=None`, no model is loaded or registered for it, and its `--system_models` entry is only its name. `db` is the dataset of [db_datasets/db_dataset.py](../../db_datasets/db_dataset.py), whose `get_schema_prompt(db_id, rows=5)` gives the schema with example rows and whose `execute_query` runs SQL. `categories` is the taxonomy, and `max_steps` the number of clarification questions allowed before the final turn.

The class implements two methods:

- `get_system_response(conversations, categories_to_use, current_steps)` returns one `SystemResponse` per conversation, in order, with exactly one of `system_question`, `system_sql` and `system_feedback` filled, and no question when `current_steps[i] >= max_steps`. The benchmark checks every response, and a response without exactly one allowed action is a failed turn that ends its conversation without an answer.
- `get_category(questions)` is optional. It returns one category of `categories` per question for the Predicted mode. An entry may be `None` for a question that the system declines to classify, such as one that its provider refused: that classification counts as wrong, the question's Predicted-mode conversation ends at once with a failed turn, and its other modes run as usual. Any other value that is not a category of `categories` stops the run. The default returns `None`, and then the benchmark runs only the two modes without a category, `no_category` and `no_taxonomy`: it leaves out the Ground Truth mode too. Such a system therefore has no score in the Ground Truth and Predicted columns of the overall table, and the analysis refuses to average it with systems that ran all four modes. The example below has no `get_category`.

A system may also report how it obtained each answer. After each call it sets `self.last_response_records` (or `self.last_classification_records`) to one JSON-serializable dict per item, in order, and the result file keeps each record next to its response. The example class keeps the records of our models, which point into the run's trace log.

The benchmark keeps these records right for every system ([benchmarks/benchmark.py](../../benchmarks/benchmark.py)): it clears both lists before every call, copies every response that the class returns, so one object returned for several conversations does no harm, and refuses a prediction that is not a `Category` object of `categories`, such as a label written as text, at once.

[examples/single_turn_system.py](../../examples/single_turn_system.py) is a complete example: a baseline that answers every question on its first turn, with SQL or with feedback, and never asks. Its prompt is its own, not one of the paper's.

## Two systems on one model

The analysis tells systems apart by their names, and it refuses two result files of one name on one dataset. Without `--system_names`, a system's name is its model's folder name, so two systems on one model would share it: two plug-ins in one launch, or your plug-in next to the paper's run of `SystemLLM` on the same model. `--system_names` gives each `--system_models` entry its own name, in order:

```bash
python do_interaction.py --config configs/paper/benchmark_bird.toml --machine my_machine.toml \
  --system_class examples/single_turn_system.py:SingleTurnSystem \
  --system_models /models/Qwen2.5-7B-Instruct /models/Qwen2.5-7B-Instruct --system_names single-turn-a single-turn-b \
  --question_path <questions.json> --output_paths outputs/bird_a.json outputs/bird_b.json
```

The names must be distinct and non-empty. Each result file keeps its name as `agent_name`, and the run settings list every name next to its model (`run_metadata.system_agents` and `system_models`). The council still recognizes its own model in both systems, because it flags its votes by the model, and the feedback negative control does the same.

## What the system sees

The benchmark's own question objects hold the answers: the reference SQL, the category, the hidden knowledge of an ambiguous or unanswerable question, the ambiguity group, a question id whose prefix pairs the two meanings of an ambiguous question, the difficulty measured from the SQL, and later the council's relevance label of each clarification and the scores. No tested system receives them, the built-in `SystemLLM` included. It gets the gold-free views of [agents/question_view.py](../../agents/question_view.py):

| Object | Fields |
|---|---|
| `QuestionView` (in `get_category`, and as `conversation.question`) | `db_id`, `question`, `evidence` |
| `ConversationView` (in `get_system_response`) | `question`, `category_use`, `interactions` |
| `TurnView` (each completed turn) | `system_response` (the system's own action), `user_response` (the simulated user's reply) |

What a category use gives the system still arrives as `categories_to_use[i]`, exactly as for `SystemLLM`:

| Category use | `categories_to_use[i]` | What the system should use |
|---|---|---|
| `ground_truth` | the question's category | that category |
| `predicted` | the system's own prediction from `get_category` | that category |
| `no_category` | `None` | the taxonomy in `self.categories` |
| `no_taxonomy` | `None` | neither the category nor the taxonomy |

The benchmark cannot hide the taxonomy from a system in `no_taxonomy` mode, so a plug-in must check `conversation.category_use` and leave `self.categories` aside there, as `SystemLLM` does. The same field also says whether a given category is the gold one (`ground_truth`) or the system's own prediction (`predicted`), which the paper's systems never learn: their prompt shows the category under the same heading in both modes. A system that reads the field to treat a gold category differently from a predicted one uses information that the paper's systems lack, so its Ground Truth scores are not comparable with the paper's. Read the field only to tell `no_category` from `no_taxonomy`, the two modes without a category. The views are fresh copies on every call, so nothing a system changes in them reaches the benchmark. They keep the answers out of a system's inputs, so that no system uses them by accident, but they are no sandbox: a plug-in runs in the benchmark's own process, and its code could still open the question files. Our `SystemLLM` builds byte-identical prompts from these views, which `tests/test_plugin_systems.py` checks, so the views hold everything that the paper's systems read.

## What the run records

The run settings of a plug-in run name the class (`run_metadata.system_class.spec`) and the SHA-256 of the file that defines it (`module_sha256`), because the run's git record does not cover a file outside the repository. A resume with another version of that file continues and logs a warning. Only that file is hashed: a change in another module that your class imports goes unnoticed, so keep the system in one file, or record its other files yourself. A run of the built-in system has no `system_class` entry.

A plug-in changes none of the settings that the analysis compares, so its result files share a table with the paper's runs, with a warning that the code versions differ ([REPRODUCIBILITY.md](../REPRODUCIBILITY.md#comparing-runs-with-the-papers)).
