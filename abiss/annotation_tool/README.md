# ABISS annotation tool

This tool lets human annotators judge the same items that the LLM annotator (Claude Haiku) judged for the paper, with the same rubric, so that human and LLM judgments can be compared item by item. It is a local Streamlit application with one SQLite store of campaigns, a few coordinator commands, and a packager that gives each annotator a self-contained ZIP with their own copy.

There are three tasks. Each one follows a written guide in `guides/`, the file that the LLM annotator read:

| Task | Guide | What an item is | The annotator judges |
|---|---|---|---|
| `quality` | `guides/guide_quality.md` | A unit of the benchmark's questions: an answerable question, an ambiguous pair (two meanings), or an unanswerable question with its feedback | The kind of question from the text alone, realism, style, category, each meaning's reference SQL and hidden knowledge, or the feedback |
| `turns` | `guides/guide_turns.md` | One turn of a conversation between a system and the simulated user: the clarification question, the user's label and reply | Whether the label is right, and whether the reply is grounded, free of SQL, natural, consistent in style and complete |
| `reference` | `guides/guide_reference.md` | A question where most systems return the same rows and the execution match scores them wrong | Whether the reference answers the question as the user means it, and whether the systems fail only on form |

`rubrics.py` holds each judgment's key, its order, its values and its description. They are the guides' own; a description differs from its guide only where a human answers on screen instead of writing JSON (for example, "Null otherwise." becomes "The tool records null otherwise."), and `tests/test_rubrics.py` lists and checks every such difference. `guides/README.md` lists the few edits that removed internal references from the guides.

## What the annotator sees

Each item has one screen: the item on the left, the judgments on the right, each judgment with its full description above its answer buttons, and the task's rules in the sidebar. A header shows the task, the annotator, the progress, the item number and the buttons Back, Next, Next incomplete and Go to item. Every change saves at once, and every saved revision stays in the store's history.

A judgment that does not apply to the item is not asked; the tool records the guide's value for it. In the quality task that is null, by the kind of question (for example `feedback_ok` for an answerable question), and `realistic` is null for an Improper Question. `better_category` is asked only after a false `category_ok`, and `correct_label` only after a "no" on the label. For a turn whose reply is the fixed refusal sentence, only the label is asked, and the tool records "n/a" for the other dimensions. The free-text field (`notes`, `comment` or `reason`) never blocks completion; the screen warns when the guide expects a sentence and the field is empty.

The quality task asks the kind of question first. The screen first shows only the question, its evidence and the database schema, and asks `type_from_text` (answerable, ambiguous or unanswerable). The assigned category, the style, the meanings and the other judgments appear once it has an answer, so that the kind is judged apart from the label. The answer can change later. The reference check has a query box: one read-only query at a time, three seconds at most, first 30 rows, counted as `queries_run`.

Every task shows the database as the LLM annotator saw it. A quality campaign created with `--haiku-schemas` shows the schema text that the LLM annotator read for each database; without it, the tool shows each table's CREATE TABLE text, the column descriptions of the benchmark's schema prompt, and five rows. The turns show no schema. A reference item shows the CREATE TABLE text of the tables that its queries read.

## Install

The tool needs Python 3.11 or newer for the coordinator commands (they read the machine file with `tomllib`), and Streamlit and pandas:

```sh
python -m pip install -r annotation_tool/requirements.txt
```

Run every command from the repository root, the folder that holds `annotation_tool/`.

## Databases: the machine file

The tool reads the SQLite databases from the same machine file as the benchmark (`configs/machine.example.toml`). Its `[databases]` table gives the folder of each dataset, which holds one `<db_id>/<db_id>.sqlite` per database; a relative path is read from the machine file's folder:

```toml
[databases]
bird_dev = "/data/bird/dev_databases"
spider_test = "/data/spider/test_database"
```

Give it with `--machine` to the coordinator commands, and with the environment variable `ABISS_MACHINE_FILE` to the Streamlit interface. An annotator's package needs neither: it holds its databases in its own `data/` folder.

## Create a campaign

A campaign is one task's items, the same for every annotator, in a store (`annotation_tool/workspace/campaigns.sqlite3` by default, or `--store PATH`). Every input file is given on the command line. `--ids` takes a JSON list, or a text file with one id per line, and the items keep the order of the ids. `--annotator` repeats for each annotator.

```sh
# Question quality from item files in the LLM annotator's format, narrowed to some item ids,
# with the schema files that the LLM annotator read (<db_id>.md)
python -m annotation_tool --machine machine.toml --campaign quality create --task quality \
    --items items_bird_dev.json items_spider_test.json --ids quality_ids.json \
    --haiku-schemas schemas/ --annotator annotator_1 --annotator annotator_2

# Question quality built from a question file of the benchmark, for question ids or pair ids of one dataset
python -m annotation_tool --machine machine.toml --campaign quality-bird create --task quality \
    --dataset bird_dev --questions bird_dev=bird_dev_questions.json --ids units.json \
    --annotator annotator_1 --annotator annotator_2

# Simulated-user turns: a turn names only its database, so the question files give its dataset
python -m annotation_tool --machine machine.toml --campaign turns create --task turns \
    --items turns_batch_*.json --ids turn_ids.json \
    --questions bird_dev=bird_dev_questions.json spider_test=spider_test_questions.json \
    --annotator annotator_1 --annotator annotator_2

# Reference check: the LLM annotator's own reference items for the questions of a same-failure list
python -m annotation_tool --machine machine.toml --campaign reference create --task reference \
    --items same_failure.json --haiku-key key_ref.json --haiku-items ref_*.json \
    --annotator annotator_1 --annotator annotator_2

python -m annotation_tool --campaign quality status
```

The item formats are the LLM annotator's; `tests/fixtures/` holds a small example of each. The quality builder groups the questions of an ambiguous pair by their `ambiguity_group_id`, runs each reference SQL read-only with the benchmark's three-second limit, keeps its row count and first 10 rows (null for both when it fails), and names the item `r` and the first 8 hex digits of sha256(`r5:` + unit), as in the paper's annotation. For the reference check, the same-failure list sets the questions and their order, `key_ref.json` names the LLM annotator's item of each question, and the campaign keeps that item unchanged, with its id; a question without such an item, or whose item disagrees with the list, is refused.

A campaign records its guide's file name and hash, the column descriptions of BIRD's databases (read by the benchmark's own loader, `db_datasets/column_descriptions.py`), and, with `--haiku-schemas`, the schema texts. The items of a campaign do not change after its creation; **Manage campaign** in the interface shows the progress of each annotator and adds an annotator.

## The interface

```sh
ABISS_MACHINE_FILE=machine.toml python -m streamlit run annotation_tool/app.py
```

`launch.command` does the same on port 8517 with the Python that `ABISS_ANNOTATION_PYTHON` names. `ABISS_ANNOTATION_STORE` selects another store. In the sidebar, choose the campaign, the annotator and **Open / resume annotations**.

## Packages for annotators

```sh
python -m annotation_tool --machine machine.toml --campaign quality bundle --annotator annotator_1 --output annotator_1.zip
```

A package holds the tool, the guides, the campaign with its items, the databases that the items read, and only that annotator's progress, with `bundle_manifest.json` (the campaign, the annotator, the task and the databases) and `saved_annotations/` (snapshots of the progress at packaging). It opens directly on the annotator's items. `ANNOTATOR_README.txt` becomes its `README.txt`. The output file must not exist yet.

The annotator runs the package with their own Python: `python3 -m pip install -r requirements.txt`, then `python3 -m streamlit run app.py` (see `requirements-system-python.txt`; on Python 3.9 it installs Streamlit 1.50, which these tests do not cover).

## The download and the join with the LLM annotator's judgments

The annotator returns **Download annotations and campaign**, a JSON object:

- `format`: `abiss-camera-ready-annotations-v1`; `task`, `campaign`, `annotator`, `exported_at`; `guide`: the guide's file name and hash;
- `progress`: `complete`, `assigned` and `incomplete_item_ids`;
- `judgments`: one object per item, with exactly the keys of the guide's Output section in their order (the item id first: `item_id`, `turn_id` or `id`), then `annotator`, `first_saved_at` and `last_saved_at`. An incomplete item has null in the judgments that it still asks;
- `records`: the stored records; `manifest`: the campaign with its items.

**Download judgments only** writes the `judgments` list alone. Because the keys and the ids are the LLM annotator's own, a join is one dictionary lookup:

```python
import json

human = json.load(open('quality_annotator_1.json'))['judgments']
llm = [judgment for path in llm_output_files for judgment in json.load(open(path))]
by_id = {judgment['item_id']: judgment for judgment in llm}   # 'turn_id' for turns, 'id' for the reference check
pairs = [(h, by_id[h['item_id']]) for h in human if h['item_id'] in by_id]
```

## The category definitions

`taxonomy.json` holds the label, kind, definition and examples of each category, and each style's definition, which the quality screens show. `build_taxonomy.py` writes it from the benchmark's code in this repository (`categories/`, `utils/style_and_difficulty_utils.py`):

```sh
python -m annotation_tool.build_taxonomy           # rewrite taxonomy.json
python -m annotation_tool.build_taxonomy --check   # exit 1 when it differs from the code
```

## Tests

```sh
python -m pytest annotation_tool/tests -q -p no:cacheprovider
```

The tests run on the small fixtures of `tests/fixtures/` (a shop database written from `shop.sql`, a question file, turns, a same-failure list with its reference item and a schema file). They cover the three rubrics against the guides, the fields that apply to each item, the export keys against each guide's Output section, the fixed refusal, the item builder, the machine file, the three screens, the schema shown by each task and the packager.

## Files

| File | Role |
|---|---|
| `app.py` | The Streamlit interface |
| `tasks.py` | Items, item builders, records, export, campaign creation |
| `rubrics.py` | The three rubrics and the rules shown in the sidebar |
| `taxonomy.py`, `taxonomy.json`, `build_taxonomy.py` | The category and style definitions |
| `storage.py` | The SQLite store: campaigns, sessions, history |
| `database.py` | Read-only queries, schemas, the machine file |
| `bundle.py`, `streamlit_entry.py`, `client-config.toml` | Annotator packages |
| `__main__.py` | The coordinator commands |
| `launch.command` | Starts the interface from a clone of the repository |
| `requirements*.txt` | Dependencies |
| `guides/` | The three guides |
| `ANNOTATOR_README.txt` | The instructions in each package |
