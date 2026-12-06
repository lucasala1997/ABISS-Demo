# Extending the pipeline

This guide covers three extension points: a validation step of the generation, an evaluator of the benchmark, and a question style or difficulty. Other guides cover a dataset ([ADD_DATASET.md](ADD_DATASET.md)), a model ([ADD_MODEL.md](ADD_MODEL.md)), a tested system ([ADD_SYSTEM.md](ADD_SYSTEM.md)) and a category ([ADD_CATEGORY.md](ADD_CATEGORY.md)). Each section names the tests that check the change and says what the change does to comparability with the paper's results. [TESTING.md](../TESTING.md) describes the test suites.

## A new validation step

### The interface

A validation step is a subclass of `Validator` in [validators/validator.py](../../validators/validator.py). Its class attribute `stage_name` names the step's entry in the tracking file, its removal records and its log lines. Its method `validate(questions)` receives the questions that the step checks and returns a `StageResult` ([dataset_dataclasses/council_tracking.py](../../dataset_dataclasses/council_tracking.py)). The list `validities` holds one entry per question, in the order received, and `True` keeps the question.

A step that removes questions by a rule explains each removal with a `StageEvent`, built by `StageEvent.for_question(kind, question, detail=...)`. Define its event kind next to the other `EVENT_` constants in `council_tracking.py`. `PlaceholderCheck` in [validators/placeholder_check.py](../../validators/placeholder_check.py) is the smallest example. A council step records its decisions in `question_votes` instead, one `QuestionVotes` per checked question.

Every council step follows the writer rule. Every council model votes, the writer included, and `mark_writer` records on each vote whether its model wrote the question. The decision then uses only `counted_votes(votes)`, which leaves out the writer's vote unless the writer is the only voter. The helpers in [validators/council.py](../../validators/council.py) apply the rule for you. `yes_no_stage` asks for one yes/no judgment per question. `yes_no_stage_per_unit` asks for one judgment per question text, so that the two meanings of an ambiguous question share one verdict. A step with another decision rule calls `collect_council_votes` and then applies `mark_writer` and `counted_votes` itself.

The sketch below adds a council step that keeps only questions written in English. The prompt follows the layout of the other judges: the shared instructions and response format first, then the request's own content, then the closing line. The repository keeps each judge's prompt in [validators/prompts/](../../validators/prompts), and the sketch keeps it in the step's file to stay short.

```python
# validators/language_check.py
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from dataset_dataclasses.council_tracking import StageResult
from dataset_dataclasses.question import Question
from models.model import Model
from utils.prompt_utils import model_field_descriptions
from validators.council import yes_no_stage_per_unit
from validators.prompts import JUDGE_CLOSING_LINE
from validators.validator import Validator


class LanguageCheckResponse(BaseModel):
    is_english: Annotated[Literal["Yes", "No"], Field(
        description="'Yes' if the question and its evidence are written in English, 'No' otherwise. "
                    "Put only 'Yes' or 'No'.")]


def get_language_check_result(response: BaseModel) -> bool:
    return LanguageCheckResponse.model_validate(response).is_english == "Yes"


def get_language_check_prompt(question: Question) -> str:
    prompt = ("You check the language of a question that a user asks about a database.\n\n"
              "## Response Format\n" + model_field_descriptions(LanguageCheckResponse) + "\n\n")
    prompt += f"## Question Information\n**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    return prompt + "\n" + JUDGE_CLOSING_LINE


class LanguageCheck(Validator):
    """The council judges whether each question is written in English, once per question text."""

    stage_name = "language_check"

    def __init__(self, models: list[Model]) -> None:
        self.models: list[Model] = models

    def validate(self, questions: list[Question]) -> StageResult:
        return yes_no_stage_per_unit(
            stage_name=self.stage_name,
            models=self.models,
            questions=questions,
            unit_prompt=lambda unit: get_language_check_prompt(unit[0]),
            constraint=LanguageCheckResponse,
            parse=get_language_check_result,
        )
```

### Registering the step

`Generator.__init__` in [generators/generator.py](../../generators/generator.py) lists the steps in order. Each entry is a pair of the validator and the question kinds that it checks:

```python
            (StyleConformance(db, council_models, schema_rows), ()),
            (LanguageCheck(council_models), ()),
```

The step's checkpoint is `intermediate_after_<stage_name>.json` in the intermediate folder, here `intermediate_after_language_check.json`, and it holds the questions after the step. The kinds are tests on a question: `is_answerable`, `is_ambiguous` and `is_unanswerable` from [dataset_dataclasses/question.py](../../dataset_dataclasses/question.py), and `has_evidence` from `generator.py`. The step checks the questions of each test in the order of the tests, and an empty tuple checks every question. After the step, the generator removes the other meaning of each ambiguous question that lost one meaning, with an event of kind `group_partner_removed`. A step with no question to check writes its checkpoint but no entry in the tracking file. The constructor must not call a model, because [tests/pipeline_checks.py](../../tests/pipeline_checks.py) builds a `Generator` without models to read the list.

Start a new intermediate folder after the change. The run settings that a resume checks do not list the steps, but every step writes its checkpoint. So a resume of an older folder stops when a step has no checkpoint while a later step has one, because the resume would skip that step.

### Records and tests

The tracking file `<output>_council_tracking.json` gets one `StageResult` for the step in its `stages` list, in the order of the steps. Add a row for the step to the table of the validation steps in [ARCHITECTURE.md](../ARCHITECTURE.md#validation), and to the table of vote meanings in [OUTPUTS.md](../OUTPUTS.md#what-a-vote-means-in-each-stage). The script [analysis/paper/stage_funnel.py](../../analysis/paper/stage_funnel.py) takes the paper's name of each step from `NAMES`. A step that `NAMES` does not list keeps its own `stage_name`, so add the new step there.

Run `pytest tests/test_pipeline.py`, which runs the generation with three fake models, then the benchmark and the analysis. Then run the full `pytest`. The pipeline checks read `validation_steps` from the `Generator`, so they check the new step's counts, kinds and writer flags without any edit. The fake models of [tests/helpers/pipeline.py](../../tests/helpers/pipeline.py) answer every judgment with one Yes/No field with Yes. A step with another response format needs its own branch there. The full suite needs two edits for a council step. `ScriptedCouncil._responses` in [tests/helpers/generation.py](../../tests/helpers/generation.py) answers only the response formats that it knows, and [tests/test_recusal.py](../../tests/test_recusal.py) lists the council steps by `stage_name`. A step whose prompt shows the schema belongs in `PIPELINE_STAGES` of [tests/test_schema_rows.py](../../tests/test_schema_rows.py), which checks `--schema_rows`.

A new step changes which questions the generation keeps. A dataset generated with it is not the paper's dataset, and benchmark results on it are not comparable with the paper's. The step does not touch existing question files, because the benchmark runs none of the validation steps.

## A new evaluator

`Evaluator` in [evaluators/evaluator.py](../../evaluators/evaluator.py) has one method, `evaluate(conversations)`. It sets the metric's fields on each `Conversation` in place, and the benchmark ignores its return value. After the last turn, `Benchmark.run` in [benchmarks/benchmark.py](../../benchmarks/benchmark.py) calls `evaluate_all`. That method runs the evaluators in list order, each over every system's conversations. `Feedback` is the exception: `evaluate_all` calls its `evaluate_systems` once for all systems, and it returns the graders' votes for the tracking file. The run then saves the evaluated state in its checkpoint, so that a resume grades nothing again. An evaluator that reads another evaluator's field must come after it in the list.

The sketch sets `sql_runs`, which tells whether the final SQL runs on its database within the time limit:

```python
# evaluators/sql_runs.py
from dataset_dataclasses.benchmark import Conversation
from db_datasets.db_dataset import DBDataset
from evaluators.evaluator import Evaluator


class SQLRuns(Evaluator):
    def __init__(self, db: DBDataset) -> None:
        self.db: DBDataset = db

    def evaluate(self, conversations: list[Conversation]) -> None:
        """Set sql_runs: True when the final SQL runs, False when it fails, None without final SQL."""
        for conversation in conversations:
            sql = conversation.predicted_sql
            if sql is None:
                conversation.sql_runs = None
            else:
                conversation.sql_runs = self.db.execute_query(conversation.question.db_id, sql) is not None
```

The field belongs to `Conversation` in [dataset_dataclasses/benchmark.py](../../dataset_dataclasses/benchmark.py). Add `sql_runs: bool | None = None` to the class and `sql_runs=d["sql_runs"]` to `from_dict`. `from_dict` reads every field strictly, so a file without the field fails to load instead of loading a guessed value. The checkpoint stores conversations through `to_dict` and `from_dict` too. So raise `CHECKPOINT_FORMAT_VERSION` in [benchmarks/checkpoint.py](../../benchmarks/checkpoint.py), and a resume then refuses a checkpoint from before the change with a clear message.

The `Benchmark` constructor takes the list `evaluators`, and `None` gives the paper's four. [do_interaction.py](../../do_interaction.py) does not pass the list, so a run from the command line needs it in the `Benchmark(...)` call there:

```python
            evaluators=[Recognition(), Classification(), ExecutionAccuracy(db_dataset),
                        Feedback(db_dataset, feedback_models if feedback_models is not None else user_instance.models),
                        SQLRuns(db_dataset)],
```

Leave the default list as it is. [tests/test_evaluators.py](../../tests/test_evaluators.py) checks that `None` gives the paper's four.

The analysis in [analysis/results/](../../analysis/results) reads the result files as dictionaries, not as `Conversation` objects, and it has no hook for new fields. Two edits make it report the metric in `summary.json`. Add the field to `REQUIRED_CONVERSATION_KEYS` in `inputs.py`, so that `load_run` names a file that lacks it. Add an entry to `mode_metrics` in `metrics.py`, such as `"sql_runs": flag_rate([conv["sql_runs"] for conv in selected])`. `flag_rate` leaves out null values, which mark a conversation where the metric does not apply. The bootstrap takes every metric's numerator and denominator from `mode_metrics` (`conversation_counts` in `intervals.py`). So `summary.json` then holds the per-run value and its interval. A column in `tables.md` needs one more edit. For Table 2, add the name to `MODE_TABLE_METRICS` and its header to `_render_modes` in `tables.py`. For Table 1, add an entry to `OVERALL_COLUMNS` in `intervals.py` and to `OVERALL_HEADERS` in `tables.py`. After these edits, the analysis refuses every result file without the field, including files written before the change.

Add a test of the evaluator to `tests/test_evaluators.py`. Add a round trip of the field through `to_dict` and `from_dict`, as `test_the_ex_status_and_time_survive_the_result_record` in [tests/test_bench_resume.py](../../tests/test_bench_resume.py) does. Add the field to `make_conversation` in [tests/helpers/benchmark.py](../../tests/helpers/benchmark.py), which builds the saved conversations of the analysis tests. Then run `pytest tests/test_pipeline.py`, which runs `do_interaction.py` and reads its result with the analysis, and the full `pytest`.

The evaluators run after the last turn, so a new evaluator does not change the conversations. Rec., Cls., EX and FB keep their values when the new evaluator writes only its own field, and they stay comparable with the paper's. The new metric has no value in the paper's result files, which lack the field.

## A new question style or difficulty

The styles are the members of `QuestionStyle` in [dataset_dataclasses/question.py](../../dataset_dataclasses/question.py), and their texts are in [utils/style_and_difficulty_utils.py](../../utils/style_and_difficulty_utils.py). A style changes only register and form. It never adds a condition, a value or a reference to the person who asks, because each category's definition decides those. To add a style:

1. Add a member to `QuestionStyle` and to `get_all_question_styles()`. The choices of `--styles` come from the enum.
2. Add an entry to each of the three tables in `style_and_difficulty_utils.py`. The writer's prompt reads `STYLE_DESCRIPTIONS_WITH_QUESTION_EXAMPLES`, and the Stage 10 judges read `STYLE_DESCRIPTIONS`. The simulated user's answer prompt reads `STYLE_DESCRIPTIONS_WITH_ANSWER_EXAMPLES`.
3. Add the style's sentence to `FIXED_REFUSALS` in [users/prompts/fixed_refusals.py](../../users/prompts/fixed_refusals.py). `SimulatedUser` gives this sentence, without a model call, to a clarification question labelled Irrelevant or asked about an unanswerable question. Then update `test_fixed_sentences_say_that_the_user_has_nothing_to_add` in [tests/test_user_prompts.py](../../tests/test_user_prompts.py), which pins the sentences.
4. Run `python -m annotation_tool.build_taxonomy` to rewrite `annotation_tool/taxonomy.json`. The annotation tool lists the fixed sentences in `annotation_tool/rubrics.py` too.

`pytest tests/contracts` checks the enum, the list, the three tables and `FIXED_REFUSALS`. Run the full `pytest` as well. The pipeline test generates only the first style of `get_all_question_styles()`. So no CPU test writes a question in the new style. A small generation with `--styles` set to the new style is the end-to-end check.

A difficulty is a member of `QuestionDifficulty`, an entry of `get_all_question_difficulties()` and an entry of `DIFFICULTY_CRITERIA`, which the writer's prompt reads. The prompt requests the level, and `requested_difficulty` keeps the request. But `classify_sql_difficulty` in [generators/sql_difficulty.py](../../generators/sql_difficulty.py) sets each solvable question's `question_difficulty` from its reference, and it returns only the four levels of the paper. [tests/test_val_rules.py](../../tests/test_val_rules.py) checks that the example query of each level's criteria gets that level. So a new level needs an example in a `sql` code block and a rule in `classify_sql_difficulty`.

The paper's protocol files in [configs/paper/](../../configs/paper) list the three styles. A run from them keeps the paper's recipes, but a run without `--styles` also generates the new style. The protocol files do not list the difficulties, so a run from them requests a new level unless `--difficulties` names the paper's four. A dataset with a new style or difficulty is not the paper's dataset. An edit of an existing style text changes the prompts of the writers, the Stage 10 judges and the simulated user. That edit changes the protocol of both the generation and the benchmark.
