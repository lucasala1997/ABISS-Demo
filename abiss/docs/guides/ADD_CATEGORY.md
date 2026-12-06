# Adding a category

This guide explains how to add a category to the taxonomy, change one, or run ABISS on a subset of the categories. Category definitions are not passive labels: the question writers, the category judges of Stages 3 and 9, the tested systems' classification step and the category uses of the benchmark all read them. So a change to a category changes both the generated questions and what the tested systems are asked.

## The shipped taxonomy

`--categories` takes class names. The label is what the prompts show and what a tested system answers when it classifies a question.

| Class name | Label | Kind |
| --- | --- | --- |
| `AnswerableWithoutEvidenceCategory` | Answerable (Without Evidence) | answerable |
| `AnswerableWithEvidenceCategory` | Answerable (With Evidence) | answerable |
| `ConflictingKnowledgeCategory` | Conflicting Knowledge | ambiguous |
| `LexicalVaguenessCategory` | Lexical Vagueness | ambiguous |
| `MissingUserKnowledgeCategory` | Missing User Knowledge | ambiguous |
| `SemanticMappingEntityAmbiguityCategory` | Semantic Mapping Ambiguity (Entity Ambiguity) | ambiguous |
| `SemanticMappingLexicalOverlapCategory` | Semantic Mapping Ambiguity (Lexical Overlap) | ambiguous |
| `StructureAmbiguityAttachmentCategory` | Structure Ambiguity (Attachment Ambiguity) | ambiguous |
| `StructureAmbiguityScopeCategory` | Structure Ambiguity (Scope Ambiguity) | ambiguous |
| `ImproperQuestionCategory` | Improper Question | unanswerable |
| `MissingExternalKnowledgeCategory` | Missing External Knowledge | unanswerable |
| `MissingSchemaEntitiesCategory` | Missing Schema Elements (Missing Entities or Attributes) | unanswerable |
| `MissingSchemaRelationshipsCategory` | Missing Schema Elements (Missing Relationships) | unanswerable |

## The category interface

Every category implements the interface in [categories/category.py](../../categories/category.py): `get_name()`, `get_subname()`, `get_definition()`, `get_examples()`, `is_answerable()`, `is_solvable()`, `get_output()` and `get_question(...)`. `get_output()` returns the pydantic model of the writer's answer, and `get_question` turns that answer into question objects.

The two flags give the category's kind. The pipeline supports exactly three kinds, and a category that is answerable but not solvable is not supported:

| `is_answerable()` | `is_solvable()` | Kind |
|---|---|---|
| `True` | `True` | answerable |
| `False` | `True` | ambiguous |
| `False` | `False` | unanswerable |

The kind decides which validation steps check the category's questions. The [table of the validation steps](../ARCHITECTURE.md#validation) gives the questions that each step checks. The kind also decides how the benchmark scores the questions: EX scores answerable and ambiguous questions, and FB scores unanswerable ones.

An optional method, `is_database_independent()`, returns `False` by default. A category whose questions read the same on every database, such as Improper Question, returns `True`, and duplicate removal then compares its question texts across all databases of a run.

## A minimal category

Create a new file under [categories/](../../categories). This skeleton defines an ambiguous category:

```python
from pydantic import BaseModel, Field
from typing import Annotated, TYPE_CHECKING
from categories.category import Category

if TYPE_CHECKING:
    from dataset_dataclasses.question import Question, QuestionStyle, QuestionDifficulty


class MyCategory(Category):
    class MyCategoryOutput(BaseModel):
        question: Annotated[str, Field(description="Generated NLQ text")]
        hidden_knowledge_first_interpretation: Annotated[str, Field(description="First interpretation or explanation")]
        hidden_knowledge_second_interpretation: Annotated[str, Field(description="Second interpretation or explanation")]

    @staticmethod
    def get_name() -> str:
        return "My Category"

    @staticmethod
    def get_subname() -> str | None:
        return None

    @staticmethod
    def get_definition() -> str:
        return "Short category definition used in prompts."

    @staticmethod
    def get_examples() -> list[str]:
        return ["Example 1", "Example 2"]

    @staticmethod
    def is_answerable() -> bool:
        return False

    @staticmethod
    def is_solvable() -> bool:
        return True

    @staticmethod
    def get_output() -> type[BaseModel]:
        return MyCategory.MyCategoryOutput

    @staticmethod
    def get_question(db_id: str, output: BaseModel, question_style: "QuestionStyle", question_difficulty: "QuestionDifficulty") -> list["Question"]:
        from dataset_dataclasses.question import QuestionUnanswerable

        assert isinstance(output, MyCategory.MyCategoryOutput)
        return [
            QuestionUnanswerable(
                db_id=db_id,
                question=output.question,
                evidence=None,
                sql=None,
                category=MyCategory(),
                question_style=question_style,
                question_difficulty=question_difficulty,
                hidden_knowledge=hk,
                is_solvable=MyCategory.is_solvable(),
            )
            for hk in [
                output.hidden_knowledge_first_interpretation,
                output.hidden_knowledge_second_interpretation,
            ]
        ]
```

What `get_question` returns depends on the kind:

- An answerable category returns `Question` objects.
- An ambiguous category returns exactly two `QuestionUnanswerable` objects, one per meaning (`EXPECTED_GROUP_SIZE` in [dataset_dataclasses/question.py](../../dataset_dataclasses/question.py)), because that class holds the hidden knowledge. Its field `is_solvable`, true for an ambiguous meaning, tells it apart from an unanswerable question. Phase 2 then writes each meaning's reference into `sql`. The generator gives both meanings the same `ambiguity_group_id`, validation keeps or removes them together, and the benchmark's balancing draws them as one pair. A category that returns another number stops the generation after its writer's Phase 1, and the contract tests report it before any run.
- An unanswerable category returns one `QuestionUnanswerable` object, with one feedback text in `hidden_knowledge`.

Set `is_solvable` from the class's own `is_solvable()`, as the skeleton does: a saved question whose `is_solvable` contradicts its category does not load. The generator labels every question with the category that it asked for, so a subclass of a shipped category that changes only its name or texts labels its questions with its own name.

## Requirements

The pipeline relies on these rules. The contract tests check each one that code can check.

- **A unique class name.** `--categories` and the question ids use the class name.
- **A unique label.** The label is "Name (Subname)", or "Name" without a subname. The tested systems classify a question by answering with one exact label, and saved questions are found again by their name and subname.
- **A `question` field in the output model.** The question writer fills it, and `get_question` reads it.
- **A description on every output field.** The question writer's prompt shows each field with its description, and a field without one stops the prompt from being built.
- **No string limits in the output model.** Do not set `min_length`, `max_length`, `pattern` or a string `format` on an output field. The model's answer is copied into this JSON schema, and under such a limit the copy cannot write a quote, a line break or a backslash.
- **At least one example.** `get_examples()` returns at least one example question. The question writer, the category judges, the classification step and the tested systems show the examples next to the definition.
- **One of the three supported kinds.**
- **Texts that describe only this category.** Several prompts show one category alone, so the definition, the field descriptions and the examples name the phenomenon that tells two categories apart, never the other category. Keep the definition specific and the examples discriminative, because overlapping categories make Stage 9 unstable.
- **Evidence only where the question needs it.** Stage 5 checks every answerable question whose `evidence` is set (`has_evidence` in [generators/generator.py](../../generators/generator.py)). An answerable category whose evidence the question does not need should leave `evidence` empty.

## Registering the category

Import the class in [categories/__init__.py](../../categories/__init__.py) and add an instance to the list of `get_all_categories()`. Without this step, `--categories` does not find the category, and `pytest tests/contracts` fails with the name of the class to register.

The analysis lists the categories in the order of `SUBCATEGORY_ORDER` in [analysis/results/metrics.py](../../analysis/results/metrics.py). A category that the list does not hold appears after the listed ones, sorted by name and subname. Add a new category to the list to place it, and give it a short axis label in `SHORT_LABELS` in [analysis/results/figures.py](../../analysis/results/figures.py). Without one, the figure uses the full label. A listed category that no run has is left out of the tables and of the question counts. When the runs of one dataset have a category and those of another do not, the question counts give the other dataset 0.

## Checking the category

1. Run `pytest tests/contracts`. It needs no GPU and no model, and it reads the live registry. It checks that the category is registered, that its label and class name are unique, that its flags name a supported kind, and that its texts name no other category. It also checks that the writer's answer becomes questions of the right class and kind that load back from a question file. Each failure names the category and what to fix.
2. Run `pytest tests/test_pipeline.py`, which takes every registered category through the generation and the benchmark with fake models ([TESTING.md](../TESTING.md)).
3. Run a small generation of the new category on one database, and check whether its questions survive validation, in particular Stage 9.

The command below starts from the paper's BIRD protocol file and your machine file ([configs/README.md](../../configs/README.md)). It generates only the new category, on one database, with two candidates per model and recipe:

```bash
python do_question_generation.py \
  --config configs/paper/generation_bird.toml \
  --machine my_machine.toml \
  --categories MyCategory \
  --db_ids california_schools \
  --n_samples 2 \
  --intermediate_results_folder outputs/checkpoints/my_category \
  --output_path outputs/question_generation/my_category.json
```

`--categories` chooses which categories are generated. Validation still uses the whole taxonomy, so Stage 9 compares each new question with every other category of its kind whose questions in the run take the same shape (evidence, hidden knowledge, reference SQL, pair). A category without questions in the run takes the shape of the questions that its own `get_question` builds, so the comparison is the same as in a run of every category. A judge's vote for the competitor counts only if it repeats with the two categories shown in the other order. This comparison shows whether the new category overlaps an existing one.

`--limit_categories` also restricts that comparison to the categories listed in `--categories`. A category listed alone then has no competitor and passes Stage 9 without any comparison. Use `--limit_categories` only when the listed categories are the whole taxonomy that you want to study.

If the category behaves as expected in the generation, run the full generation and then the benchmark.

## Effect on comparisons with the paper

The category definitions and examples appear in the tested systems' prompts, so a changed taxonomy changes what the systems are asked. The analysis cannot see this change: it puts your result files in one table with the paper's when their settings match, and warns only that the code versions differ ([REPRODUCIBILITY.md](../REPRODUCIBILITY.md#comparing-runs-with-the-papers)). Compare such runs with care, because the questions and the prompts are not the paper's.
