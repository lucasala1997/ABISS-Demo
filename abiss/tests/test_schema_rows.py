"""The sample rows per table in the generation's schema prompts (do_question_generation.py --schema_rows).

The paper's runs showed 5 rows. The option sets the number for every generation prompt that shows the
schema (writers, challengers and judges), and its default must render every prompt as the paper's runs did.
"""
from dataclasses import replace
from pathlib import Path
import re
import sqlite3

import pytest

from categories import get_all_categories
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from dataset_dataclasses.question import (Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable,
                                          get_all_question_difficulties, get_all_question_styles)
from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from generators.prompts.sql_prompt import SQLGenerationResponse, get_sql_generation_prompt
from generators.checkpoint import prepare_run_folder
from generators.generator import Generator
from generators.prompts.generator_prompt import get_generation_prompt
from tests.helpers.generation import OUTSIDE_WRITER, ScriptedModel
from tests.helpers.pipeline import PipelineWorld, build_model_folders, build_shop_database, fake_backend, run_entry_point
from validators.category_consistency import CategoryConsistency
from validators.prompts.category_conformance_prompt import get_category_conformance_prompt
from validators.prompts.category_consistency_prompt import CategoryConsistencyResponse, get_category_consistency_prompt
from validators.prompts.feedback_quality_check_prompt import get_feedback_quality_check_prompt
from validators.prompts.sql_judge_prompt import (
    GTSatisfactionResponse, get_gt_satisfaction_prompt, get_unsolvability_judge_prompt,
)
from validators.prompts.style_conformance_prompt import get_style_conformance_prompt
from validators.unsolvability_verification import UnsolvabilityVerification

# The model-calling stages that the CPU pipeline's fake council reaches
PIPELINE_STAGES = {"question_generation", "sql_generation", "category_conformance", "gt_satisfaction",
                   "evidence_necessity", "information_sufficiency", "unsolvability_verification_challenger",
                   "feedback_quality_check", "category_consistency", "style_conformance"}


@pytest.fixture
def large_db(tmp_path) -> DBDataset:
    """A database 'shop' whose tables hold more than five rows, so that the limit shows."""
    db_dir = tmp_path / "root" / "shop"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "shop.sqlite")
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price INTEGER)")
    conn.executemany("INSERT INTO items (name, price) VALUES (?, ?)", [(f"item {i}", i) for i in range(8)])
    conn.commit()
    conn.close()
    dataset = DBDataset(db_root_path=str(tmp_path / "root"), db_name="test")
    yield dataset
    dataset.close_connections()


def rows_shown(prompt: str) -> set[int]:
    """The sample-row counts that a prompt's schema shows, one per table."""
    return {int(n) for n in re.findall(r"(\d+) example rows:", prompt)}


def answerable() -> Question:
    return Question(db_id="shop", question="Which items exist?", evidence=None, sql="SELECT name FROM items",
                    category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                    question_difficulty=QuestionDifficulty.SIMPLE, generator_model=OUTSIDE_WRITER)


def vague() -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question="Which items are expensive?", evidence=None,
                                sql="SELECT name FROM items WHERE price > 5", category=LexicalVaguenessCategory(),
                                question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE,
                                hidden_knowledge="Above 5.", is_solvable=True, ambiguity_group_id="g1",
                                generator_model=OUTSIDE_WRITER)


def unanswerable() -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question="What colour is each item?", evidence=None, sql=None,
                                category=MissingSchemaEntitiesCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE,
                                hidden_knowledge="The table has no colour column.", is_solvable=False,
                                generator_model=OUTSIDE_WRITER)


def every_prompt(large_db: DBDataset, **rows) -> dict[str, str]:
    """Every generation prompt that shows the schema, with the given schema_rows or the default."""
    category = AnswerableWithoutEvidenceCategory()
    categories = get_all_categories()
    return {
        "writer, Phase 1": get_generation_prompt(db=large_db, category=category, db_id="shop",
                                                 question_style=QuestionStyle.FORMAL,
                                                 question_difficulty=QuestionDifficulty.SIMPLE, **rows),
        "writer, Phase 2, and challengers": get_sql_generation_prompt(large_db, "shop", "Which items exist?", **rows),
        "Stage 3": get_category_conformance_prompt(large_db, [answerable()], **rows),
        "Stage 4": get_gt_satisfaction_prompt(large_db, answerable(), **rows),
        "Stage 7 judge": get_unsolvability_judge_prompt(large_db, replace(unanswerable(), sql="SELECT name FROM items"), **rows),
        "Stage 8": get_feedback_quality_check_prompt(large_db, unanswerable(), **rows),
        "Stage 9": get_category_consistency_prompt(large_db, categories[0], categories[1], [vague()], **rows),
        "Stage 10": get_style_conformance_prompt(large_db, answerable(), **rows),
    }


def test_the_default_is_the_papers_five_rows(large_db):
    # The default must render every prompt as the paper's runs did
    assert SCHEMA_ROWS == 5
    default, explicit = every_prompt(large_db), every_prompt(large_db, schema_rows=5)
    for name in default:
        assert default[name] == explicit[name], name
        assert rows_shown(default[name]) == {5}, name


@pytest.mark.parametrize("rows", [0, 2])
def test_every_generation_prompt_follows_schema_rows(large_db, rows):
    # No prompt may keep a fixed number of rows
    for name, prompt in every_prompt(large_db, schema_rows=rows).items():
        assert rows_shown(prompt) == ({rows} if rows else set()), name


def test_the_pipeline_passes_schema_rows_to_every_stage(tmp_path):
    # Through the entry point, every model-calling stage that the fake council reaches sees 2 rows
    *council, _ = build_model_folders(tmp_path / "models", 4)
    db_root = build_shop_database(tmp_path / "databases")
    world = PipelineWorld()
    seen: dict[str, set[int]] = {}

    class Recorder(fake_backend(world)):
        def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
            for conversation in self.as_conversations(prompts):
                text = "\n".join(message["content"] for message in conversation)
                seen.setdefault(self._log_tag, set()).update(rows_shown(text))
            return super().answer_batch(prompts, constraints, retry_index, sample_index)

    output = tmp_path / "out" / "questions.json"
    output.parent.mkdir()
    run_entry_point("do_question_generation.py",
                    ["--db_name", "tiny", "--db_root_path", str(db_root), "--model_names", *council,
                     "--styles", get_all_question_styles()[0].value,
                     "--difficulties", get_all_question_difficulties()[0].value,
                     "--intermediate_results_folder", str(tmp_path / "out" / "run"), "--output_path", str(output),
                     "--schema_rows", "2"], Recorder)
    assert PIPELINE_STAGES <= set(seen)
    for stage in PIPELINE_STAGES:
        assert seen[stage] == {2}, stage


def test_stage_7_judges_and_stage_9_confirmation_follow_schema_rows(large_db):
    # The two prompts that the pipeline's fakes never reach
    def challenger_then_judge(call, text, constraint):
        if constraint is SQLGenerationResponse:
            return SQLGenerationResponse(sql="SELECT name FROM items")
        return GTSatisfactionResponse(answer="No")
    model = ScriptedModel("m1", challenger_then_judge)
    UnsolvabilityVerification(large_db, [model], schema_rows=2).validate([unanswerable()])
    challenger_prompts, judge_prompts = model.calls
    assert judge_prompts and all(rows_shown(p) == {2} for p in challenger_prompts + judge_prompts)

    first_shown = ScriptedModel("m1", lambda call, text, constraint: CategoryConsistencyResponse(answer="A"))
    CategoryConsistency(large_db, [first_shown], get_all_categories(), schema_rows=2).validate([vague(), replace(
        vague(), hidden_knowledge="Above 7.", sql="SELECT name FROM items WHERE price > 7")])
    first, swapped = first_shown.calls
    assert swapped and all(rows_shown(p) == {2} for p in first + swapped)


def generator(large_db: DBDataset, folder: Path, **rows) -> Generator:
    return Generator(db=large_db, writer_models=[], council_models=[ScriptedModel("m1", lambda call, text, constraint: None)],
                     competitor_categories=[], n_samples=1, seed=42, intermediate_results_folder=str(folder), **rows)


def run_settings(generator: Generator) -> dict:
    return generator.run_settings(["shop"], [], [QuestionStyle.FORMAL], [QuestionDifficulty.SIMPLE])


def test_the_run_settings_record_schema_rows(large_db, tmp_path):
    plain = run_settings(generator(large_db, tmp_path / "run"))
    assert plain["schema_rows"] == SCHEMA_ROWS
    assert run_settings(generator(large_db, tmp_path / "run", schema_rows=2)) == {**plain, "schema_rows": 2}


def test_a_resume_with_other_schema_rows_is_refused(large_db, tmp_path):
    # One run cannot mix two views of the data
    folder = tmp_path / "run"
    prepare_run_folder(str(folder), run_settings(generator(large_db, folder)), resume=False)
    two_rows = generator(large_db, folder, schema_rows=2)
    with pytest.raises(ValueError, match="schema_rows"):
        two_rows.start_run(run_settings(two_rows), resume=True)
