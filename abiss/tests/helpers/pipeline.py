"""Run the two entry points end to end on the CPU with one fake model backend.

The entry points build every model through models.model_vllm.ModelVLLM. run_entry_point
replaces that class with a fake and runs the script as __main__, so no production code
changes for the test. The fake answers every request with a valid response chosen by the
request's response model and by the stage the model works in:

- as a question writer it fills every text field with a new text, and it writes SQL that
  runs on the 'shop' database, with a template of its own and rows that differ between
  the two meanings of an ambiguous question;
- as a council member it accepts every question but one meaning of the first ambiguous
  question, which it rejects in the satisfaction stage, so that its partner is removed with
  it. It writes a challenger SQL that matches nothing except in Stage 6, where
  it reaches the reference, rejects every attempt of the unsolvability stage, and prefers
  the question's own category;
- as a tested system it asks one clarification question, then gives the writer's SQL or,
  for a question without SQL, a feedback;
- as a simulated user it labels and answers, each member with its own answer, so that
  the reply shows which drawn member answered; as a feedback grader it says Yes.

The writers and the council share a PipelineWorld that remembers what was written, so
that a council member can find a question's reference SQL and category label.
"""
import json
import os
import re
import runpy
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import BaseModel

from tests.helpers.vllm_stub import install_vllm_stub
from agents.prompts.system_response_prompt import SystemAction, SystemFinalAction
from categories import AnswerableWithoutEvidenceCategory, ImproperQuestionCategory
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from generators.prompts.sql_prompt import SQLGenerationResponse
from models.model import ConstrainedAnswer, Model
from tests.helpers.models import FakeModel
from users.prompts.user_answer_prompt import UserAnswerModel
from users.prompts.user_label_prompt import UserClassifyAnswerable, UserClassifySolvable
from utils.model_configs import MODEL_ENGINE_SETTINGS
from validators.prompts.category_consistency_prompt import CategoryConsistencyResponse
from validators.prompts.sql_judge_prompt import GTSatisfactionResponse

CODE_DIR: Path = Path(__file__).resolve().parents[2]

# The line that shows a category's label in every prompt (utils/prompt_utils.py)
_LABEL_LINE = re.compile(r"\*\*Category:\*\* (.+)\n")
# Thresholds over the shop prices 3, 7 and 9: three different, non-empty sets of rows
_PRICE_THRESHOLDS: tuple[int, ...] = (0, 5, 8)
# One answer per council member, so that a reply shows which drawn member wrote it
_USER_ANSWERS: tuple[str, ...] = ("The last six months.", "Only this year.", "The last twelve months.")


def build_shop_database(root: Path) -> Path:
    """Write the 'shop' database, one table of three items, under root/shop/shop.sqlite."""
    db_dir = root / "shop"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "shop.sqlite")
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price INTEGER)")
    conn.executemany("INSERT INTO items (name, price) VALUES (?, ?)", [("apple", 3), ("pear", 7), ("plum", 9)])
    conn.commit()
    conn.close()
    return root


def build_model_folders(root: Path, count: int) -> list[str]:
    """Make count model folders named after models of the engine-settings table, each with a generation config.

    The entry points accept only models listed in MODEL_ENGINE_SETTINGS, and they read each
    model's sampling values from its generation_config.json.
    """
    names = sorted(MODEL_ENGINE_SETTINGS)
    assert len(names) >= count, f"The engine-settings table lists {len(names)} models, the test needs {count}."
    folders = []
    for name in names[:count]:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "generation_config.json").write_text(json.dumps({"temperature": 1.0}))
        folders.append(str(folder))
    return folders


@dataclass
class PipelineWorld:
    """What the fake writers wrote in one run, shared by every fake model of that run.

    stop_in_stage makes the first call in that stage raise, as a crashed engine would, so
    that a test can resume the run.
    """
    counter: int = 0
    texts: list[str] = field(default_factory=list)
    label_of: dict[str, str] = field(default_factory=dict)  # written text -> category label of its prompt
    sql_of: dict[tuple[str, ...], str] = field(default_factory=dict)  # texts of an SQL prompt -> the SQL written
    members: dict[str, int] = field(default_factory=dict)  # model name -> its place in the council
    rejected_meaning: str | None = None  # the hidden knowledge of the first meaning of the first ambiguous answer
    stop_in_stage: str | None = None

    def named(self, prompt: str) -> tuple[str, ...]:
        """The written texts that the prompt shows, in the order they were written."""
        return tuple(text for text in self.texts if text in prompt)

    def question_text(self, prompt: str) -> str | None:
        """The written question that the prompt shows, if any."""
        return next((text for text in self.texts if text.startswith("question ") and text in prompt), None)


def fake_backend(world: PipelineWorld) -> type[Model]:
    """Return a Model class with ModelVLLM's constructor that answers every request as the module docstring says."""

    class FakeBackend(FakeModel):
        def __init__(self, model_name, sampling_kwargs=None, model_kwargs=None, copy_max_tokens=None, **_):
            super().__init__(model_name, sampling_kwargs)
            self.model_kwargs = model_kwargs
            world.members.setdefault(model_name, len(world.members))

        def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
            if world.stop_in_stage is not None and self._log_tag == world.stop_in_stage:
                world.stop_in_stage = None
                raise RuntimeError(f"the engine stopped in stage {self._log_tag}")
            samples = 1 if sample_index is not None else (self.sampling_kwargs or {}).get("n", 1)
            texts = ["\n".join(message["content"] for message in conversation)
                     for conversation in self.as_conversations(prompts)]
            return [ConstrainedAnswer(response=self._respond(text, constraint), status="copied", free_answer=None,
                                      forced_closure=False)
                    for text, constraint in zip(texts, constraints) for _ in range(samples)]

        def _respond(self, prompt: str, constraint: type[BaseModel]) -> BaseModel:
            stage = self._log_tag
            if stage == "question_generation":
                return self._write_question(prompt, constraint)
            if constraint is SQLGenerationResponse:
                return self._write_sql(prompt, stage)
            if constraint is GTSatisfactionResponse:
                rejected = stage == "unsolvability_verification" or (
                    stage == "gt_satisfaction" and world.rejected_meaning is not None and world.rejected_meaning in prompt)
                return constraint(answer="No" if rejected else "Yes")
            if constraint is CategoryConsistencyResponse:
                own = world.label_of[world.named(prompt.split("## Category A", 1)[0])[0]]
                label_a = _LABEL_LINE.search(prompt.split("## Category A", 1)[1]).group(1)
                return constraint(answer="A" if label_a == own else "B")
            if constraint.__name__ == "CategoryClassificationResponse":
                labels = constraint.model_fields["category"].annotation.__args__
                question = world.question_text(prompt)
                own = world.label_of.get(question) if question else None
                return constraint(category=own if own in labels else labels[0])
            if constraint is SystemAction:
                return constraint.model_validate({"system_question": "Which items do you mean?", "system_sql": None,
                                                  "system_feedback": None})
            if constraint is SystemFinalAction:
                question = world.question_text(prompt)
                sql = next((s for texts, s in world.sql_of.items() if question in texts), None) if question else None
                return constraint.model_validate({"system_sql": sql, "system_feedback": None} if sql else
                                                 {"system_sql": None,
                                                  "system_feedback": "The database does not hold that information."})
            if issubclass(constraint, UserClassifySolvable):
                return constraint(relevancy="Relevant", node_ids=[])
            if issubclass(constraint, UserClassifyAnswerable):
                return constraint(relevancy="Technical", node_ids=[])
            if constraint is UserAnswerModel:
                return constraint(answer=_USER_ANSWERS[world.members[self.model_name] % len(_USER_ANSWERS)])
            # The remaining requests are judgments with one field: Yes for the yes/no judges of
            # generation and the feedback graders
            [(name, info)] = constraint.model_fields.items()
            values = getattr(info.annotation, "__args__", ("Yes",))
            return constraint(**{name: "Yes" if "Yes" in values else values[0]})

        def _write_question(self, prompt: str, constraint: type[BaseModel]) -> BaseModel:
            world.counter += 1
            label = _LABEL_LINE.search(prompt).group(1)
            fields = {name: f"{name} {world.counter}." for name in constraint.model_fields}
            for text in fields.values():
                world.texts.append(text)
                world.label_of[text] = label
            # An answer with two hidden knowledges holds the two meanings of an ambiguous question
            meanings = [text for name, text in fields.items() if name.startswith("hidden_knowledge")]
            if len(meanings) > 1 and world.rejected_meaning is None:
                world.rejected_meaning = meanings[0]
            return constraint(**fields)

        def _write_sql(self, prompt: str, stage: str | None) -> SQLGenerationResponse:
            if stage == "sql_generation":
                world.counter += 1
                # The alias gives each SQL its own template, the threshold its own rows
                threshold = _PRICE_THRESHOLDS[world.counter % len(_PRICE_THRESHOLDS)]
                sql = f"SELECT name AS c{world.counter} FROM items WHERE price > {threshold}"
                world.sql_of[world.named(prompt)] = sql
                return SQLGenerationResponse(sql=sql)
            if stage == "information_sufficiency":
                return SQLGenerationResponse(sql=world.sql_of.get(world.named(prompt), "SELECT 1"))
            return SQLGenerationResponse(sql="SELECT 1")

    return FakeBackend


class RefusingBackend:
    """A model class that fails when it is built, for tests of the checks that must run before any model loads."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("a model was built")


def run_entry_point(script: str, argv: list[str], backend: type[Model]) -> None:
    """Run do_question_generation.py or do_interaction.py as __main__, with backend in place of ModelVLLM.

    The run logs are those that the test sets: tests/conftest.py unsets both log variables
    for every test.
    """
    install_vllm_stub()
    import models.model_vllm
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models.model_vllm, "ModelVLLM", backend)
        patch.setattr(sys, "argv", [script, *argv])
        patch.chdir(CODE_DIR)
        runpy.run_path(os.path.join(CODE_DIR, script), run_name="__main__")


# --- A benchmark of two fake systems on the shop database, run through do_interaction.py ---

ANSWERED_SQL = "SELECT name FROM items WHERE price > 5"


@dataclass
class EntryPointRun:
    """A benchmark of two fake systems on two questions of the shop database, run through do_interaction.py."""
    root: Path
    db_root: Path
    question_file: Path
    council: str
    systems: list[str]

    def argv(self, name: str) -> list[str]:
        """The launcher's arguments for the run `name`: its own output files and intermediate folder, and --resume."""
        return ["--db_name", "tiny", "--db_root_path", str(self.db_root), "--question_path", str(self.question_file),
                "--model_names", self.council, "--system_models", *self.systems,
                "--output_paths", *self.outputs(name), "--max_steps", "0", "--category_uses", "ground_truth",
                "--intermediate_results_folder", str(self.root / name / "intermediate"), "--resume"]

    def outputs(self, name: str) -> list[str]:
        return [str(self.root / name / "results" / f"system_{index}.json") for index in range(len(self.systems))]


@pytest.fixture
def entry_point_run(tmp_path) -> EntryPointRun:
    council, *systems = build_model_folders(tmp_path / "models", 3)
    questions = [Question("shop", "question 1.", None, ANSWERED_SQL, AnswerableWithoutEvidenceCategory(),
                          QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE, question_id="q_answerable"),
                 QuestionUnanswerable("shop", "Which item is the nicest?", None, None, ImproperQuestionCategory(),
                                      QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE, question_id="q_unanswerable",
                                      hidden_knowledge="Taste is not in the database.", is_solvable=False)]
    question_file = tmp_path / "questions.json"
    question_file.write_text(json.dumps([question.to_dict() for question in questions]))
    return EntryPointRun(tmp_path, build_shop_database(tmp_path / "databases"), question_file, council, systems)


def entry_point_world() -> PipelineWorld:
    """The fake systems answer the answerable question with ANSWERED_SQL and the other with feedback."""
    world = PipelineWorld()
    world.texts.append("question 1.")
    world.sql_of[("question 1.",)] = ANSWERED_SQL
    return world
