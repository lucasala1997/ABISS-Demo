"""Tests of do_interaction.py and its conditions: the category uses, the taxonomy, the model names, the backend
options and the sampling files, which need no model, the oracle-knowledge condition, and the user name that a
council path gives."""
import json
import os

import pytest

from benchmarks.benchmark import ORACLE_CLARIFICATION_QUESTION
from categories import AnswerableWithoutEvidenceCategory, ImproperQuestionCategory, LexicalVaguenessCategory
from dataset_dataclasses.benchmark import CategoryUse, RelevancyLabel, SystemResponse
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle
from categories import categories_by_class_names
from do_interaction import check_question_categories, parse_args, resolve_category_uses, sampling_override_files
from tests.helpers.benchmark import ScriptedSystem, make_benchmark, make_question
from tests.helpers.pipeline import entry_point_world, fake_backend, run_entry_point
from tests.helpers.pipeline import entry_point_run  # noqa: F401
from utils.model_configs import DEFAULT_SAMPLING_OVERRIDES as PAPER_FILE

REQUIRED = ["--db_name", "tiny", "--db_root_path", "/databases", "--question_path", "questions.json",
            "--model_names", "/models/council", "--system_models", "/models/system", "--output_paths", "out.json"]


def test_a_category_use_named_twice_is_refused():
    """A repeated use would run and count every conversation twice."""
    assert resolve_category_uses(["predicted", "ground_truth"]) == [CategoryUse.PREDICTED, CategoryUse.GROUND_TRUTH]
    with pytest.raises(ValueError, match="twice"):
        resolve_category_uses(["predicted", "PREDICTED"])


def test_a_category_is_named_with_or_without_its_suffix():
    """--categories takes a class name with or without "Category", and refuses a name of no class."""
    found = categories_by_class_names(["LexicalVagueness", "ImproperQuestionCategory"])
    assert [type(category) for category in found] == [LexicalVaguenessCategory, ImproperQuestionCategory]
    with pytest.raises(ValueError, match="not found"):
        categories_by_class_names(["NoSuchCategory"])


def test_a_question_outside_the_taxonomy_is_refused():
    """In Predicted mode a system chooses among --categories only, so such a question could never be classified right."""
    question = Question("shop", "Tell me a joke.", None, None, ImproperQuestionCategory(),
                        QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE, question_id="q_improper")
    check_question_categories([question], [ImproperQuestionCategory(), AnswerableWithoutEvidenceCategory()])
    with pytest.raises(ValueError, match="ImproperQuestionCategory"):
        check_question_categories([question], [AnswerableWithoutEvidenceCategory()])


def test_the_oracle_condition_accepts_the_use_in_any_case():
    """Parsing reads the uses in lower case, so the oracle check must compare them that way too."""
    args, _ = parse_args(REQUIRED + ["--oracle_knowledge", "--max_steps", "1", "--category_uses", "GROUND_TRUTH"])
    assert args.oracle_knowledge
    with pytest.raises(SystemExit):
        parse_args(REQUIRED + ["--oracle_knowledge", "--max_steps", "1", "--category_uses", "predicted"])


@pytest.mark.parametrize("flags, refused", [
    (["--model_names", "gpt-oss-120b"], "--model_names"),
    (["--feedback_models", "gpt-oss-120b"], "--feedback_models"),
    (["--system_models", "Qwen2.5-7B-Instruct"], "--system_models"),
    (["--system_models", "served-model", "--system_backend", "openai_compatible",
      "--api_base_url", "http://localhost:8000/v1"], None),
    (["--system_models", "my-rules", "--system_class", "my_system.py:MySystem"], None),
], ids=["council", "graders", "system-on-vllm", "system-behind-an-api", "plugin-name"])
def test_a_bare_model_name_that_is_no_folder_stops_the_parse(flags, refused, capsys):
    """A vLLM model is a local folder or a hub id, so a bare name such as a protocol file's council name
    without models_dir stops the run before any model loads; a model behind an API and a plug-in's
    name are bare names by design."""
    if refused is None:
        parse_args(REQUIRED + flags)
        return
    with pytest.raises(SystemExit):
        parse_args(REQUIRED + flags)
    assert f"{refused}: " in capsys.readouterr().err


def test_a_machine_files_api_settings_leave_a_vllm_run_alone(tmp_path, capsys):
    """A machine file serves the launches of every backend, so its transport settings do not stop a vLLM run;
    the same option given on the command line of a vLLM run has no effect and is refused."""
    machine = tmp_path / "machine.toml"
    machine.write_text("[benchmark]\napi_max_concurrency = 16\n")
    args, _ = parse_args(REQUIRED + ["--machine", str(machine)])
    assert args.system_backend == "vllm" and args.api_max_concurrency == 16
    with pytest.raises(SystemExit):
        parse_args(REQUIRED + ["--api_max_concurrency", "16"])
    assert "needs an API backend" in capsys.readouterr().err


@pytest.mark.parametrize("flags, on_api, expected", [
    ([], False, (PAPER_FILE, PAPER_FILE)),
    (["--sampling_overrides", "council.json"], False, ("council.json", "council.json")),
    ([], True, (PAPER_FILE, None)),
    (["--sampling_overrides", "council.json"], True, ("council.json", None)),
    (["--system_sampling_overrides", "system.json"], False, (PAPER_FILE, "system.json")),
    (["--system_sampling_overrides", "system.json"], True, (PAPER_FILE, "system.json")),
], ids=["vllm", "vllm-council-file", "api", "api-council-file", "vllm-system-file", "api-system-file"])
def test_the_tested_systems_take_their_own_sampling_file(flags, on_api, expected):
    """A file for the tested systems never replaces the council's values, and a system behind an API takes no file
    unless the command names one for it."""
    args, _ = parse_args(REQUIRED + flags)
    assert sampling_override_files(args, on_api) == expected


def test_a_council_path_with_a_trailing_slash_gives_the_folder_name_as_the_user_name(entry_point_run):
    run = entry_point_run
    argv = run.argv("slash")
    argv[argv.index(run.council)] = run.council + "/"
    run_entry_point("do_interaction.py", argv, fake_backend(entry_point_world()))
    with open(run.outputs("slash")[0]) as f:
        assert json.load(f)["user_name"] == os.path.basename(run.council)


# --- The oracle-knowledge condition -------------------------------------------------------------

def _ambiguous_pair() -> list:
    from categories.lexical_vagueness import LexicalVaguenessCategory
    from dataset_dataclasses.question import QuestionDifficulty, QuestionStyle, QuestionUnanswerable
    return [QuestionUnanswerable(db_id="db", question="Which items are expensive?", evidence=None, sql=f"SELECT {k}",
                                 category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                 question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=f"Above {k} euros.",
                                 is_solvable=True, ambiguity_group_id="g1", question_id=f"q{k}")
            for k in (5, 50)]


class SilentUser:
    """A simulated user that the oracle condition must never call."""
    agent_name = "user"
    models: list = []

    def get_response_staged(self, *args, **kwargs):
        raise AssertionError("The oracle-knowledge condition called the simulated user.")


class TestOracleKnowledge:
    """Each oracle conversation starts with one completed turn whose answer is the meaning's hidden
    knowledge, and the system answers in its final turn without the simulated user."""

    def test_conversations_start_with_the_completed_turn_and_end_at_the_final_turn(self):
        pair = _ambiguous_pair()
        system = ScriptedSystem("sys", {1: SystemResponse(system_sql="SELECT 1")}, max_steps=1)
        [(results, _)] = make_benchmark([system], SilentUser(), max_steps=1, oracle_knowledge=True).run(questions=pair)
        assert [step for step, _ in system.calls] == [1]
        for conversation, question in zip(results.conversations, pair):
            first = conversation.interactions[0]
            assert first.system_response.system_question == ORACLE_CLARIFICATION_QUESTION
            assert (first.user_response, first.relevance) == (question.hidden_knowledge, RelevancyLabel.RELEVANT)
            assert len(conversation.interactions) == 2 and conversation.predicted_sql == "SELECT 1"
        assert results.run_metadata["oracle_knowledge"] is True

    def test_the_condition_refuses_other_settings_and_other_questions(self):
        system = ScriptedSystem("sys", {1: SystemResponse(system_sql="SELECT 1")}, max_steps=3)
        with pytest.raises(ValueError, match="max_steps 1"):
            make_benchmark([system], SilentUser(), max_steps=3, oracle_knowledge=True)
        runner = make_benchmark([system], SilentUser(), max_steps=1, oracle_knowledge=True)
        with pytest.raises(ValueError, match="only ambiguous questions"):
            runner.run(questions=[make_question("How many items?")])
