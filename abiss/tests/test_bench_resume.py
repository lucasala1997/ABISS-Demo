"""Tests for the checkpoints and resumes of the benchmark loop.

A run that stops resumes from its intermediate folder and must give the result of an
uninterrupted run: no council result is repeated or lost, and every record of the systems
and of the simulated user reaches the result and tracking files. A resume is refused when
the questions, the protocol or the checkpoint format differ from the run's earlier attempts;
a change of the code, the libraries or the input files only gives a warning. A fresh run
never writes into another run's folder.
"""
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

import benchmarks.benchmark as benchmark_module
from benchmarks import run_setup
from benchmarks.benchmark import Benchmark
from benchmarks.checkpoint import (
    CHECKPOINT_FORMAT_VERSION, LATEST_CHECKPOINT_FILENAME, check_resume_metadata, latest_checkpoint_phase,
    write_checkpoint,
)
from benchmarks.run_setup import write_outputs
from utils.run_records import tracking_path_for
from categories import (
    AnswerableWithEvidenceCategory, AnswerableWithoutEvidenceCategory, ImproperQuestionCategory, LexicalVaguenessCategory,
)
from dataset_dataclasses.benchmark import CategoryUse, Conversation, SystemResponse
from dataset_dataclasses.council_tracking import (
    AnswerTryRecord, BenchmarkTrackingReport, UserTurnRecord, UserAnswerRecord,
    UserLabelRecord,
)
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from evaluators.evaluator import Evaluator
from evaluators.feedback import FEEDBACK_STAGE, Feedback
from evaluators.execution_accuracy import ExecutionAccuracy
from tests.helpers.benchmark import (
    AnsweringUser, DummyDBDataset, ScriptedSystem, FakeGrader, make_benchmark, make_question, make_unanswerable, ask_then_answer,
)
from tests.helpers.pipeline import PipelineWorld, RefusingBackend, entry_point_world, fake_backend, run_entry_point
from tests.pipeline_checks import check_benchmark_outputs
from tests.helpers.pipeline import entry_point_run  # noqa: F401
from tests.helpers.prompts import STUB_DB
from tests.helpers.users import FakeCouncilModel, says, technical
from users.answer_check import EMPTY_SCHEMA
from users.simulated_user import SimulatedUser


def _sql_system(name: str = "system-a") -> ScriptedSystem:
    return ScriptedSystem(name, {0: SystemResponse(system_sql="SELECT 1")}, max_steps=0)


# ---------------------------------------------------------------------------
# What a resume refuses
# ---------------------------------------------------------------------------

def test_resume_refuses_other_questions(tmp_path):
    folder = str(tmp_path / "intermediate")
    make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run([make_question("Question A")],
                                                                   intermediate_results_folder=folder)

    with pytest.raises(ValueError, match="questions_sha256"):
        make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run(
            [make_question("Question B")], intermediate_results_folder=folder, resume=True)


def test_resume_refuses_a_checkpoint_of_another_format_version(tmp_path):
    folder = tmp_path / "intermediate"
    questions = [make_question("Question A")]
    make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run(questions, intermediate_results_folder=str(folder))

    latest_path = folder / LATEST_CHECKPOINT_FILENAME
    checkpoint = json.loads(latest_path.read_text())
    checkpoint["format_version"] = CHECKPOINT_FORMAT_VERSION - 1
    latest_path.write_text(json.dumps(checkpoint))

    with pytest.raises(ValueError, match="Unsupported checkpoint format version"):
        make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run(
            questions, intermediate_results_folder=str(folder), resume=True)


def test_the_ex_status_and_time_survive_the_result_record():
    # The record reaches the checkpoint and the result file only through to_dict and from_dict
    conversation = Conversation(question=make_question("A"), category_use=CategoryUse.GROUND_TRUTH, interactions=[],
                                predicted_sql="SELECT 1", solved=False, ex_status="timeout", ex_seconds=3.04)

    loaded = Conversation.from_dict(json.loads(json.dumps(conversation.to_dict())))

    assert (loaded.ex_status, loaded.ex_seconds) == ("timeout", 3.04)


def test_fresh_run_refuses_a_folder_that_holds_a_checkpoint(tmp_path):
    folder = str(tmp_path / "intermediate")
    make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run([make_question("A")], intermediate_results_folder=folder)

    with pytest.raises(ValueError, match="already holds a checkpoint"):
        make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run([make_question("A")],
                                                                       intermediate_results_folder=folder)


def test_a_resume_without_a_checkpoint_starts_from_the_beginning_with_a_warning(tmp_path, caplog):
    # A resume of a folder without a checkpoint, such as a mistyped folder, says that it starts
    # a new run; a resume of a folder with a checkpoint says nothing of the kind
    folder = str(tmp_path / "intermediate")
    questions = [make_question("A")]

    results, _ = make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run(
        questions, intermediate_results_folder=folder, resume=True)[0]

    assert results.conversations[0].predicted_sql == "SELECT 1"
    warnings = [message for message in caplog.messages if "No checkpoint to resume" in message]
    assert len(warnings) == 1 and folder in warnings[0]

    caplog.clear()
    make_benchmark([_sql_system()], AnsweringUser(), max_steps=0).run(
        questions, intermediate_results_folder=folder, resume=True)
    assert not any("No checkpoint to resume" in message for message in caplog.messages)


def test_a_resume_after_a_code_change_continues_with_a_warning(tmp_path, caplog):
    # Both attempts stay in the result's record, so a reader sees that two code versions ran
    folder = str(tmp_path / "intermediate")
    questions = [make_question("A")]
    environment = {"git": {"commit": "abc", "diff_sha256": "d0"}, "library_versions": {"vllm": "0.32.0"},
                   "sqlite_version": "3.45.0", "gpus": ["4 x H100"]}
    first = make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1, raise_on_step=1)],
                       AnsweringUser(), max_steps=1, attempt_info=environment)
    with pytest.raises(RuntimeError):
        first.run(questions, intermediate_results_folder=folder)

    changed = {**environment, "git": {"commit": "def", "diff_sha256": "d0"}, "gpus": ["2 x H200"]}
    resumed = make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1)], AnsweringUser(),
                         max_steps=1, attempt_info=changed)
    results, _ = resumed.run(questions, intermediate_results_folder=folder, resume=True)[0]

    assert results.conversations[0].predicted_sql == "SELECT 'a'"
    assert [attempt["git"]["commit"] for attempt in results.run_metadata["attempts"]] == ["abc", "def"]
    warnings = [message for message in caplog.messages if "environment changed" in message]
    assert len(warnings) == 1 and "'abc'" in warnings[0] and "gpus" not in warnings[0]


# ---------------------------------------------------------------------------
# What a resume keeps
# ---------------------------------------------------------------------------

def test_systems_with_the_same_name_keep_separate_checkpoints(tmp_path):
    # A system is named after its model's folder, so two model paths can give one name
    folder = str(tmp_path / "intermediate")
    questions = [make_question("A")]

    first = make_benchmark([ScriptedSystem("same", ask_then_answer("one"), max_steps=1),
                        ScriptedSystem("same", ask_then_answer("two"), max_steps=1, raise_on_step=1)],
                       AnsweringUser(), max_steps=1)
    with pytest.raises(RuntimeError, match="system failure at step 1"):
        first.run(questions, intermediate_results_folder=folder)

    resumed = make_benchmark([ScriptedSystem("same", ask_then_answer("one"), max_steps=1),
                          ScriptedSystem("same", ask_then_answer("two"), max_steps=1)], AnsweringUser(), max_steps=1)
    (results_one, _), (results_two, _) = resumed.run(questions, intermediate_results_folder=folder, resume=True)

    assert [str(i.system_response) for i in results_one.conversations[0].interactions] == ["clarify-one", "SELECT 'one'"]
    assert [str(i.system_response) for i in results_two.conversations[0].interactions] == ["clarify-two", "SELECT 'two'"]
    assert results_one.run_metadata["system_key"] == "0:same"
    assert results_two.run_metadata["system_key"] == "1:same"


def test_system_records_and_attempts_survive_a_resume(tmp_path):
    folder = str(tmp_path / "intermediate")
    questions = [make_question("A"), make_question("B")]

    first = make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1, raise_on_step=1,
                                       keep_records=True)],
                       AnsweringUser(), max_steps=1, attempt_info={"attempt": 1})
    with pytest.raises(RuntimeError):
        first.run(questions, intermediate_results_folder=folder)

    resumed = make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1, keep_records=True)],
                         AnsweringUser(), max_steps=1, attempt_info={"attempt": 2})
    results, _ = resumed.run(questions, intermediate_results_folder=folder, resume=True)[0]

    for conversation in results.conversations:
        text = conversation.question.question
        assert conversation.classification_record == {"answer": f"label for {text}"}
        assert [i.system_response.response_record for i in conversation.interactions] == [
            {"step": 0, "question": text}, {"step": 1, "question": text}]
    assert results.run_metadata["attempts"] == [{"attempt": 1}, {"attempt": 2}]


# ---------------------------------------------------------------------------
# A checkpoint after each system, and before the result files
# ---------------------------------------------------------------------------

def _conversation_dicts(all_results) -> list[list[dict]]:
    return [[conversation.to_dict() for conversation in results.conversations] for results, _ in all_results]


def _latest_checkpoint(folder) -> dict:
    return json.loads((folder / LATEST_CHECKPOINT_FILENAME).read_text())


def test_a_stop_during_a_steps_answers_does_not_ask_the_systems_that_answered(tmp_path):
    # The systems of a group answer one after another, and each can take hours in the full run
    folder = tmp_path / "intermediate"
    questions = [make_question("A"), make_question("B")]

    def systems(stop: bool) -> list[ScriptedSystem]:
        return [ScriptedSystem(name, ask_then_answer(name), max_steps=1,
                               raise_on_step=1 if stop and name == "b" else None) for name in ("a", "b", "c")]

    with pytest.raises(RuntimeError, match="system failure at step 1"):
        make_benchmark(systems(stop=True), AnsweringUser(), max_steps=1).run(questions, intermediate_results_folder=str(folder))
    saved = _latest_checkpoint(folder)
    assert (saved["phase"], saved["step"], saved["systems_done"]) == ("during_system_step", 1, 1)

    resumed_systems = systems(stop=False)
    resumed = make_benchmark(resumed_systems, AnsweringUser(), max_steps=1).run(
        questions, intermediate_results_folder=str(folder), resume=True)
    uninterrupted = make_benchmark(systems(stop=False), AnsweringUser(), max_steps=1).run(questions)

    assert [[step for step, _ in system.calls] for system in resumed_systems] == [[], [1], [1]]
    assert _conversation_dicts(resumed) == _conversation_dicts(uninterrupted)


def test_a_stop_during_the_classification_does_not_classify_the_systems_again(tmp_path):
    folder = tmp_path / "intermediate"
    questions = [make_question("A"), make_question("B")]
    classified: list[str] = []

    def counted(question):
        classified.append(question.question)
        return AnswerableWithEvidenceCategory()

    def fails(question):
        raise RuntimeError("classification failure")

    def systems(first_predict, second_predict) -> list[ScriptedSystem]:
        return [ScriptedSystem("a", ask_then_answer("a"), max_steps=1, predict=first_predict),
                ScriptedSystem("b", ask_then_answer("b"), max_steps=1, predict=second_predict),
                ScriptedSystem("c", ask_then_answer("c"), max_steps=1)]

    with pytest.raises(RuntimeError, match="classification failure"):
        make_benchmark(systems(counted, fails), AnsweringUser(), max_steps=1).run(
            questions, intermediate_results_folder=str(folder))
    saved = _latest_checkpoint(folder)
    assert (saved["phase"], saved["systems_done"], list(saved["systems"])) == ("during_classification", 1, ["0:a"])
    assert classified == ["A", "B"]

    resumed = make_benchmark(systems(counted, lambda question: AnswerableWithEvidenceCategory()), AnsweringUser(),
                             max_steps=1).run(questions, intermediate_results_folder=str(folder), resume=True)
    uninterrupted = make_benchmark(systems(lambda q: AnswerableWithEvidenceCategory(),
                                           lambda q: AnswerableWithEvidenceCategory()), AnsweringUser(),
                                   max_steps=1).run(questions)

    assert classified == ["A", "B"]
    assert _conversation_dicts(resumed) == _conversation_dicts(uninterrupted)


class CountingEX(Evaluator):
    """Stands in for EX: scores every SQL answer as a match and counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, conversations):
        self.calls += 1
        for conversation in conversations:
            if conversation.predicted_sql is not None:
                conversation.solved, conversation.ex_status, conversation.ex_seconds = True, "match", 0.5


def test_a_stop_while_the_result_files_are_written_grades_nothing_again(tmp_path):
    questions = [make_question("A"), make_unanswerable("q_u", ImproperQuestionCategory(), "Nothing to ask.")]

    unanswerable = {question.question for question in questions if question.sql is None}

    def answer_of(name: str):
        def answer(conversation):
            if conversation.question.question in unanswerable:
                return SystemResponse(system_feedback=f"The question asks for an opinion ({name}).")
            return SystemResponse(system_sql="SELECT 1")
        return answer

    def run(folder=None, resume: bool = False):
        ex, grader = CountingEX(), FakeGrader("grader", [["Yes", "Yes"]])
        benchmark = make_benchmark([ScriptedSystem(name, {0: answer_of(name)}, max_steps=0) for name in ("a", "b")],
                               AnsweringUser(), max_steps=0)
        # The graders' prompt may read the database's schema, which STUB_DB gives
        benchmark.evaluators = [ex, Feedback(STUB_DB, [grader])]  # type: ignore[arg-type]
        all_results = benchmark.run(questions, intermediate_results_folder=folder, resume=resume)
        return all_results, ex, grader

    folder = str(tmp_path / "intermediate")
    first, first_ex, first_grader = run(folder)
    assert (first_ex.calls, len(first_grader.calls)) == (2, 1)
    assert _latest_checkpoint(tmp_path / "intermediate")["phase"] == "evaluated"
    paths = [str(tmp_path / "out" / "a.json"), str(tmp_path / "out" / "b.json")]
    real_write = run_setup.write_text_atomic
    written: list[str] = []

    def write_then_stop(path, text):
        # The run stops after the first system's two files
        if len(written) == 2:
            raise OSError("stopped while writing the result files")
        written.append(path)
        real_write(path, text)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_setup, "write_text_atomic", write_then_stop)
        with pytest.raises(OSError, match="stopped while writing"):
            write_outputs(paths, first, overwrite=False)

    resumed, resumed_ex, resumed_grader = run(folder, resume=True)
    write_outputs(paths, resumed, overwrite=True)
    uninterrupted, _, _ = run()
    expected_paths = [str(tmp_path / "expected" / "a.json"), str(tmp_path / "expected" / "b.json")]
    write_outputs(expected_paths, uninterrupted, overwrite=False)

    assert (resumed_ex.calls, resumed_grader.calls) == (0, [])
    for path, expected_path in zip(paths, expected_paths):
        for kind in (lambda p: p, tracking_path_for):
            with open(kind(path)) as f, open(kind(expected_path)) as g:
                assert f.read() == g.read()
    assert [c.explained for c in resumed[0][0].conversations] == [None, True]


# --- The same stop through do_interaction.py, which the launchers resume with --resume alone ---

def _recording_backend(world: PipelineWorld, stages: list):
    """The pipeline's fake backend, which also records the stage of every model call."""
    class RecordingBackend(fake_backend(world)):  # type: ignore[misc, valid-type]
        def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
            stages.append(self._log_tag)
            return super().answer_batch(prompts, constraints, retry_index, sample_index)
    return RecordingBackend


def _comparable(path: str) -> dict:
    """A result or tracking file without what differs between two launches: the attempts and EX's measured times."""
    with open(path) as f:
        payload = json.load(f)
    if "run_metadata" in payload:
        payload["run_metadata"].pop("attempts")
        for conversation in payload["conversations"]:
            conversation.pop("ex_seconds")
    return payload


def test_a_stop_while_the_result_files_are_written_resumes_through_the_entry_point(entry_point_run, monkeypatch):
    # The launcher resumes with --resume and without --overwrite: the resume must replace the
    # files that the run wrote before the stop, grade nothing again and write every file
    run = entry_point_run
    out_dir = Path(run.outputs("first")[0]).parent
    ex_calls: list[int] = []
    real_evaluate = ExecutionAccuracy.evaluate

    def counting_evaluate(self, conversations):
        ex_calls.append(len(conversations))
        return real_evaluate(self, conversations)

    monkeypatch.setattr(ExecutionAccuracy, "evaluate", counting_evaluate)
    real_write = run_setup.write_text_atomic
    written: list[str] = []

    def write_then_stop(path, text):
        # The run stops after the first system's result and tracking files
        if Path(path).parent == out_dir:
            if len(written) == 2:
                raise OSError("stopped while writing the result files")
            written.append(path)
        real_write(path, text)

    first_stages: list = []
    with monkeypatch.context() as patch:
        patch.setattr(run_setup, "write_text_atomic", write_then_stop)
        with pytest.raises(OSError, match="stopped while writing"):
            run_entry_point("do_interaction.py", run.argv("first"), _recording_backend(entry_point_world(), first_stages))
    assert FEEDBACK_STAGE in first_stages and len(ex_calls) == 2
    assert latest_checkpoint_phase(str(run.root / "first" / "intermediate")) == "evaluated"
    assert sorted(path.name for path in out_dir.iterdir()) == ["system_0.json", "system_0_council_tracking.json"]

    resumed_stages: list = []
    run_entry_point("do_interaction.py", run.argv("first"), _recording_backend(entry_point_world(), resumed_stages))
    assert (resumed_stages, len(ex_calls)) == ([], 2)

    run_entry_point("do_interaction.py", run.argv("uninterrupted"), _recording_backend(entry_point_world(), []))
    for path, expected in zip(run.outputs("first"), run.outputs("uninterrupted")):
        assert _comparable(path) == _comparable(expected)
        assert _comparable(tracking_path_for(path)) == _comparable(tracking_path_for(expected))
        with open(path) as f:
            # The first launch and the resume
            assert len(json.load(f)["run_metadata"]["attempts"]) == 2
    with open(run.outputs("first")[0]) as f:
        assert [c["ex_status"] for c in json.load(f)["conversations"]] == ["match", None]


def test_the_entry_point_leaves_out_clock_references_before_the_draw(entry_point_run):
    # A single question and a whole pair leave the pool,
    # the run metadata names them, and a resume computes the same list from the question files
    run = entry_point_run
    clock_pair = [QuestionUnanswerable("shop", "Which items are recent?", None, sql, LexicalVaguenessCategory(),
                                       QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE, question_id=f"q_clock_pair_{i}",
                                       hidden_knowledge=f"Meaning {i}.", is_solvable=True, ambiguity_group_id="g_clock")
                  for i, sql in enumerate(["SELECT name FROM items WHERE date('now', '-5 years') > '2000-01-01'",
                                           "SELECT name FROM items"])]
    clock_single = Question("shop", "How many items exist today?", None,
                            "SELECT COUNT(*) FROM items WHERE datetime('now') > '2000-01-01'",
                            AnswerableWithoutEvidenceCategory(), QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE,
                            question_id="q_clock_single")
    records = json.loads(run.question_file.read_text()) + [q.to_dict() for q in [*clock_pair, clock_single]]
    run.question_file.write_text(json.dumps(records))

    run_entry_point("do_interaction.py", run.argv("clock"), fake_backend(entry_point_world()))
    # A second launch resumes after the evaluation: it validates the checkpoint's metadata, which holds the list
    run_entry_point("do_interaction.py", run.argv("clock"), fake_backend(entry_point_world()))

    for output in run.outputs("clock"):
        with open(output) as f:
            result = json.load(f)
        assert result["run_metadata"]["excluded_clock_references"] == ["q_clock_pair_0", "q_clock_pair_1",
                                                                       "q_clock_single"]
        assert [c["question"]["question_id"] for c in result["conversations"]] == ["q_answerable", "q_unanswerable"]
        assert len(result["run_metadata"]["attempts"]) == 2
    # The suite's output check rebuilds the same question set, without the units that read the clock
    check_benchmark_outputs(run.outputs("clock"))


def test_existing_result_files_are_refused_unless_the_run_was_evaluated(entry_point_run):
    # A resume in any other phase, and a fresh start, must not replace files: the check stops
    # them before any model is built
    run = entry_point_run
    world = entry_point_world()
    world.stop_in_stage = FEEDBACK_STAGE
    with pytest.raises(RuntimeError, match="stopped in stage feedback_grading"):
        run_entry_point("do_interaction.py", run.argv("first"), fake_backend(world))
    assert latest_checkpoint_phase(str(run.root / "first" / "intermediate")) == "after_step"

    for name in ("first", "fresh"):
        output = Path(run.outputs(name)[0])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}")
        with pytest.raises(ValueError, match="already exist"):
            run_entry_point("do_interaction.py", run.argv(name), RefusingBackend)  # type: ignore[arg-type]


def test_a_resume_after_moving_the_inputs_continues_with_a_warning(entry_point_run, caplog):
    """The databases, the question file and the models move to another folder between the stop and the resume.

    The resume compares the protocol, with the models by their folder names, and records the new paths. A change
    of a protocol value, such as max_steps, is still refused."""
    run = entry_point_run
    world = entry_point_world()
    world.stop_in_stage = FEEDBACK_STAGE
    with pytest.raises(RuntimeError, match="stopped in stage feedback_grading"):
        run_entry_point("do_interaction.py", run.argv("moved"), fake_backend(world))

    moved_root = run.root / "elsewhere"
    shutil.copytree(run.db_root, moved_root / "databases")
    shutil.copytree(Path(run.council).parent, moved_root / "models")
    shutil.copy(run.question_file, moved_root / "questions.json")
    moved = replace(run, db_root=moved_root / "databases", question_file=moved_root / "questions.json",
                    council=str(moved_root / "models" / Path(run.council).name),
                    systems=[str(moved_root / "models" / Path(system).name) for system in run.systems])

    changed = moved.argv("moved")
    changed[changed.index("--max_steps") + 1] = "1"
    with pytest.raises(ValueError, match="max_steps"):
        run_entry_point("do_interaction.py", changed, fake_backend(entry_point_world()))

    caplog.clear()
    with caplog.at_level("WARNING"):
        run_entry_point("do_interaction.py", moved.argv("moved"), fake_backend(entry_point_world()))
    warnings = [message for message in caplog.messages if "input records changed" in message]
    assert len(warnings) == 1 and "db_root_path" in warnings[0] and "question_paths" in warnings[0]
    with open(run.outputs("moved")[0]) as f:
        result = json.load(f)
    assert result["run_metadata"]["db_root_path"] == str(moved_root / "databases")
    assert len(result["run_metadata"]["attempts"]) == 2


def test_a_resume_of_a_finished_run_writes_its_result_files_again(entry_point_run):
    """The last checkpoint is "evaluated": a resume without --overwrite writes the same results again."""
    run = entry_point_run
    run_entry_point("do_interaction.py", run.argv("done"), fake_backend(entry_point_world()))
    files = [path for output in run.outputs("done") for path in (output, tracking_path_for(output))]
    before = {path: _comparable(path) for path in files}
    stages: list = []
    run_entry_point("do_interaction.py", run.argv("done"), _recording_backend(entry_point_world(), stages))
    assert stages == []
    assert {path: _comparable(path) for path in files} == before
    with open(run.outputs("done")[0]) as f:
        assert len(json.load(f)["run_metadata"]["attempts"]) == 2


class DiagnosticUser:
    """Staged user whose turn records carry every diagnostic field of the simulator."""
    agent_name = "diagnostic-user"
    models: list = []

    @staticmethod
    def relevancy(question_index: int, step: int) -> UserTurnRecord:
        tokens = {"free_input_tokens": 900, "free_cached_input_tokens": None, "free_output_tokens": 60,
                  "copy_input_tokens": 961, "copy_cached_input_tokens": 960, "copy_output_tokens": 12}
        return UserTurnRecord(
            question_index=question_index, interaction_step=step,
            per_model_labels=[("judge", "Technical")], winning_label="Technical", unanimous=True,
            label_records=[UserLabelRecord("judge", "Technical", [1], tries=[
                AnswerTryRecord(0, "accepted", {"relevancy": "Technical", "node_ids": [1]}, "Technical: node 1.",
                                False, tokens=tokens),
            ])],
            resolved_fragments=["the name column"],
            answer_order=["judge"],
            answer_records=[UserAnswerRecord("judge", "an answer", [], True, tries=[
                AnswerTryRecord(0, "rejected", {"answer": "the user_id one"}, "the user_id one", False,
                                checks={"leak": {"passed": False, "problems": ["user_id"]}}),
                AnswerTryRecord(1, "accepted", {"answer": "an answer"}, None, True,
                                checks={"leak": {"passed": True, "problems": []}}),
            ])],
            answer_model="judge",
        )

    def get_response_staged(self, conversations, chunk_size=None, state=None, on_progress=None, system_models=None):
        relevancy = []
        for idx, conversation in enumerate(conversations):
            step = len(conversation.interactions) - 1
            conversation.interactions[-1].user_response = "an answer"
            relevancy.append(self.relevancy(idx, step))
        return relevancy


def test_simulator_diagnostics_reach_the_final_tracking_files(tmp_path):
    folder = str(tmp_path / "intermediate")
    first = make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1),
                        ScriptedSystem("system-b", ask_then_answer("b"), max_steps=1, raise_on_step=1)],
                       DiagnosticUser(), max_steps=1)
    with pytest.raises(RuntimeError):
        first.run([make_question("A")], intermediate_results_folder=folder)

    # The step-0 records come back from the checkpoint; at step 1 the systems answer with SQL,
    # so a lost record or a repeated step 0 changes the lists below
    resumed = make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1),
                          ScriptedSystem("system-b", ask_then_answer("b"), max_steps=1)],
                         DiagnosticUser(), max_steps=1)
    all_results = resumed.run([make_question("A")], intermediate_results_folder=folder, resume=True)
    paths = [str(tmp_path / "a.json"), str(tmp_path / "b.json")]
    write_outputs(paths, all_results, overwrite=False)

    with open(tracking_path_for(paths[1])) as f:
        report = BenchmarkTrackingReport.from_dict(json.load(f))
    # System b's conversation was the second one passed to the user, but is its system's conversation 0
    assert report.relevancy_votes == [DiagnosticUser.relevancy(0, 0)]


# ---------------------------------------------------------------------------
# A stop inside the simulated user's step
# ---------------------------------------------------------------------------

@dataclass
class FakeCouncilState:
    """Stand-in for UserCouncilState: the label entries stored for each pending conversation."""
    next_chunk_start: int
    entries: list[list[str]]

    def to_dict(self) -> dict:
        return {"next_chunk_start": self.next_chunk_start, "entries": [list(row) for row in self.entries]}

    @classmethod
    def from_dict(cls, data: dict) -> "FakeCouncilState":
        return cls(data["next_chunk_start"], [list(row) for row in data["entries"]])


class ChunkedCouncilUser:
    """Staged user whose label stage appends each chunk's results to the stored ones."""
    agent_name = "chunked-user"
    models: list = []

    def get_response_staged(self, conversations, chunk_size=None, state=None, on_progress=None, system_models=None):
        pending = [idx for idx, conv in enumerate(conversations) if conv.interactions[-1].user_response is None]
        state = state or FakeCouncilState(0, [[] for _ in pending])
        size = chunk_size or len(pending)
        for start in range(state.next_chunk_start, len(pending), size):
            for position in range(start, min(start + size, len(pending))):
                state.entries[position].append(f"label-{position}")
            next_start = start + size
            if next_start < len(pending) and on_progress is not None:
                state.next_chunk_start = next_start
                on_progress(state)

        relevancy: list[UserTurnRecord] = []
        for position, idx in enumerate(pending):
            conversations[idx].interactions[-1].user_response = f"answer {position}"
            # Each stored entry stands in for one member's label
            relevancy.append(UserTurnRecord(
                question_index=idx, interaction_step=0,
                per_model_labels=[(entry, "Relevant") for entry in state.entries[position]],
                winning_label="Relevant", unanimous=True,
            ))
        return relevancy


def test_a_stop_inside_the_user_step_does_not_repeat_council_results(tmp_path, monkeypatch):
    # A chunk that runs again after a stop must not append its results a second time
    monkeypatch.setattr(benchmark_module, "UserCouncilState", FakeCouncilState)
    folder = tmp_path / "intermediate"
    questions = [make_question("A"), make_question("B"), make_question("C")]

    def system():
        return ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1)

    first = make_benchmark([system()], ChunkedCouncilUser(), max_steps=1, user_chunk_size=1)
    user_step_saves = []

    def save_then_stop(save_folder, checkpoint):
        # The run stops before the checkpoint of the second chunk
        if checkpoint.phase == "during_user_step":
            user_step_saves.append(checkpoint.next_user_chunk_start)
            if len(user_step_saves) == 2:
                raise RuntimeError("stopped before the checkpoint")
        write_checkpoint(save_folder, checkpoint)

    with monkeypatch.context() as first_run, pytest.raises(RuntimeError, match="stopped before"):
        first_run.setattr(benchmark_module, "write_checkpoint", save_then_stop)
        first.run(questions, intermediate_results_folder=str(folder))

    resumed = make_benchmark([system()], ChunkedCouncilUser(), max_steps=1, user_chunk_size=1)
    resumed_votes = resumed.run(questions, intermediate_results_folder=str(folder), resume=True)[0][1].relevancy_votes

    uninterrupted = make_benchmark([system()], ChunkedCouncilUser(), max_steps=1, user_chunk_size=1)
    expected_votes = uninterrupted.run(questions)[0][1].relevancy_votes

    assert [len(vote.per_model_labels) for vote in resumed_votes] == [1, 1, 1]
    assert resumed_votes == expected_votes


class StoppingCouncilModel(FakeCouncilModel):
    """A council member that labels Technical on SQL node 1, answers, and raises at its n-th call.

    A Technical label with a reference line keeps the answer stage, which an Irrelevant label
    would skip, and so would a Technical label without one.
    """

    def __init__(self, name: str, stop_at_call: int | None = None) -> None:
        super().__init__(name, label=technical(1), answer=says("Council answer"))
        self.stop_at_call = stop_at_call
        self.batch_calls = 0

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        self.batch_calls += 1
        if self.batch_calls == self.stop_at_call:
            raise RuntimeError(f"{self.model_name} stopped at call {self.batch_calls}")
        return super().answer_batch(prompts, constraints, retry_index, sample_index)


def _council_question(text: str) -> Question:
    """An answerable question whose reference node 1, an aggregate, a Technical label can select."""
    question = make_question(text)
    question.sql = "SELECT COUNT(*)"
    return question


def _council_benchmark(models: list[StoppingCouncilModel], user_chunk_size: int) -> Benchmark:
    user = SimulatedUser(DummyDBDataset(), models, "council")  # type: ignore[arg-type]
    # The dummy dataset has no database file, so the schema names of the leak check and the reference
    # lines' column descriptions (none) are given directly
    user._schema_cache["db"] = EMPTY_SCHEMA
    user._column_descriptions_cache["db"] = {}
    return make_benchmark([ScriptedSystem("system-a", ask_then_answer("a"), max_steps=1)], user, max_steps=1,
                      user_chunk_size=user_chunk_size)


def test_resume_inside_the_council_step_matches_an_uninterrupted_run(tmp_path):
    # The run stops while the first member labels the second chunk; the resume uses another chunk size
    folder = tmp_path / "intermediate"
    questions = [_council_question("Question A"), _council_question("Question B")]
    first = _council_benchmark([StoppingCouncilModel("judge-1", stop_at_call=2), StoppingCouncilModel("judge-2")],
                               user_chunk_size=1)
    with pytest.raises(RuntimeError, match="judge-1 stopped at call 2"):
        first.run(questions, intermediate_results_folder=str(folder))
    assert json.loads((folder / LATEST_CHECKPOINT_FILENAME).read_text())["phase"] == "during_user_step"

    resumed_models = [StoppingCouncilModel("judge-1"), StoppingCouncilModel("judge-2")]
    resumed_out, resumed_tracking = _council_benchmark(resumed_models, user_chunk_size=2).run(
        questions, intermediate_results_folder=str(folder), resume=True)[0]
    fresh_out, fresh_tracking = _council_benchmark(
        [StoppingCouncilModel("judge-1"), StoppingCouncilModel("judge-2")], user_chunk_size=2).run(questions)[0]

    # The first member is not asked again for the chunk that it finished before the stop
    resumed_labels = [prompt for _, kind, _, prompt, _ in resumed_models[0].calls if kind == "label"]
    assert len(resumed_labels) == 1 and "Question B" in resumed_labels[0] and "Question A" not in resumed_labels[0]
    assert [vote.question_index for vote in resumed_tracking.relevancy_votes] == [0, 1]
    assert [vote.winning_label for vote in resumed_tracking.relevancy_votes] == [
        vote.winning_label for vote in fresh_tracking.relevancy_votes]
    assert [vote.answer_model for vote in resumed_tracking.relevancy_votes] == [
        vote.answer_model for vote in fresh_tracking.relevancy_votes]
    assert [conv.interactions[0].user_response for conv in resumed_out.conversations] == [
        conv.interactions[0].user_response for conv in fresh_out.conversations] == ["Council answer"] * 2


def test_a_resume_mismatch_names_the_saved_and_the_current_value():
    """The operator needs both values to see what changed, not only the field's name."""
    with pytest.raises(ValueError, match=r"max_steps: saved 3, now 2"):
        check_resume_metadata({"max_steps": 3, "seed": 42}, {"max_steps": 2, "seed": 42}, "checkpoint.json")
