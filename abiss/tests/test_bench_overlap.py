"""The overlapped benchmark (ABISS_PARALLEL_BENCH=1 with ABISS_PARALLEL_MODELS=1 and ABISS_PARALLEL_STAGES=1):
each system classifies while it answers the first step of the conversations that show no predicted category, and
the feedback is graded as soon as a conversation ends. It must give exactly what the default run gives: the same
conversations, turns, records, feedback votes and tracking, and every model the same requests.

The fake models answer each request as a pure function of (model, prompt, seed of the try), as vLLM does with a
per-request seed, so any change of a prompt or a seed changes the answers; they never look at the other requests
of their call. A small sleep per call lets the threads interleave.
"""
from collections import Counter
from dataclasses import asdict
import hashlib
import itertools
import re
import threading
import time

import pytest

from agents.prompts.system_response_prompt import SystemAction, SystemFinalAction
from agents.system_llm import SystemLLM
from benchmarks.benchmark import Benchmark
from categories import (
    AnswerableWithEvidenceCategory, AnswerableWithoutEvidenceCategory, MissingExternalKnowledgeCategory,
    get_all_categories,
)
from dataset_dataclasses.benchmark import CategoryUse
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from evaluators.classification import Classification
from evaluators.feedback import Feedback, FeedbackEvaluationResponse
from evaluators.recognition import Recognition
from models.model import ConstrainedAnswer
from models.parallel import PARALLEL_BENCH_ENV_VAR, PARALLEL_MODELS_ENV_VAR, PARALLEL_STAGES_ENV_VAR
from tests.helpers.benchmark import AnsweringUser, DummyDBDataset
from tests.helpers.models import FakeModel
from tests.helpers.users import make_user
from users.answer_check import EMPTY_SCHEMA
from users.prompts.user_answer_prompt import UserAnswerModel
from users.prompts.user_label_prompt import UserClassifyAnswerable, UserClassifySolvable

_QUESTION = re.compile(r"Question q\d+ [a-z]+\?")
_SEQUENCE = itertools.count()


def _hash(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


class SeededModel(FakeModel):
    """Answers each request from (model, prompt, seed) only; records every call with its stage and order."""

    def __init__(self, name: str) -> None:
        super().__init__(name, {"seed": 11, "n": 1})
        self.requests: list[tuple[str | None, str, int]] = []
        self.calls: list[tuple[int, str | None, int]] = []  # (global order, stage, number of prompts)
        self.fail_on_final = False
        self._lock = threading.Lock()

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        stage = self._log_tag
        seed = (self.sampling_kwargs or {})["seed"] + retry_index
        texts = ["\n".join(m["content"] for m in conv) for conv in self.as_conversations(prompts)]
        if self.fail_on_final and SystemFinalAction in constraints:
            self.fail_on_final = False
            raise RuntimeError("the engine stopped")
        with self._lock:
            self.calls.append((next(_SEQUENCE), stage, len(prompts)))
            self.requests.extend((stage, text, seed) for text in texts)
        time.sleep(0.002 * (_hash(self.model_name, len(prompts)) % 4))
        return [self._answer(text, constraint, seed, retry_index) for text, constraint in zip(texts, constraints)]

    def _answer(self, text: str, constraint, seed: int, retry_index: int) -> ConstrainedAnswer:
        h = _hash(self.model_name, text, seed)
        question = _QUESTION.findall(text)
        about = question[-1] if question else "?"

        def ok(response):
            return ConstrainedAnswer(response=response, status="copied", free_answer=f"free {h % 97}",
                                     forced_closure=False)
        if issubclass(constraint, UserClassifySolvable):
            return ok(constraint(relevancy="Relevant" if h % 3 else "Irrelevant", node_ids=[]))
        if issubclass(constraint, UserClassifyAnswerable):
            return ok(constraint(relevancy="Technical" if h % 3 else "Irrelevant", node_ids=[]))
        if constraint is UserAnswerModel:
            return ok(constraint(answer=f"I mean the {h % 7}th one."))
        if constraint is FeedbackEvaluationResponse:
            if retry_index == 0 and h % 4 == 0:
                return ConstrainedAnswer(response=None, status="copy_failed", free_answer=None, forced_closure=True)
            return ok(constraint(matches="Yes" if h % 3 else "No"))
        if constraint.__name__ == "CategoryClassificationResponse":
            if "decline" in about:
                return ConstrainedAnswer(response=None, status="copy_failed", free_answer=None, forced_closure=False,
                                         finish_reason="refusal")
            labels = constraint.model_fields["category"].annotation.__args__
            return ok(constraint(category=labels[h % len(labels)]))
        # The feedback text depends only on the question, so that systems, modes and steps repeat a grading prompt
        feedback = f"The database has nothing on {about}"
        if constraint is SystemAction:
            action = h % 3
            return ok(constraint.model_validate({
                "system_question": f"Which part of {about} do you mean?" if action == 0 else None,
                "system_sql": f"SELECT {h % 13}" if action == 1 else None,
                "system_feedback": feedback if action == 2 else None}))
        assert constraint is SystemFinalAction
        return ok(constraint.model_validate({"system_sql": None if h % 2 else f"SELECT {h % 13}",
                                             "system_feedback": feedback if h % 2 else None}))


def _questions() -> list[Question]:
    questions: list[Question] = []
    for i, word in enumerate(["alpha", "beta", "gamma", "delta", "decline", "zeta", "eta", "theta"]):
        text = f"Question q{i} {word}?"
        if i % 2:
            questions.append(QuestionUnanswerable(
                db_id="db", question=text, evidence=None, sql=None, category=MissingExternalKnowledgeCategory(),
                question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE,
                hidden_knowledge=f"The fact of {word} is missing.", is_solvable=False, question_id=f"q{i}"))
        else:
            category = AnswerableWithEvidenceCategory() if i % 4 else AnswerableWithoutEvidenceCategory()
            questions.append(Question(db_id="db", question=text, evidence=None, sql="SELECT 1", category=category,
                                      question_style=QuestionStyle.FORMAL,
                                      question_difficulty=QuestionDifficulty.SIMPLE, question_id=f"q{i}"))
    return questions


def _build(max_steps: int = 2, council_user: bool = False) -> tuple[Benchmark, list[SeededModel]]:
    db = DummyDBDataset()
    system_models = [SeededModel(f"sys-model-{i}") for i in range(3)]
    systems = [SystemLLM(f"system-{i}", model, db, get_all_categories(), max_steps)  # type: ignore[arg-type]
               for i, model in enumerate(system_models)]
    # The first grader is the first system's own model object, so that one model serves two threads at once
    graders = [system_models[0], SeededModel("grader-1"), SeededModel("grader-2")]
    if council_user:
        # The simulated-user council of the booth: the graders are its members (feedback_models None), so the
        # background grades and the user's labels and answers call the same model objects at once
        user = make_user(graders)
        user._schema_cache["db"] = EMPTY_SCHEMA
        user._column_descriptions_cache["db"] = {}
    else:
        user = AnsweringUser()
    benchmark = Benchmark(db_dataset=db, systems=systems, user=user, max_steps=max_steps,  # type: ignore
                          category_uses=list(CategoryUse), run_metadata={"db_name": "dummy_db"},
                          feedback_models=None if council_user else graders)  # type: ignore[arg-type]
    benchmark.evaluators = [Recognition(), Classification(), Feedback(db, graders)]  # type: ignore[arg-type]
    return benchmark, system_models + graders[1:]


def _set_mode(monkeypatch, models: bool, stages: bool, bench: bool) -> None:
    for name, on in ((PARALLEL_MODELS_ENV_VAR, models), (PARALLEL_STAGES_ENV_VAR, stages),
                     (PARALLEL_BENCH_ENV_VAR, bench)):
        if on:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)


def _outcome(run_output, models: list[SeededModel]) -> dict:
    return {
        "results": [results.to_dict() for results, _ in run_output],
        "tracking": [asdict(report) for _, report in run_output],
        "requests": {model.model_name: Counter(model.requests) for model in models},
    }


def _run(monkeypatch, models: bool, stages: bool, bench: bool, folder: str | None = None,
         council_user: bool = False):
    _set_mode(monkeypatch, models, stages, bench)
    benchmark, all_models = _build(council_user=council_user)
    output = benchmark.run(_questions(), intermediate_results_folder=folder)
    return _outcome(output, all_models), all_models


def _response_calls(model: SeededModel) -> int:
    """The model's system_response calls over the whole run: one per step by default."""
    return sum(1 for _, stage, _ in model.calls if stage == "system_response")


@pytest.fixture(autouse=True)
def short_merge_window(monkeypatch):
    monkeypatch.setenv("ABISS_MERGE_WINDOW_S", "0")


def test_the_overlapped_benchmark_gives_the_default_results_and_requests(monkeypatch):
    default, _ = _run(monkeypatch, False, False, False)
    stages, _ = _run(monkeypatch, True, True, False)
    overlapped, models = _run(monkeypatch, True, True, True)
    # The run is not trivial: feedback was graded, a grade was retried, a classification was declined
    assert any(report["feedback_votes"] for report in default["tracking"])
    assert any(len(vote["tries"]) > 1 for report in default["tracking"] for question in report["feedback_votes"]
               for vote in question["votes"])
    assert any(conv["interactions"] and conv["interactions"][0]["system_response"]["check_results"]
               and conv["predicted_category"] is None
               for results in default["results"] for conv in results["conversations"])
    assert stages == default
    assert overlapped["results"] == default["results"]
    assert overlapped["tracking"] == default["tracking"]
    assert overlapped["requests"] == default["requests"]
    # Every grading prompt went to the graders once, as in the default run's single call
    grader = models[3]
    graded = [text for stage, text, seed in grader.requests if stage == "feedback_grading" and seed == 11]
    assert len(graded) == len(set(graded))


def test_with_the_simulated_user_council_as_graders_the_overlapped_benchmark_gives_the_default_results(monkeypatch):
    default, _ = _run(monkeypatch, False, False, False, council_user=True)
    overlapped, models = _run(monkeypatch, True, True, True, council_user=True)
    # The grades started before the user's last labels or answers
    first_grade = min(order for model in models for order, stage, _ in model.calls if stage == "feedback_grading")
    last_user = max(order for model in models for order, stage, _ in model.calls
                    if stage in {"user_label", "user_answer"})
    assert first_grade < last_user
    # The council labelled and answered, and graded
    assert any(report["relevancy_votes"] for report in default["tracking"])
    assert any(report["feedback_votes"] for report in default["tracking"])
    assert overlapped == default


def test_the_overlap_really_happens_only_with_the_three_switches(monkeypatch):
    for switches in [(False, False, True), (True, False, True), (True, True, False)]:
        _, models = _run(monkeypatch, *switches)
        # One system_response call per step: three steps for max_steps 2 at most
        assert all(_response_calls(model) <= 3 for model in models[:3])
        grading = [order for model in models for order, stage, _ in model.calls if stage == "feedback_grading"]
        last_response = max(order for model in models[:3] for order, stage, _ in model.calls
                            if stage == "system_response")
        assert min(grading) > last_response
    _, models = _run(monkeypatch, True, True, True)
    # The first step is asked in two calls, the conversations without a predicted category and the Predicted ones
    assert all(_response_calls(model) == 4 for model in models[:3])
    grading = [order for model in models for order, stage, _ in model.calls if stage == "feedback_grading"]
    last_response = max(order for model in models[:3] for order, stage, _ in model.calls
                        if stage == "system_response")
    assert min(grading) < last_response


def test_an_overlapped_run_stopped_in_a_later_step_resumes_to_the_default_results(monkeypatch, tmp_path):
    default, _ = _run(monkeypatch, False, False, False)
    _set_mode(monkeypatch, True, True, True)
    benchmark, models = _build()
    models[1].fail_on_final = True
    folder = str(tmp_path / "intermediate")
    with pytest.raises(RuntimeError, match="the engine stopped"):
        benchmark.run(_questions(), intermediate_results_folder=folder)
    # The same objects resume: the failed system answers again from the latest checkpoint
    output = benchmark.run(_questions(), intermediate_results_folder=folder, resume=True)
    resumed = _outcome(output, models)
    assert resumed["results"] == default["results"]
    assert resumed["tracking"] == default["tracking"]
