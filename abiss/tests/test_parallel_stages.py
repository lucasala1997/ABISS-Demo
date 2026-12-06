"""The council stages at once (ABISS_PARALLEL_STAGES=1 with ABISS_PARALLEL_MODELS=1): the request merger of the
engines (models.parallel.RequestMerger, models.model_vllm), the per-thread stage tag and sampling override of a
model (models.model), the restriction of a stage's result (restrict_stage_result) and the replay of the stages in
their turn (Generator.validate_concurrently), which must give what the sequential validation gives.
"""
from dataclasses import asdict
import hashlib
import json
import threading
import time
import types

import pytest
from pydantic import BaseModel

from tests.helpers import fake_vllm  # noqa: F401  (registers the vllm stub before models.model_vllm loads)
from tests.helpers.fake_vllm import (
    AnswerSchema, _FakeCompletion, _FakeRequestOutput, _FakeSamplingParams, _FakeStructuredOutputsParams,
    _thinking_tokenizer,
)
from tests.helpers.generation import OUTSIDE_WRITER, copied
from tests.helpers.models import FakeModel
import models.model_vllm as model_vllm
from models.model import ConstrainedAnswer
from models.parallel import (
    MERGE_WINDOW_ENV_VAR, PARALLEL_MODELS_ENV_VAR, PARALLEL_STAGES_ENV_VAR, RequestMerger, parallel_stages,
    stages_at_once,
)
from categories import get_all_categories
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.answerable_with_evidence import AnswerableWithEvidenceCategory
from categories.improper_question import ImproperQuestionCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from dataset_dataclasses.council_tracking import (
    ModelVote, QuestionVotes, StageEvent, StageResult, restrict_stage_result,
)
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from generators.checkpoint import load_checkpoint
from generators.generator import Generator
from generators.prompts.sql_prompt import SQLGenerationResponse
from validators.category_consistency import CategoryConsistency


@pytest.fixture
def stages_on(monkeypatch):
    monkeypatch.setenv(PARALLEL_MODELS_ENV_VAR, "1")
    monkeypatch.setenv(PARALLEL_STAGES_ENV_VAR, "1")


@pytest.fixture
def stages_off(monkeypatch):
    monkeypatch.delenv(PARALLEL_MODELS_ENV_VAR, raising=False)
    monkeypatch.delenv(PARALLEL_STAGES_ENV_VAR, raising=False)


def test_the_stages_switch_needs_the_models_switch(monkeypatch):
    monkeypatch.delenv(PARALLEL_MODELS_ENV_VAR, raising=False)
    monkeypatch.setenv(PARALLEL_STAGES_ENV_VAR, "1")
    assert not parallel_stages()
    monkeypatch.setenv(PARALLEL_MODELS_ENV_VAR, "1")
    assert parallel_stages()


# --- The request merger ---

def _start_together(*calls):
    """Run the calls in threads that start at once; return their results in order, or raise the first error."""
    barrier = threading.Barrier(len(calls), timeout=5)
    results: list = [None] * len(calls)

    def run(k, call):
        barrier.wait()
        try:
            results[k] = call()
        except BaseException as error:  # handed to the test
            results[k] = error

    threads = [threading.Thread(target=run, args=(k, call)) for k, call in enumerate(calls)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    return results


class TestRequestMerger:
    def test_concurrent_calls_become_one_engine_call_and_each_caller_gets_its_outputs(self):
        calls = []

        def run(kind, inputs, params):
            calls.append((kind, list(inputs), params))
            return [f"{item}@{param}" for item, param in zip(inputs, params)]

        merger = RequestMerger(run, window_s=0.3)
        first, second = _start_together(lambda: merger.submit("chat", ["a", "b"], "seed42"),
                                         lambda: merger.submit("chat", ["c"], "seed1042"))
        assert len(calls) == 1 and merger.engine_calls == 1
        kind, inputs, params = calls[0]
        assert kind == "chat" and sorted(inputs) == ["a", "b", "c"]
        # One parameter object per input, each caller's own
        assert dict(zip(inputs, params)) == {"a": "seed42", "b": "seed42", "c": "seed1042"}
        assert first == ["a@seed42", "b@seed42"] and second == ["c@seed1042"]

    def test_a_call_alone_in_its_round_is_sent_as_its_caller_gave_it(self):
        calls = []
        merger = RequestMerger(lambda kind, inputs, params: calls.append(params) or list(inputs), window_s=0)
        sentinel = object()
        assert merger.submit("generate", ["x", "y"], sentinel) == ["x", "y"]
        assert calls == [sentinel]

    def test_kinds_are_never_mixed_in_one_engine_call(self):
        calls = []
        merger = RequestMerger(lambda kind, inputs, params: calls.append((kind, list(inputs))) or list(inputs),
                               window_s=0.3)
        _start_together(lambda: merger.submit("chat", ["a"], 1), lambda: merger.submit("generate", ["b"], 2),
                        lambda: merger.submit("chat", ["c"], 3))
        assert sorted((kind, sorted(inputs)) for kind, inputs in calls) == [("chat", ["a", "c"]),
                                                                              ("generate", ["b"])]

    def test_an_engine_error_reaches_every_caller_of_that_call_and_nobody_hangs(self):
        def run(kind, inputs, params):
            raise ValueError("a prompt does not fit the context")

        merger = RequestMerger(run, window_s=0.3)
        results = _start_together(lambda: merger.submit("chat", ["a"], 1), lambda: merger.submit("chat", ["b"], 2))
        assert all(isinstance(result, ValueError) for result in results)
        # The merger serves the next call after a failure
        ok = RequestMerger(lambda kind, inputs, params: list(inputs), window_s=0)
        assert ok.submit("chat", ["z"], 1) == ["z"]

    def test_calls_that_arrive_while_the_engine_works_wait_for_the_next_round(self):
        started = threading.Event()
        calls = []

        def run(kind, inputs, params):
            calls.append(list(inputs))
            if inputs == ["slow"]:
                started.set()
                time.sleep(0.3)
            return list(inputs)

        merger = RequestMerger(run)  # outside stages_at_once: no window
        slow = threading.Thread(target=lambda: merger.submit("chat", ["slow"], 1))
        slow.start()
        started.wait(5)
        late = _start_together(lambda: merger.submit("chat", ["l1"], 1), lambda: merger.submit("chat", ["l2"], 2))
        slow.join(5)
        assert late == [["l1"], ["l2"]]
        assert calls[0] == ["slow"] and sorted(sum(calls[1:], [])) == ["l1", "l2"]


# --- The vLLM adapter on a shared engine ---

class _EchoLLM:
    """A fake engine that answers each request from its own content and seed, so routing can be checked by content.

    A prompt word starting with "cut" ends inside its reasoning (finish reason "length"), so its answer
    goes to the copy, which echoes the word and the seed it finds in the copy prompt.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.chat_calls: list[tuple[list, list]] = []
        self.generate_calls: list[tuple[list, list]] = []
        self.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(
            max_model_len=500, try_get_generation_config=lambda: {}))

    def get_tokenizer(self):
        return self.tokenizer

    def _encode(self, text):
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def chat(self, messages, sampling_params, use_tqdm):
        params = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(messages)
        self.chat_calls.append((messages, params))
        time.sleep(0.05)
        results = []
        for conversation, param in zip(messages, params):
            word = conversation[-1]["content"]
            seed = param.kwargs["seed"]
            outputs = []
            for sample in range(param.n):
                if word.startswith("cut"):
                    text, finish = f"thinking {word}-{seed + sample}", "length"
                else:
                    text, finish = f'thinking </think> {{"answer":"{word}-{seed + sample}"}} <eos>', "stop"
                outputs.append(_FakeCompletion(text, self._encode(text), finish))
            rendered = self.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            results.append(_FakeRequestOutput(self._encode(rendered), outputs, num_cached_tokens=0))
        return results

    def generate(self, prompts, sampling_params, use_tqdm):
        self.generate_calls.append((prompts, sampling_params))
        results = []
        for prompt in prompts:
            pieces = self.tokenizer.decode(prompt["prompt_token_ids"]).split()
            echoed = next(piece for piece in pieces if piece.startswith("cut") and "-" in piece)
            text = f'{{"answer":"copy-{echoed}"}}'
            results.append(_FakeRequestOutput(prompt["prompt_token_ids"], [_FakeCompletion(text, self._encode(text),
                                                                                          "stop")]))
        return results


@pytest.fixture
def shared_engine_model(tmp_path, monkeypatch):
    llm = _EchoLLM(_thinking_tokenizer())
    monkeypatch.setattr(model_vllm, "LLM", lambda **kwargs: llm)
    monkeypatch.setattr(model_vllm, "SamplingParams", _FakeSamplingParams)
    monkeypatch.setattr(model_vllm, "StructuredOutputsParams", _FakeStructuredOutputsParams)
    (tmp_path / "echo-model").mkdir()
    model = model_vllm.ModelVLLM(str(tmp_path / "echo-model"),
                                 sampling_kwargs={"n": 1, "max_tokens": 10, "temperature": 0.6, "seed": 42},
                                 copy_max_tokens=20)
    model.init()
    return model, llm


def _answers(answers: list[ConstrainedAnswer]) -> list[str]:
    return [answer.response.answer for answer in answers]  # type: ignore[union-attr]


class TestSharedEngine:
    def test_two_stages_on_one_engine_share_its_calls_and_keep_their_seeds_tags_and_records(
            self, shared_engine_model, stages_on, monkeypatch, tmp_path):
        monkeypatch.setenv(MERGE_WINDOW_ENV_VAR, "0.3")
        usage = tmp_path / "usage.jsonl"
        monkeypatch.setenv("ABISS_USAGE_LOG", str(usage))
        model, llm = shared_engine_model

        def stage_a():
            with model.log_tag("stage_a"):
                return model.answer_batch(["alpha", "cutbeta"], [AnswerSchema] * 2)

        def stage_b():
            # Stage 6's seed offset, in this thread only
            with model.log_tag("stage_b"), model.sampling_override(seed=1042):
                return model.answer_batch(["cutgamma"], [AnswerSchema])

        with stages_at_once():
            a, b = _start_together(stage_a, stage_b)
        # One free call and one copy call for both stages
        assert len(llm.chat_calls) == 1 and len(llm.generate_calls) == 1
        messages, params = llm.chat_calls[0]
        assert {conversation[-1]["content"]: param.kwargs["seed"] for conversation, param in zip(messages, params)} \
            == {"alpha": 42, "cutbeta": 42, "cutgamma": 1042}
        assert len(llm.generate_calls[0][0]) == 2
        # Each caller gets its own outputs, drawn with its own seed
        assert _answers(a) == ["alpha-42", "copy-cutbeta-42"]
        assert _answers(b) == ["copy-cutgamma-1042"]
        assert [answer.status for answer in a + b] == ["stated", "copied", "copied"]
        # The usage log keeps one free and one copy record per caller call, under the caller's stage tag
        records = [json.loads(line) for line in usage.read_text().splitlines()]
        free = {record["stage"]: record for record in records if record.get("call") == "free"}
        copy = {record["stage"]: record for record in records if record.get("call") == "copy"}
        assert set(free) == set(copy) == {"stage_a", "stage_b"}
        assert (free["stage_a"]["requests"], free["stage_b"]["requests"]) == (2, 1)
        assert (copy["stage_a"]["requests"], copy["stage_b"]["requests"]) == (1, 1)
        assert model.sampling_kwargs["seed"] == 42 and model._log_tag is None

    def test_without_the_switch_the_engine_is_called_directly(self, shared_engine_model, stages_off):
        model, llm = shared_engine_model
        answers = model.answer_batch(["alpha", "beta"], [AnswerSchema] * 2)
        assert _answers(answers) == ["alpha-42", "beta-42"]
        # The caller's single SamplingParams, not a list
        assert not isinstance(llm.chat_calls[0][1], list) or len(set(map(id, llm.chat_calls[0][1]))) == 1
        assert model._engine.merger is None


def test_the_stage_tag_and_the_sampling_override_hold_per_thread():
    model = HashCouncil("m", salt="")
    seen = {}
    inside = threading.Barrier(2, timeout=5)

    def stage(tag, seed):
        with model.log_tag(tag), model.sampling_override(seed=seed):
            inside.wait()
            seen[tag] = (model._log_tag, model.sampling_kwargs["seed"])
            inside.wait()

    _start_together(lambda: stage("a", 1), lambda: stage("b", 2))
    assert seen == {"a": ("a", 1), "b": ("b", 2)}
    assert model.sampling_kwargs == {"seed": 42, "n": 1} and model._log_tag is None


# --- The restriction of a stage's result ---

def _question(text: str, question_id: str | None = None) -> Question:
    return Question(db_id="shop", question=text, evidence=None, sql="SELECT name FROM items",
                    category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                    question_difficulty=QuestionDifficulty.SIMPLE, question_id=question_id)


def test_a_restricted_result_counts_indices_in_the_subset_and_follows_its_order():
    checked = [_question(f"q{k}.") for k in range(4)]
    votes = [QuestionVotes.for_question(k, q, [ModelVote("m", vote=k % 2 == 0)], k % 2 == 0)
             for k, q in enumerate(checked)]
    events = [StageEvent.for_question("removed", checked[1]), StageEvent.for_question("removed", checked[3])]
    result = StageResult("stage", [True, False, True, False], question_votes=votes, events=events)
    subset = [checked[3], checked[0]]  # q2 and q1 were removed before; the order changed
    restricted = restrict_stage_result(result, checked, subset)
    assert restricted is not None
    assert restricted.validities == [False, True]
    assert [(qv.question_index, qv.question_text) for qv in restricted.question_votes] == [(0, "q3."), (1, "q0.")]
    assert [event.question_text for event in restricted.events] == ["q3."]
    # The original result is left as it was
    assert [qv.question_index for qv in result.question_votes] == [0, 1, 2, 3]


def test_an_event_of_no_checked_question_refuses_the_restriction():
    checked = [_question("q0.")]
    result = StageResult("stage", [False], events=[StageEvent.for_question("removed", _question("other."))])
    assert restrict_stage_result(result, checked, checked) is None


def test_stage_9_runs_again_when_a_competitor_takes_other_shapes():
    validator = CategoryConsistency(db=None, models=[], categories=get_all_categories())  # type: ignore[arg-type]
    ambiguous = [QuestionUnanswerable(db_id="shop", question="Expensive?", evidence=None, sql="SELECT 1",
                                      category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                      question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=f"h{k}",
                                      is_solvable=True, ambiguity_group_id="g") for k in range(2)]
    # A Lexical Vagueness question without a pair takes a shape that the category's own questions never take
    odd = QuestionUnanswerable(db_id="shop", question="Odd?", evidence=None, sql="SELECT 1",
                               category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                               question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge="h",
                               is_solvable=True)
    assert validator.same_results_on(ambiguous, ambiguous)
    assert not validator.same_results_on(ambiguous + [odd], ambiguous)


# --- The replay: the stages at once give what the stages in turn give ---

# The council's challenger SQL, and the references of the candidates, over the shop prices 3, 7 and 9
_SQL_POOL = ("SELECT name FROM items WHERE price > 5", "SELECT name FROM items", "SELECT id FROM items",
             "SELECT price FROM items", "SELECT COUNT(*) FROM items", "SELECT name FROM items WHERE price < 8",
             "SELECT MAX(price) FROM items")
COUNCIL = ("/models/judge-a", "/models/judge-b", "/models/judge-c")


class HashCouncil(FakeModel):
    """A council member whose every answer is drawn from a hash of its name, stage tag, seed, try and prompt.

    So its answers depend on the prompt alone within a stage, as a seeded engine's do, and they
    change between members, stages and seeds: a stage that saw another thread's tag or seed
    offset would answer otherwise. A first try fails its copy now and then, to exercise the retries.
    """

    def __init__(self, name: str, salt: str, fail_stage: str | None = None, references: dict[str, str] | None = None):
        super().__init__(name, sampling_kwargs={"seed": 42, "n": 1})
        self.salt = salt
        self.fail_stage = fail_stage
        # The reference of each question by a text that its prompts show, which Stage 6 mostly reaches
        self.references: dict[str, str] = references or {}
        # The category label of each candidate question, by its text, for Stage 9
        self.labels: dict[str, str] = {question.question: question.category.get_label() for question in _candidates()}

    def _draw(self, *parts: object) -> int:
        key = "|".join(str(part) for part in (self.salt, self.model_name, self._log_tag,
                                               (self.sampling_kwargs or {})["seed"], *parts))
        return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        texts = ["\n".join(m["content"] for m in conversation) for conversation in self.as_conversations(prompts)]
        answers: list[ConstrainedAnswer] = []
        for text, constraint in zip(texts, constraints):
            draw = self._draw(retry_index, text)
            if self.fail_stage is not None and self._log_tag == self.fail_stage:
                raise RuntimeError(f"the engine stopped in {self.fail_stage}")
            if retry_index == 0 and draw % 11 == 0:
                answers.append(ConstrainedAnswer(response=None, status="copy_failed", free_answer=None,
                                                 forced_closure=False))
                continue
            answers.append(copied(self._respond(constraint, draw, text)))
            answers[-1].free_answer = f"free {draw}"
        return answers

    def _respond(self, constraint: type[BaseModel], draw: int, text: str) -> BaseModel:
        if constraint is SQLGenerationResponse:
            reached = [sql for key, sql in self.references.items() if key in text]
            if self._log_tag == "information_sufficiency" and reached and draw % 6:
                return SQLGenerationResponse(sql=reached[0])
            return SQLGenerationResponse(sql=_SQL_POOL[draw % len(_SQL_POOL)])
        [(name, info)] = constraint.model_fields.items()
        values = info.annotation.__args__
        if constraint.__name__ == "CategoryConsistencyResponse":
            # Mostly the question's own category, wherever the drawn order shows it
            label = next(label for question, label in self.labels.items() if question in text)
            section_a = text.split("## Category A", 1)[1].split("## Category B", 1)[0]
            own = "A" if f"**Category:** {label}\n" in section_a else "B"
            return constraint(**{name: own if draw % 13 else ("B" if own == "A" else "A")})
        # Mostly the first value ("Yes"), so that questions survive several stages
        return constraint(**{name: values[0] if draw % 9 else values[-1]})


def _candidates(with_ids: bool = True) -> list[Question]:
    """Answerable questions with and without evidence, interleaved with ambiguous pairs and unanswerable ones.

    Without ids, as questions from outside the pipeline, the two meanings of a pair share every field that
    a stage event names."""
    fmt, simple = QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE
    writers = [OUTSIDE_WRITER, "judge-a", "judge-b", "judge-c"]
    questions: list[Question] = []
    answerable_sqls = ["SELECT name FROM items", "SELECT price FROM items", "SELECT COUNT(*) FROM items",
                       "SELECT MAX(price) FROM items", "SELECT MIN(price) FROM items", "SELECT SUM(price) FROM items",
                       "SELECT id FROM items", "SELECT name, price FROM items"]
    pairs = [("SELECT name FROM items WHERE price > 5", "SELECT name FROM items WHERE price > 8"),
             ("SELECT name FROM items WHERE price < 8", "SELECT name FROM items WHERE price < 4"),
             ("SELECT COUNT(*) FROM items WHERE price > 5", "SELECT COUNT(*) FROM items WHERE price > 8"),
             ("SELECT MAX(price) FROM items WHERE price < 8", "SELECT MAX(price) FROM items WHERE price < 5")]
    for k, sql in enumerate(answerable_sqls):
        writer = writers[k % len(writers)]
        if k % 2:
            questions.append(Question("shop", f"Evidence question {k}?", f"Hint {k}.", sql,
                                      AnswerableWithEvidenceCategory(), fmt, simple, question_id=f"e{k}",
                                      generator_model=writer))
        else:
            questions.append(Question("shop", f"Plain question {k}?", None, sql, AnswerableWithoutEvidenceCategory(),
                                      fmt, simple, question_id=f"a{k}", generator_model=writer))
        if k < len(pairs):
            for m, pair_sql in enumerate(pairs[k]):
                questions.append(QuestionUnanswerable("shop", f"Vague question {k}?", None, pair_sql,
                                                      LexicalVaguenessCategory(), fmt, simple,
                                                      question_id=f"g{k}_{m}", hidden_knowledge=f"Meaning {k}.{m}.",
                                                      is_solvable=True, ambiguity_group_id=f"amb_{k}",
                                                      generator_model=writer))
        category = MissingSchemaEntitiesCategory() if k % 2 else ImproperQuestionCategory()
        questions.append(QuestionUnanswerable("shop", f"Unanswerable question {k}?", None, None, category, fmt,
                                              simple, question_id=f"u{k}", hidden_knowledge=f"Reason {k}.",
                                              is_solvable=False, generator_model=writer))
    if not with_ids:
        for question in questions:
            question.question_id = None
    return questions


def _references() -> dict[str, str]:
    """The reference of each candidate by the text that its Stage 6 prompt shows: its hidden knowledge or question."""
    return {(question.hidden_knowledge if isinstance(question, QuestionUnanswerable) else question.question): question.sql
            for question in _candidates() if question.sql is not None}


def _run(db, folder, salt: str, fail_stage: str | None = None, with_ids: bool = True, council=None, candidates=None):
    council = council() if council else [HashCouncil(name, salt, fail_stage if name == COUNCIL[0] else None,
                                                     _references()) for name in COUNCIL]
    generator = Generator(db=db, writer_models=[], council_models=council, competitor_categories=get_all_categories(),
                          n_samples=1, seed=42, intermediate_results_folder=str(folder))
    generator.start_run({"test": 1}, resume=False)
    kept, report = generator.validate(candidates() if candidates else _candidates(with_ids))
    checkpoints = {label: load_checkpoint(str(folder), label) for _, label, _ in generator.validation_steps}
    return ([q.to_dict() for q in kept], asdict(report),
            {label: ([q.to_dict() for q in cached[0]], [asdict(stage) for stage in cached[1]])
             for label, cached in checkpoints.items()})


def _sequential(db, folder, salt, monkeypatch, fail_stage=None, **options):
    with monkeypatch.context() as patch:
        patch.delenv(PARALLEL_MODELS_ENV_VAR, raising=False)
        patch.delenv(PARALLEL_STAGES_ENV_VAR, raising=False)
        return _run(db, folder, salt, fail_stage, **options)


def _concurrent(db, folder, salt, monkeypatch, fail_stage=None, **options):
    with monkeypatch.context() as patch:
        patch.setenv(PARALLEL_MODELS_ENV_VAR, "1")
        patch.setenv(PARALLEL_STAGES_ENV_VAR, "1")
        patch.setenv(MERGE_WINDOW_ENV_VAR, "0")
        return _run(db, folder, salt, fail_stage, **options)


def test_the_validation_pipeline_candidates_give_the_same_result_with_a_council_of_three(db, tmp_path, monkeypatch):
    """The candidates and the scripted council of tests/test_gen_pipeline.py, as three members with their own names."""
    from tests.helpers.generation import PathNamedCouncil, ScriptedCouncil
    from tests.test_gen_pipeline import KEPT, candidates

    def council():
        return [PathNamedCouncil(name, ScriptedCouncil.REACHED_SQL) for name in COUNCIL]

    sequential = _sequential(db, tmp_path / "sequential", "", monkeypatch, council=council, candidates=candidates)
    concurrent = _concurrent(db, tmp_path / "concurrent", "", monkeypatch, council=council, candidates=candidates)
    assert sorted(question["question"] for question in sequential[0]) == KEPT
    assert concurrent == sequential


@pytest.mark.parametrize("with_ids", [True, False], ids=["ids", "no ids"])
@pytest.mark.parametrize("salt", [str(k) for k in range(6)])
def test_the_stages_at_once_keep_the_same_questions_tracking_and_checkpoints(db, tmp_path, monkeypatch, salt, with_ids):
    sequential = _sequential(db, tmp_path / "sequential", salt, monkeypatch, with_ids=with_ids)
    concurrent = _concurrent(db, tmp_path / "concurrent", salt, monkeypatch, with_ids=with_ids)
    kept, report, checkpoints = sequential
    # The draws remove questions in several council stages, so the replay is not vacuous
    stages = {stage["stage_name"]: stage for stage in report["stages"]}
    removed_in_council = [name for name, stage in stages.items()
                          if name not in {"placeholder_check", "duplicate_removal", "sql_executability"}
                          and False in stage["validities"]]
    assert len(removed_in_council) >= 2 and kept
    assert concurrent[0] == kept
    assert concurrent[1] == report
    assert concurrent[2] == checkpoints


def test_a_stage_that_runs_again_in_its_turn_gives_the_same_result(db, tmp_path, monkeypatch):
    calls = []
    original = CategoryConsistency.same_results_on

    def never_the_same(self, checked, subset):
        calls.append(len(subset))
        return False

    sequential = _sequential(db, tmp_path / "sequential", "rerun", monkeypatch)
    monkeypatch.setattr(CategoryConsistency, "same_results_on", never_the_same)
    concurrent = _concurrent(db, tmp_path / "concurrent", "rerun", monkeypatch)
    monkeypatch.setattr(CategoryConsistency, "same_results_on", original)
    assert calls, "Stage 9 was replayed"
    assert sequential[0], "questions reached the end"
    assert concurrent == sequential


def test_a_stage_that_failed_at_once_fails_in_its_turn_after_the_earlier_checkpoints(db, tmp_path, monkeypatch):
    stage = "feedback_quality_check"
    with pytest.raises(RuntimeError, match="the engine stopped"):
        _sequential(db, tmp_path / "sequential", "0", monkeypatch, fail_stage=stage)
    with pytest.raises(RuntimeError, match="the engine stopped"):
        _concurrent(db, tmp_path / "concurrent", "0", monkeypatch, fail_stage=stage)
    # Both runs wrote the same checkpoints up to the stage before the failing one
    for label in ("after_unsolvability_verification", "after_information_sufficiency"):
        sequential = load_checkpoint(str(tmp_path / "sequential"), label)
        concurrent = load_checkpoint(str(tmp_path / "concurrent"), label)
        assert sequential is not None and concurrent is not None
        assert [q.to_dict() for q in concurrent[0]] == [q.to_dict() for q in sequential[0]]
        assert [asdict(s) for s in concurrent[1]] == [asdict(s) for s in sequential[1]]
    assert load_checkpoint(str(tmp_path / "concurrent"), f"after_{stage}") is None
