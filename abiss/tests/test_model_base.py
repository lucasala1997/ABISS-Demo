"""Tests of the model base class (models/model.py): nested keep_alive and the retry rule of council calls; and the end event of the usage log (utils/run_records.py)."""
import json

import pytest
from pydantic import BaseModel

from models.model import AnswerTries, ConstrainedAnswer, Model, NoValidAnswerError
from utils.run_records import USAGE_LOG_ENV_VAR, log_run_end
from tests.helpers.models import FakeModel


class _CountingModel(Model):
    """A fake model that counts loads and unloads."""

    def __init__(self):
        super().__init__("fake-model")
        self.loads = 0
        self.closes = 0

    def _do_init(self):
        self.loads += 1

    def _do_close(self):
        self.closes += 1

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        return []


def test_sampling_override_sets_values_for_the_block_and_restores_them():
    """The generation's SQL step and the challengers change one sampling value for one call. The model keeps its
    own values afterwards, the same dict, also when the call raises."""
    model = _CountingModel()
    own = {"seed": 42, "n": 3}
    model.sampling_kwargs = own
    with model.sampling_override(n=1):
        assert model.sampling_kwargs == {"seed": 42, "n": 1}
    assert model.sampling_kwargs is own
    with pytest.raises(RuntimeError):
        with model.sampling_override(seed=43):
            raise RuntimeError("the engine stopped")
    assert model.sampling_kwargs is own and own == {"seed": 42, "n": 3}


def test_nested_keep_alive_closes_only_when_the_outer_scope_exits():
    # The exit of a nested keep_alive must not close the model while the outer one still needs it
    model = _CountingModel()
    with model.keep_alive():
        with model.keep_alive():
            model.close()  # what a stage does after its own work
        assert model.closes == 0
        model.init()
        model.close()
        assert model.closes == 0
    assert (model.loads, model.closes) == (1, 1)


class _Text(BaseModel):
    text: str


class _ScriptedModel(FakeModel):
    """A fake council member that answers each prompt with its scripted text for the retry index.

    A text of None is a failed copy, whose copy text is cut JSON. The free answer names the
    text, so that a test can tell it from the copy. Every call is recorded as (prompts, retry index).
    """

    def __init__(self, script: dict[str, list[str | None]]):
        super().__init__("fake-member")
        self.script = script
        self.calls: list[tuple[list[str], int]] = []

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        self.calls.append((list(prompts), retry_index))
        answers = []
        for prompt in prompts:
            text = self.script[prompt][retry_index]
            answers.append(ConstrainedAnswer(response=_Text(text=text) if text is not None else None,
                                             status="copied" if text is not None else "copy_failed",
                                             free_answer=f"I answer {text}.", forced_closure=False,
                                             copy_text=_Text(text=text).model_dump_json() if text is not None
                                             else '{"text":"cu'))
        return answers


def _statuses(result: AnswerTries) -> list[str]:
    return [answer_try.status for answer_try in result.tries]


class TestRetries:
    @pytest.mark.parametrize("failed_text, status", [(None, "copy_failed"), ("  ", "empty")])
    def test_answer_without_a_valid_try_raises_after_three_tries(self, failed_text, status):
        # A failed copy and an empty answer are model errors: three tries, then the run stops
        model = _ScriptedModel({"a": [failed_text] * 3, "b": ["fine"]})
        with model.log_tag("question_generation"):
            with pytest.raises(NoValidAnswerError) as error:
                model.generate_batch_with_retries(["a", "b"], [_Text, _Text],
                                                  is_empty=lambda response: not response.text.strip())
        assert (error.value.model_name, error.value.stage) == ("fake-member", "question_generation")
        assert error.value.failed == {0: [status] * 3}
        # Only the failing prompt is sampled again, with retry index 1, then 2
        assert model.calls == [(["a", "b"], 0), (["a"], 1), (["a"], 2)]
        assert len(error.value.failed_tries[0].tries) == 3
        # The message names the stage, the model and the statuses of the failed answer's tries,
        # and shows its last try: the empty field, or the text that the failed copy wrote
        message = str(error.value)
        assert all(part in message for part in ("question_generation", "fake-member", f"({status}, {status}, {status})",
                                                f"I answer {failed_text}."))
        assert ("['text']" if failed_text is not None else '{"text":"cu') in message

    def test_valid_answer_that_is_never_accepted_returns_its_tries(self):
        # A rejected answer, such as a leaking simulated-user answer, is sampled again and shares
        # its three tries with failed copies. With a valid try it does not raise, so that its
        # caller can apply its own fallback. accept receives the prompt's index in the whole
        # batch, also in a retry.
        model = _ScriptedModel({"a": ["clean a"], "b": ["leak b", None, "leak b"]})
        leaks = ["leak a", "leak b"]

        results = model.generate_batch_with_retries(["a", "b"], [_Text, _Text],
                                                     accept=lambda prompt_idx, response: response.text != leaks[prompt_idx])

        assert [_statuses(result) for result in results] == [["accepted"], ["rejected", "copy_failed", "rejected"]]
        assert [result.accepted for result in results] == [True, False]
        assert results[0].response == _Text(text="clean a")
        assert model.calls == [(["a", "b"], 0), (["b"], 1), (["b"], 2)]


def test_end_event_records_how_the_run_ended(tmp_path, monkeypatch):
    # Each launch of a run appends one end event, so the usage log shows which launch stopped
    # and why; the error itself propagates unchanged
    path = tmp_path / "usage.jsonl"
    monkeypatch.setenv(USAGE_LOG_ENV_VAR, str(path))
    with log_run_end():
        pass
    model = _ScriptedModel({"a": [None] * 3})
    with pytest.raises(NoValidAnswerError) as raised:
        with log_run_end(), model.log_tag("user_label"):
            model.generate_batch_with_retries(["a"], [_Text])

    finished, stopped = [json.loads(line) for line in path.read_text().splitlines()]
    assert {key: finished[key] for key in ("event", "outcome", "error_type", "error", "stage")} == {
        "event": "end", "outcome": "finished", "error_type": None, "error": None, "stage": None}
    assert (stopped["event"], stopped["outcome"], stopped["error_type"], stopped["stage"]) == \
        ("end", "stopped", "NoValidAnswerError", "user_label")
    # The event keeps the start of the error's message
    assert stopped["error"] and str(raised.value).startswith(stopped["error"])
