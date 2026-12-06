"""models.parallel: the models of a council at once when every engine stays awake (ABISS_PARALLEL_MODELS=1)."""
import threading
from types import SimpleNamespace

import pytest

from models.parallel import PARALLEL_MODELS_ENV_VAR, can_overlap, map_models

MODELS = [SimpleNamespace(model_name=name) for name in ("a", "b", "c")]


def test_off_by_default_the_models_run_one_after_the_other(monkeypatch):
    monkeypatch.delenv(PARALLEL_MODELS_ENV_VAR, raising=False)
    threads = []
    assert map_models(lambda m: threads.append(threading.get_ident()) or m.model_name, MODELS) == ["a", "b", "c"]
    assert set(threads) == {threading.get_ident()}


def test_on_the_calls_overlap_and_keep_the_models_order(monkeypatch):
    monkeypatch.setenv(PARALLEL_MODELS_ENV_VAR, "1")
    barrier = threading.Barrier(len(MODELS), timeout=5)  # passes only when all three calls run at once

    def call(model):
        barrier.wait()
        return model.model_name

    assert map_models(call, MODELS) == ["a", "b", "c"]


def test_two_instances_of_one_model_share_an_engine_and_never_overlap(monkeypatch):
    monkeypatch.setenv(PARALLEL_MODELS_ENV_VAR, "1")
    assert not can_overlap([SimpleNamespace(model_name="a"), SimpleNamespace(model_name="a")])


def test_a_failure_is_raised_after_every_call_has_ended(monkeypatch):
    monkeypatch.setenv(PARALLEL_MODELS_ENV_VAR, "1")
    ended = []

    def call(model):
        if model.model_name == "a":
            raise RuntimeError("a failed")
        ended.append(model.model_name)

    with pytest.raises(RuntimeError, match="a failed"):
        map_models(call, MODELS)
    assert sorted(ended) == ["b", "c"]
