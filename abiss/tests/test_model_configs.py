"""Tests of the rules in utils/model_configs.py: how a model's engine settings and its free-step sampling are built.

The tests use made-up models and temporary model folders, so they do not restate the settings
of the published models. tests/contracts/test_models.py checks that the per-model tables are
consistent.
"""
import json
import logging
import re

import pytest

from utils import model_configs
from utils.model_configs import (
    DEFAULT_SAMPLING_OVERRIDES,
    ENGINE_MAX_NUM_SEQS,
    MAX_MODEL_LEN,
    MODEL_ENGINE_SETTINGS,
    get_engine_kwargs,
    load_engine_overrides,
    load_sampling_overrides,
    resolve_sampling,
)


def _model_folder(tmp_path, name: str, generation_config: dict | None) -> str:
    folder = tmp_path / name
    folder.mkdir()
    if generation_config is not None:
        (folder / "generation_config.json").write_text(json.dumps(generation_config))
    return str(folder)


def test_a_models_own_settings_apply_over_the_shared_base(monkeypatch):
    monkeypatch.setitem(MODEL_ENGINE_SETTINGS, "new-model", {"kv_cache_dtype": "fp8", "enforce_eager": True})

    engine_kwargs = get_engine_kwargs("/models/new-model", 3, max_num_seqs=8)

    assert (engine_kwargs["kv_cache_dtype"], engine_kwargs["enforce_eager"]) == ("fp8", True)
    # The protocol's context, the caller's request limit and GPU count, and the shared setting of the copy
    assert (engine_kwargs["max_model_len"], engine_kwargs["max_num_seqs"], engine_kwargs["tensor_parallel_size"]) == \
        (MAX_MODEL_LEN, 8, 3)
    assert engine_kwargs["structured_outputs_config"]["disable_any_whitespace"] is True


def test_request_limit_is_the_models_own_unless_the_caller_sets_one(monkeypatch):
    monkeypatch.setitem(MODEL_ENGINE_SETTINGS, "fast-model", {"max_num_seqs": 7})
    monkeypatch.setitem(MODEL_ENGINE_SETTINGS, "plain-model", {})

    assert get_engine_kwargs("/models/fast-model", 2)["max_num_seqs"] == 7
    assert get_engine_kwargs("/models/plain-model", 2)["max_num_seqs"] == ENGINE_MAX_NUM_SEQS
    # An explicit limit, such as a one-GPU user's --max_num_seqs, replaces both
    assert get_engine_kwargs("/models/fast-model", 1, max_num_seqs=64)["max_num_seqs"] == 64


def test_engine_overrides_apply_after_the_models_entry_and_before_the_runs_values(monkeypatch):
    """A machine's file replaces the model's entry, and the run's explicit values replace the file's."""
    monkeypatch.setitem(MODEL_ENGINE_SETTINGS, "tuned-model", {"max_num_seqs": 7, "enforce_eager": False})
    overrides = {"tuned-model": {"max_num_seqs": 32, "gpu_memory_utilization": 0.97}}

    from_file = get_engine_kwargs("/models/tuned-model", 1, engine_overrides=overrides)
    assert (from_file["max_num_seqs"], from_file["gpu_memory_utilization"], from_file["enforce_eager"]) == (32, 0.97, False)
    explicit = get_engine_kwargs("/models/tuned-model", 1, engine_overrides=overrides, max_num_seqs=64,
                                 gpu_memory_utilization=0.8)
    assert (explicit["max_num_seqs"], explicit["gpu_memory_utilization"]) == (64, 0.8)


def test_an_engine_overrides_file_that_names_an_unknown_model_is_refused(tmp_path):
    """A misspelt model name would otherwise leave the model's settings unchanged without any error."""
    known = sorted(MODEL_ENGINE_SETTINGS)[0]
    path = tmp_path / "engine_overrides.json"
    path.write_text(json.dumps({known: {"gpu_memory_utilization": 0.5}}))
    assert load_engine_overrides(str(path)) == {known: {"gpu_memory_utilization": 0.5}}
    assert load_engine_overrides(None) == {}
    path.write_text(json.dumps({"not-a-listed-model": {}}))
    with pytest.raises(ValueError, match="not-a-listed-model"):
        load_engine_overrides(str(path))


def test_the_runs_values_apply_after_the_models_entry(monkeypatch):
    """The run's request limit, GPU memory share and quantization replace the model's entry, each only when given."""
    monkeypatch.setitem(MODEL_ENGINE_SETTINGS, "tuned-model", {"gpu_memory_utilization": 0.5, "max_num_seqs": 7})

    given = get_engine_kwargs("/models/tuned-model", 1, max_num_seqs=64, gpu_memory_utilization=0.8, quantization="fp8")
    assert (given["max_num_seqs"], given["gpu_memory_utilization"], given["quantization"]) == (64, 0.8, "fp8")
    entry_only = get_engine_kwargs("/models/tuned-model", 1)
    assert (entry_only["max_num_seqs"], entry_only["gpu_memory_utilization"]) == (7, 0.5)
    assert "quantization" not in entry_only


def test_an_unknown_model_stops_the_run():
    # A model is found by its folder name, also through a path with a trailing slash
    known = next(iter(MODEL_ENGINE_SETTINGS))
    assert get_engine_kwargs(f"/models/{known}/", 2)["max_model_len"] == MAX_MODEL_LEN
    # A name that only contains a listed name gets no settings by accident
    with pytest.raises(ValueError, match=re.escape(f"{known}-v2")):
        get_engine_kwargs(f"/models/{known}-v2", 2)


def test_sampling_reads_only_the_model_file_keys(tmp_path):
    # The sampling keys that vLLM reads from the file count, frequency_penalty included, and
    # do_sample does not; the budget and the seed come from the caller, not from
    # max_new_tokens or the file; another model's overrides entry does not apply
    path = _model_folder(tmp_path, "some-model",
                         {"do_sample": False, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                          "presence_penalty": 1.5, "frequency_penalty": 0.3, "repetition_penalty": 1.05,
                          "max_new_tokens": 512, "bos_token_id": 1})
    overrides = {"some-model": {"top_p": 0.95}, "other-model": {"temperature": 0.1}}

    record = resolve_sampling(path, overrides, max_tokens=4096, seed=7)

    assert record["source"] == "generation_config.json"
    assert record["resolved"] == {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                                  "presence_penalty": 1.5, "frequency_penalty": 0.3, "repetition_penalty": 1.05,
                                  "max_tokens": 4096, "seed": 7}


def test_model_without_generation_config_needs_an_overrides_entry(tmp_path):
    # The entry holds the values of the model card. Gemma is a real case: its repository is
    # gated, so its files may not be readable
    path = _model_folder(tmp_path, "model-without-file", None)

    with pytest.raises(FileNotFoundError):
        resolve_sampling(path, {}, max_tokens=2048)

    card_values = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    record = resolve_sampling(path, {"model-without-file": card_values}, max_tokens=2048)
    assert record["source"] == "overrides file only"
    assert record["resolved"] == {**card_values, "max_tokens": 2048, "seed": model_configs.DEFAULT_SEED}


def test_overrides_file_may_set_only_sampling_keys(tmp_path):
    known = next(iter(MODEL_ENGINE_SETTINGS))
    good = tmp_path / "good.json"
    good.write_text(json.dumps({known: {"temperature": 1.0, "presence_penalty": 1.5}}))
    assert load_sampling_overrides(str(good)) == {known: {"temperature": 1.0, "presence_penalty": 1.5}}
    assert load_sampling_overrides(None) == {}

    # The budget, the seed and the number of samples come from the launcher
    for bad_values in ({"max_tokens": 4096}, {"seed": 1}, {"n": 2}, {"do_sample": False}):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({known: bad_values}))
        with pytest.raises(ValueError, match=re.escape(known)):
            load_sampling_overrides(str(bad))


def test_overrides_file_refuses_unknown_model_names(tmp_path):
    # A misspelt name, here in another letter case, would match no model, which would then
    # keep its file values without any error
    known = next(iter(MODEL_ENGINE_SETTINGS))
    misspelt = known.swapcase()
    path = tmp_path / "overrides.json"
    path.write_text(json.dumps({known: {"temperature": 1.0}, misspelt: {"top_p": 0.9}}))
    with pytest.raises(ValueError, match=re.escape(misspelt)):
        load_sampling_overrides(str(path))
    # A model behind a server has no engine settings, so the file may name it only when it is a served system
    served = tmp_path / "served.json"
    served.write_text(json.dumps({"gpt-4.1-mini": {"temperature": 1.0}}))
    with pytest.raises(ValueError, match="unknown model folder names"):
        load_sampling_overrides(str(served))
    assert load_sampling_overrides(str(served), extra_models=["gpt-4.1-mini"]) == {"gpt-4.1-mini": {"temperature": 1.0}}


def test_a_sampling_file_without_a_model_of_the_papers_file_warns(tmp_path, caplog):
    """A sampling file of one's own replaces the paper's whole, so a model that only the paper's file
    covers samples with its generation_config.json, which for Qwen3.5 is another profile. The run says so;
    the paper's own file gives no warning."""
    model = _model_folder(tmp_path, "Qwen3.5-122B-A10B-FP8", {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
    with caplog.at_level(logging.WARNING, logger="utils.model_configs"):
        resolve_sampling(model, {"gpt-oss-120b": {"temperature": 1.0}}, 8192)
    assert "not with the paper's values" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="utils.model_configs"):
        resolve_sampling(model, load_sampling_overrides(DEFAULT_SAMPLING_OVERRIDES), 8192)
    assert "not with the paper's values" not in caplog.text
