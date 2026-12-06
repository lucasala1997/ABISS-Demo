"""Contract of the per-model tables in utils/model_configs.py.

Run `pytest tests/contracts` after you add a model or change its settings. A model is added in
utils/model_configs.py under its folder name, the last part of the path that the launchers
pass: an entry in MODEL_ENGINE_SETTINGS (with its limit of requests at a time where it differs
from the default), and where needed an entry in REASONING_OVERRIDES (how its reasoning closes,
when its tokenizer has no single-token <think> and </think> markers). A run also needs the model's
sampling values: its generation_config.json, or an entry in the overrides file of
--sampling_overrides.

The code ignores a key that names no model of MODEL_ENGINE_SETTINGS without any error, and a
wrong sampling key fails only on the GPU, after the model has loaded. These tests catch both
on a CPU, without the model's files. They do not check the model's own files (its tokenizer,
reasoning markers and chat template); the model's first run logs what the adapter read from
them. Each failure names the table, the model and what to fix.
"""
from pathlib import Path

import pytest

# Imported before models.model_vllm: it registers a stub vllm package when vLLM is not installed
import tests.helpers.fake_vllm  # noqa: F401
from models.model_vllm import answer_start, read_reasoning_markers  # noqa: E402
from utils.model_configs import (  # noqa: E402
    DEFAULT_SAMPLING_OVERRIDES,
    MODEL_ENGINE_SETTINGS,
    MODEL_REASONING_MARKERS,
    REASONING_OVERRIDES,
    SAMPLING_CONFIG_KEYS,
    get_engine_kwargs,
    load_sampling_overrides,
)

MODELS = sorted(MODEL_ENGINE_SETTINGS)


@pytest.mark.parametrize("table_name, table", [("REASONING_OVERRIDES", REASONING_OVERRIDES),
                                               ("MODEL_REASONING_MARKERS", MODEL_REASONING_MARKERS)],
                         ids=["REASONING_OVERRIDES", "MODEL_REASONING_MARKERS"])
def test_every_per_model_entry_names_a_model_with_engine_settings(table_name, table):
    unknown = sorted(set(table) - set(MODEL_ENGINE_SETTINGS))
    assert not unknown, (
        f"{table_name} in utils/model_configs.py has entries for {unknown}, which are not keys of "
        f"MODEL_ENGINE_SETTINGS. The code ignores such an entry without any error, so the model would run "
        f"without it. Write the key exactly as the model's folder name in MODEL_ENGINE_SETTINGS, or add the "
        f"model there.")


@pytest.mark.parametrize("model", sorted(model for model, entry in MODEL_ENGINE_SETTINGS.items()
                                         if "max_num_seqs" in entry))
def test_request_limits_are_positive_integers(model):
    limit = MODEL_ENGINE_SETTINGS[model]["max_num_seqs"]
    assert isinstance(limit, int) and not isinstance(limit, bool) and limit > 0, (
        f"MODEL_ENGINE_SETTINGS['{model}']['max_num_seqs'] in utils/model_configs.py is {limit!r}. It is the "
        f"model's limit of requests at a time, so it must be a positive integer.")


@pytest.mark.parametrize("model", MODELS)
def test_engine_settings_leave_the_callers_values_and_the_copy_setting_alone(model, monkeypatch):
    # The context, the request limit and the GPU count come from the caller, and the copy into
    # the JSON format needs the shared structured-output setting. A model's entry that set one
    # of them would silently replace it
    monkeypatch.setitem(MODEL_ENGINE_SETTINGS, "model-without-own-settings", {})
    shared = get_engine_kwargs("model-without-own-settings", 3, max_num_seqs=56)

    engine_kwargs = get_engine_kwargs(model, 3, max_num_seqs=56)

    for key, reason in (
            ("max_model_len", "The context length of every model is MAX_MODEL_LEN in utils/model_configs.py."),
            ("max_num_seqs", "An explicit --max_num_seqs must replace the model's own limit."),
            ("tensor_parallel_size", "The launcher sets the GPU count with --tensor_parallel_size."),
            ("structured_outputs_config", "The copy into the JSON format needs the shared setting of "
                                          "get_engine_kwargs.")):
        assert engine_kwargs[key] == shared[key], (
            f"MODEL_ENGINE_SETTINGS['{model}'] in utils/model_configs.py replaces {key}. {reason} "
            f"Remove {key} from the model's entry.")


class _CharacterTokenizer:
    """Encodes each character as one token, so that a token sequence holds another exactly when its text does."""
    eos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(character) for character in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


@pytest.mark.parametrize("model", sorted(REASONING_OVERRIDES))
def test_each_reasoning_override_closure_opens_the_answer(model):
    # When the budget cuts a reasoning, the adapter appends the override's closure and the copy
    # follows it directly. The closure must therefore end with a complete answer header, or the
    # copy would be written inside the reasoning
    override = REASONING_OVERRIDES[model]
    assert override.answer_header and override.header_end, (
        f"REASONING_OVERRIDES['{model}'] in utils/model_configs.py has an empty answer_header or header_end.")
    markers = read_reasoning_markers(_CharacterTokenizer(), f"/models/{model}")
    assert markers is not None
    closure = list(markers.closure)
    assert answer_start(markers, closure) == len(closure), (
        f"REASONING_OVERRIDES['{model}'] in utils/model_configs.py has the closure {override.closure!r}, which "
        f"does not end with its answer header: {override.answer_header!r}, then {override.header_end!r}, with "
        f"nothing after it. Write the closure so that the answer starts right after it.")


# The committed sampling values of the paper's runs, the default of --sampling_overrides
SAMPLING_FILE = Path(__file__).resolve().parents[2] / "configs" / "sampling.json"


# The nine models of the paper's runs: the council and the tested systems
PAPER_MODELS = (
    "gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8", "Qwen2.5-7B-Instruct",
    "Qwen2.5-32B-Instruct", "Qwen2.5-Coder-32B-Instruct", "gemma-3-27b-it", "Mistral-Small-3.2-24B-Instruct-2506",
    "Qwen3.8-Flash-Next-FP8",
)


def test_committed_sampling_file_names_every_paper_model():
    # The file holds the paper's protocol: a model registered later needs its own overrides file,
    # not an edit of this one
    overrides = load_sampling_overrides(str(SAMPLING_FILE))
    missing = sorted(set(PAPER_MODELS) - set(overrides))
    assert not missing, (
        f"configs/sampling.json has no entry for {missing}. The paper's runs passed this file, so these models "
        f"would sample with values that nobody reviewed.")
    assert set(PAPER_MODELS) <= set(MODEL_ENGINE_SETTINGS)
    assert Path(DEFAULT_SAMPLING_OVERRIDES) == SAMPLING_FILE
