"""Engine, sampling and reasoning settings for the models that the pipelines load with vLLM.

Engine settings. Each model is listed by its folder name, and an unlisted model stops the
run at startup. A rule on substrings of the name would silently run a model whose name
lacks the substring, such as Qwen3.8-Flash-Next, without its settings.

Sampling settings. Every model in
every role (tested system, benchmark council, feedback grader, generator, validator)
samples its free step with a profile that its own generation_config.json or its model
card recommends, and then copies its answer into the JSON format greedily.
resolve_sampling reads only the keys that the file sets, the model's entry in the
overrides file replaces them, and the caller adds the role's budget and the base seed.
The overrides file defaults to DEFAULT_SAMPLING_OVERRIDES, the paper's values.

Reasoning formats. The model adapter reads how a model's reasoning closes
from the model's own tokenizer: paired single-token markers such as <think> and
</think>. A model whose files do not fit that general path gets an entry in
REASONING_OVERRIDES, as GPT-OSS does.
"""
from collections.abc import Collection
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from typing import Any

from utils.run_records import write_usage_record


logger = logging.getLogger(__name__)

# Context length of every engine, in every role: tested systems, benchmark council and
# generation. It must hold the prompt, the free answer and the copy, and an over-long
# request stops the run. 32,768 is the largest context that every model supports without
# stretching its positions (the Qwen2.5 systems stop there).
MAX_MODEL_LEN = 32768

# Budgets of the free step, reasoning included, in every role: reasoning that reaches its
# budget is closed, so the budget is large enough that this rarely happens.
DEFAULT_SYSTEM_MAX_TOKENS = 8192
DEFAULT_COUNCIL_MAX_TOKENS = 8192
DEFAULT_GENERATOR_MAX_TOKENS = 8192
DEFAULT_VALIDATOR_MAX_TOKENS = 8192

# Speed settings of every engine: CUDA graphs, at most 256 requests at a time and prefill
# chunks of 8,192 tokens, as in the models' own vLLM serving recipes.
ENGINE_MAX_NUM_SEQS = 256
ENGINE_MAX_NUM_BATCHED_TOKENS = 8192

# The sleep levels of vLLM's sleep mode that a run may choose for its engines (LLM.sleep): 1
# keeps the weights in pinned host memory between uses, 2 reads them again from the model's
# files, and no level shuts an engine down after each use. Level 1 changes only the speed; level 2
# can change a quantized model's answers (docs/REPRODUCIBILITY.md, section Sleep mode).
SLEEP_LEVELS: tuple[int, ...] = (1, 2)

# Token allowance of the copy into the format, the copy's own max_tokens. The launchers
# expose it as an option.
DEFAULT_COPY_MAX_TOKENS = 2048

# Base seed of every request. Retry r of a request uses DEFAULT_SEED + r, and
# with n samples per prompt, sample i of try r uses DEFAULT_SEED + r * n + i (see
# Model.answer_batch). The number of tries, MAX_TRIES, is in
# models/model.py next to the retry rule.
DEFAULT_SEED = 42

# Prompts per batch of a benchmark model call, and conversations per call of the simulated
# user: the value of every paper run
DEFAULT_BATCH_SIZE = 1024

# Mixture-of-experts models with a vision encoder: spread the experts over the GPUs and
# load only the language model.
_MOE_TEXT_ONLY: dict[str, Any] = {"enable_expert_parallel": True, "language_model_only": True}

# A larger limit of requests at a time, for the models that run faster with it than with
# ENGINE_MAX_NUM_SEQS
_MANY_REQUESTS: dict[str, Any] = {"max_num_seqs": 1024}

# Engine settings beyond the shared base of get_engine_kwargs, by model folder name.
MODEL_ENGINE_SETTINGS: dict[str, dict[str, Any]] = {
    # Simulated-user council and the three large tested systems
    "gpt-oss-120b": {**_MOE_TEXT_ONLY, **_MANY_REQUESTS},
    # Qwen3.5's own multi-token-prediction head proposes three tokens ahead; vLLM accepts a
    # proposed token only by the model's own distribution, so it changes only the speed
    "Qwen3.5-122B-A10B-FP8": {**_MOE_TEXT_ONLY,
                              "speculative_config": {"method": "mtp", "num_speculative_tokens": 3}},
    "NVIDIA-Nemotron-3-Super-120B-A12B-FP8": {
        "kv_cache_dtype": "fp8",
        # NVIDIA's vLLM command on the model card keeps the Mamba state in float32
        "mamba_ssm_cache_dtype": "float32",
        "enable_expert_parallel": True,
        # Its own MTP head with three proposed tokens, as NVIDIA's vLLM recipe uses it
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
    },
    # Dense tested systems: the shared base, a larger request limit for four of them and
    # Mistral's tokenizer mode
    "Qwen2.5-32B-Instruct": _MANY_REQUESTS,
    "Qwen2.5-Coder-32B-Instruct": _MANY_REQUESTS,
    "gemma-3-27b-it": {},
    # The repository ships its tokenizer only as Mistral's tekken.json. With vLLM's default
    # mode vLLM 0.32.0 builds a Hugging Face tokenizer without a chat template, so no prompt
    # can be rendered
    "Mistral-Small-3.2-24B-Instruct-2506": {"tokenizer_mode": "mistral", **_MANY_REQUESTS},
    "Qwen2.5-7B-Instruct": _MANY_REQUESTS,
    # The FP8 release Qwen/Qwen3.8-Flash-Next-FP8. Its n-gram embedding tables (vLLM's Engram)
    # stay on the GPUs instead of in pinned host memory, which the sleeping council also needs
    "Qwen3.8-Flash-Next-FP8": {**_MOE_TEXT_ONLY, "engram_config": {"cpu_offload": False}},
    # The light council of the demonstration's booth (not a model of the paper's runs): three small
    # mixture-of-experts models from three families whose weights fit on the GPUs together, so that
    # none sleeps between uses. Their sampling values are in configs/sampling_light.json.
    # google/gemma-4-26B-A4B-it (Gemma4ForConditionalGeneration, about 4B active parameters, BF16)
    "gemma-4-26B-A4B-it": {**_MOE_TEXT_ONLY},
    # Qwen/Qwen3.6-35B-A3B-FP8 (Qwen3_5MoeForConditionalGeneration, 3B active parameters)
    "Qwen3.6-35B-A3B-FP8": {**_MOE_TEXT_ONLY},
    # thinkingmachines/Inkling-2-Mini (Inkling2LoopForConditionalGeneration, 26B total and 3.5B active, mixed NVFP4 and
    # MXFP8, about 19 GiB). It needs a vLLM newer than the paper's 0.32.0 (0.35.0 nightly, per vLLM's recipe), so the
    # booth's light council runs in an environment of its own; no setting beyond the shared base until a run shows one
    "Inkling-2-Mini": {},
    # nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (NemotronHForCausalLM: Mamba-2, MoE and attention layers, 30B
    # total and 3B active, BF16, about 59 GiB), a candidate in place of Inkling 2 Mini (4 Dec 2026). Its <think>
    # markers take the general path. The Mamba state stays in float32, as its config.json and the paper's Nemotron
    # keep it (NVIDIA's single-H100 command lowers it to float16 only to save memory), and the KV cache in the
    # model's own precision
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": {"mamba_ssm_cache_dtype": "float32"},
    # openai/gpt-oss-20b (MXFP4 experts, about 3.6B active parameters), the smaller model of GPT-OSS: a night test
    # (5 Dec 2026) in place of Inkling 2 Mini, as in commit 22945c3
    "gpt-oss-20b": {**_MOE_TEXT_ONLY, **_MANY_REQUESTS},
}

# The paired markers of the general path. A model reasons with them when
# its tokenizer encodes each one as a single token, as the Qwen3.5 and Nemotron tokenizers do.
REASONING_MARKERS: tuple[str, str] = ("<think>", "</think>")
# Another pair of markers for a model whose tokenizer uses other ones, by model folder name.
# The paper's models need no entry. Gemma 4 opens its thinking channel with <|channel> (followed
# by the word "thought") and closes it with <channel|> (its chat_template.jinja); the light
# council's preflight (scripts/preflight_models.py) checks that both are single tokens.
MODEL_REASONING_MARKERS: dict[str, tuple[str, str]] = {
    "gemma-4-26B-A4B-it": ("<|channel>", "<channel|>"),
}


@dataclass(frozen=True)
class ReasoningOverride:
    """How a model's reasoning closes, for a model whose files do not fit the general path.

    Attributes:
        answer_header: The text that opens the header of the stated answer.
        header_end: The text that ends that header. The stated answer starts after the
            first header_end that follows the last answer_header, and the reasoning is
            closed once the free output holds both. Other tokens may come between them.
        closure: The text that the adapter appends to a free output that ended inside its
            reasoning, before the copy (a forced closure).
    """
    answer_header: str
    header_end: str
    closure: str


# Reasoning overrides by model folder name, next to MODEL_ENGINE_SETTINGS. GPT-OSS writes
# OpenAI's Harmony channels: its reasoning in the analysis channel, then its answer in the
# final channel, so it has no closing tag. Its final header may hold more
# tokens before <|message|>, as in "<|channel|>final <|constrain|>json<|message|>".
_HARMONY = ReasoningOverride(
    answer_header="<|channel|>final",
    header_end="<|message|>",
    closure="<|end|><|start|>assistant<|channel|>final<|message|>",
)
REASONING_OVERRIDES: dict[str, ReasoningOverride] = {
    "gpt-oss-120b": _HARMONY,
    "gpt-oss-20b": _HARMONY,
    # Inkling 2 writes its reasoning as a message of its own, <|message_model|><|content_thinking|>...<|end_message|>,
    # then its answer as another, <|message_model|><|content_text|>...: the stated answer starts after the
    # <|content_text|> of the last model message (its chat_template.jinja; vLLM's "inkling" reasoning parser)
    "Inkling-2-Mini": ReasoningOverride(
        answer_header="<|message_model|>",
        header_end="<|content_text|>",
        closure="<|end_message|><|message_model|><|content_text|>",
    ),
}

# Keys of a generation_config.json file that set a model's free-step sampling: the keys
# that vLLM v0.32.0 reads from the file (ModelConfig.get_diff_sampling_param), which
# include min_p and presence_penalty, and SamplingParams uses the same names.
# do_sample is not read, as vLLM does not read it, and max_new_tokens is not
# read, because the budget comes from the caller.
SAMPLING_CONFIG_KEYS: tuple[str, ...] = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                         "frequency_penalty", "repetition_penalty")


# The sampling values of every model of the paper's runs (configs/README.md explains each
# choice), the default of --sampling_overrides
DEFAULT_SAMPLING_OVERRIDES: str = str(Path(__file__).resolve().parents[1] / "configs" / "sampling.json")


def model_folder_name(model_name: str) -> str:
    """Return the last part of a model path or hub id, the key of the per-model tables."""
    return os.path.basename(os.path.normpath(model_name))


def is_own_model(own_model: str | None, model_name: str) -> bool | None:
    """Return whether model_name names own_model, or None when own_model is unknown.

    The generator records each question's writer as the folder name of its model path
    (generators.generator.model_tag), and the benchmark names each system by the
    folder name of its model path, while the council models are named by their paths or
    hub ids. Both sides are therefore compared by their folder name
    (utils.model_configs.model_folder_name), so that a path with a trailing slash or
    another parent folder still matches.
    """
    if own_model is None:
        return None
    # Exact equality: a model whose folder name only contains the other's, such as
    # gpt-oss-120b-v2 next to gpt-oss-120b, is another model
    return model_folder_name(model_name) == model_folder_name(own_model)


def load_engine_overrides(path: str | None) -> dict[str, dict[str, Any]]:
    """Read an engine-overrides file (--engine_overrides), or return no overrides.

    The file holds one machine's engine settings: a JSON object that maps a model folder name
    (a key of MODEL_ENGINE_SETTINGS) to the settings that replace or extend that model's entry,
    for example {"Qwen3.5-122B-A10B-FP8": {"gpu_memory_utilization": 0.97, "max_num_seqs": 32}}.

    Raises:
        ValueError: If the file is not an object of objects, or names a model that the
            engine-settings table does not list, so that a misspelt name cannot pass silently.
    """
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        overrides = json.load(f)
    if not isinstance(overrides, dict) or not all(isinstance(value, dict) for value in overrides.values()):
        raise ValueError(f"{path}: expected a JSON object that maps model folder names to objects of engine settings.")
    unknown = sorted(set(overrides) - set(MODEL_ENGINE_SETTINGS))
    if unknown:
        raise ValueError(f"{path}: unknown model folder names {unknown}. Known models: {sorted(MODEL_ENGINE_SETTINGS)}")
    return overrides


def get_engine_kwargs(model_name: str,
                      tensor_parallel_size: int,
                      *,
                      engine_overrides: dict[str, dict[str, Any]] | None = None,
                      max_num_seqs: int | None = None,
                      gpu_memory_utilization: float | None = None,
                      quantization: str | None = None) -> dict[str, Any]:
    """Return the vLLM engine arguments of one model: the shared base, the model's own settings and the run's.

    The shared base includes the context of MAX_MODEL_LEN tokens and the speed settings
    above: CUDA graphs and 8,192-token prefill chunks. The model's entry in
    MODEL_ENGINE_SETTINGS comes next, then the machine's settings for the model from
    engine_overrides (load_engine_overrides). The run's values come last, each only when it
    is given: max_num_seqs (otherwise the entry's limit or ENGINE_MAX_NUM_SEQS), the GPU
    memory share and a quantization method.

    Raises:
        ValueError: If the model is not listed in MODEL_ENGINE_SETTINGS, so that a new
            model cannot run with settings chosen by accident.
    """
    folder_name = model_folder_name(model_name)
    if folder_name not in MODEL_ENGINE_SETTINGS:
        raise ValueError(
            f"No engine settings for model '{folder_name}' ({model_name}). "
            f"Add it to MODEL_ENGINE_SETTINGS in utils/model_configs.py. "
            f"Known models: {sorted(MODEL_ENGINE_SETTINGS)}"
        )
    engine_kwargs: dict[str, Any] = {
        "max_model_len": MAX_MODEL_LEN,
        "max_num_batched_tokens": ENGINE_MAX_NUM_BATCHED_TOKENS,
        "max_num_seqs": ENGINE_MAX_NUM_SEQS,
        "enable_prefix_caching": True,
        # CUDA graphs
        "enforce_eager": False,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": 0.9,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        # The copy into the format is compact JSON. vLLM v0.32.0 reads
        # disable_any_whitespace only from this engine setting, which needs an explicit
        # backend, so a schema that xgrammar rejects fails instead of falling back
        "structured_outputs_config": {"backend": "xgrammar", "disable_any_whitespace": True},
    }
    engine_kwargs.update(deepcopy(MODEL_ENGINE_SETTINGS[folder_name]))
    engine_kwargs.update(deepcopy((engine_overrides or {}).get(folder_name, {})))
    if max_num_seqs is not None:
        engine_kwargs["max_num_seqs"] = max_num_seqs
    if gpu_memory_utilization is not None:
        engine_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    if quantization:
        engine_kwargs["quantization"] = quantization
    return engine_kwargs


def read_generation_config(model_name: str) -> tuple[str, dict[str, Any]] | None:
    """Read a model's generation_config.json from its local folder or from the Hugging Face cache.

    Returns:
        The path and the values of the file, or None when the model has no readable file.
    """
    if os.path.isdir(model_name):
        path = os.path.join(model_name, "generation_config.json")
        if not os.path.isfile(path):
            return None
    else:
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(repo_id=model_name, filename="generation_config.json")
        except Exception as e:
            logger.warning("Cannot read generation_config.json of %s (%s: %s)", model_name, type(e).__name__, e)
            return None
    with open(path, encoding="utf-8") as f:
        return path, json.load(f)


def load_sampling_overrides(path: str | None, extra_models: Collection[str] = ()) -> dict[str, dict[str, Any]]:
    """Read the optional sampling overrides file.

    The file is a JSON object that maps a model folder name to the sampling values that
    replace the values of that model's generation_config.json, for example
    {"Qwen3.5-122B-A10B-FP8": {"temperature": 1.0, "top_p": 1.0}}. The values apply to the
    model in every role that reads the file: the benchmark's council and graders read the file of
    --sampling_overrides, and its tested systems the file of --system_sampling_overrides.

    The file may list models that the current launch does not run, so that one file can
    serve every launch. Besides the models of MODEL_ENGINE_SETTINGS, it may name the
    extra_models, such as the tested systems of an OpenAI-compatible server, which need no
    engine settings.

    Raises:
        ValueError: If the file is not such an object, if a key is not a known model
            folder name, or if an entry sets a key outside SAMPLING_CONFIG_KEYS, such as
            max_tokens, seed or n, which come from the launcher.
    """
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        overrides = json.load(f)
    if not isinstance(overrides, dict) or not all(isinstance(v, dict) for v in overrides.values()):
        raise ValueError(f"{path}: expected a JSON object that maps model folder names to objects of sampling values")
    # A misspelt key would match no model, which would then sample with its file values
    # instead of the values written here, without any error
    known = set(MODEL_ENGINE_SETTINGS) | set(extra_models)
    unknown = sorted(name for name in overrides if name not in known)
    if unknown:
        raise ValueError(
            f"{path}: unknown model folder names {unknown}. "
            f"Known models: {sorted(known)}"
        )
    # An entry replaces file values, so it holds the same keys. The budget, the seed and
    # the number of samples come from the launcher.
    for folder_name, values in overrides.items():
        other_keys = sorted(key for key in values if key not in SAMPLING_CONFIG_KEYS)
        if other_keys:
            raise ValueError(
                f"{path}: the entry for '{folder_name}' sets {', '.join(other_keys)}. "
                f"An entry may set only {', '.join(SAMPLING_CONFIG_KEYS)}; the budget, the seed "
                f"and n come from the launcher."
            )
    return overrides


@lru_cache(maxsize=1)
def _paper_sampling_models() -> frozenset[str]:
    """The model folder names that the paper's sampling file covers."""
    with open(DEFAULT_SAMPLING_OVERRIDES, encoding="utf-8") as f:
        return frozenset(json.load(f))


def resolve_sampling(model_name: str,
                     overrides_by_model: dict[str, dict[str, Any]],
                     max_tokens: int,
                     seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Resolve the free-step sampling settings of one model, in any role.

    The values are the keys of SAMPLING_CONFIG_KEYS that the model's generation_config.json
    sets. Unset keys keep vLLM's defaults, as when vLLM reads the file itself. The model's
    entry in the overrides file replaces them. A model without the file needs an entry,
    which holds the values of its model card. The budget and the base seed come from the
    caller, never from the file or the overrides.

    Args:
        model_name: A local model folder or a Hugging Face model id.
        overrides_by_model: The overrides file, as load_sampling_overrides returns it.
        max_tokens: The role's budget for the free step, reasoning included.
        seed: The base seed of every request.

    Returns:
        A record for the run metadata with the model, the source of the values
        ("generation_config.json" or "overrides file only"), the model's overrides entry
        (or None) and the resolved sampling kwargs ("resolved"). The caller passes the
        resolved kwargs to the model, with "n" added where a role samples several answers.

    Raises:
        FileNotFoundError: If the model has no readable generation_config.json and no
            entry in the overrides file. A silent fallback to vLLM's defaults would change
            the tested condition without a trace.
    """
    overrides = overrides_by_model.get(model_folder_name(model_name))
    config = read_generation_config(model_name)
    # A sampling file of one's own replaces the paper's file whole, so a model that only the
    # paper's file covers falls back to its generation_config.json, which can differ from it
    if overrides is None and overrides_by_model and model_folder_name(model_name) in _paper_sampling_models():
        logger.warning("%s has no entry in the run's sampling file, so it samples with the values of its "
                       "generation_config.json, not with the paper's values in %s.", model_name, DEFAULT_SAMPLING_OVERRIDES)
    if config is None:
        if overrides is None:
            raise FileNotFoundError(
                f"{model_name} has no readable generation_config.json. Write the sampling values of "
                f"its model card into the overrides file that --sampling_overrides passes."
            )
        logger.warning("%s has no readable generation_config.json; using only its entry in the overrides file: %s",
                       model_name, overrides)
        path, file_values = None, None
        values: dict[str, Any] = {}
        source = "overrides file only"
    else:
        path, file_values = config
        values = {key: file_values[key] for key in SAMPLING_CONFIG_KEYS if file_values.get(key) is not None}
        source = "generation_config.json"
    values.update(overrides or {})
    resolved = {**values, "max_tokens": max_tokens, "seed": seed}

    logger.info("Sampling values for %s (%s): %s", model_name, path or source, resolved)
    write_usage_record({
        "event": "sampling_defaults",
        "model": model_name,
        "source": path,
        "file_values": file_values,
        "overrides": overrides,
        "resolved": resolved,
    })
    return {"model": model_name, "source": source, "overrides": overrides, "resolved": resolved}
