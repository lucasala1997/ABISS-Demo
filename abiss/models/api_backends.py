"""The API backends of the models and their options: the tested systems' in do_interaction.py
(--system_backend), and the council's in do_question_generation.py (--council_backend).

- vllm (the default): a local vLLM engine per system, the paper's setup (models/model_vllm.py).
- openai_compatible: a chat-completions server, such as a vLLM or SGLang server or a local
  proxy, with the paper's two steps: a free answer and a copy into the format when the
  answer does not end with a fitting JSON (models/model_openai_compatible.py).
- openai: OpenAI's Responses API, one request per answer with the output constrained to the
  format, through the openai SDK (models/model_provider_api.py).
- anthropic: Anthropic's Messages API, the same, through the anthropic SDK.

build_model builds a model on any of them, so that both entry points build their models alike.

The two SDKs are optional (requirements-api.txt). This module imports neither, so --help and
a vLLM run never need them; api_config_from_arguments imports the chosen one before any model
loads.

In the benchmark, the simulated user and the feedback graders always run on vLLM. In the
generation, one backend serves the whole council, writers and validators. The options of one
backend are refused with another, because they would have no effect. The transport options may
sit in a machine file; every other API option belongs to one launch (utils/run_config.py).
"""
import argparse
import logging
from typing import Any

from .api_transport import APIConfig, check_key_variable
from utils.run_records import write_usage_record
from .model import Model
from .model_openai_compatible import OPENAI_COMPATIBLE_BACKEND, ModelOpenAICompatible
from .model_provider_api import (
    ANTHROPIC_API_VERSION,
    ANTHROPIC_BACKEND,
    DEFAULT_REASONING_EFFORT,
    OPENAI_BACKEND,
    REASONING_EFFORTS,
    SAMPLING_KEYS,
    ModelAnthropicMessages,
    ModelOpenAIResponses,
    ReasoningConfig,
    load_sdk,
)
from utils.model_configs import model_folder_name, resolve_sampling


VLLM_BACKEND = "vllm"
PROVIDER_BACKENDS: tuple[str, ...] = (OPENAI_BACKEND, ANTHROPIC_BACKEND)
# The largest system budget that an unstreamed Anthropic request answers well within the default time limit
LONG_UNSTREAMED_BUDGET = 8192
SYSTEM_BACKENDS: tuple[str, ...] = (VLLM_BACKEND, OPENAI_COMPATIBLE_BACKEND, *PROVIDER_BACKENDS)
# The API root of each provider, as its SDK's base_url takes it: the openai SDK appends
# /responses and the anthropic SDK /v1/messages. --api_base_url replaces it, for example for a proxy
DEFAULT_BASE_URLS: dict[str, str] = {OPENAI_BACKEND: "https://api.openai.com/v1",
                                     ANTHROPIC_BACKEND: "https://api.anthropic.com"}
# Options that only the generic backend reads, and options that only the provider backends read
COPY_OPTIONS: tuple[str, ...] = ("api_token_limit_parameter", "api_structured_output")
REASONING_OPTIONS: tuple[str, ...] = ("api_reasoning", "api_reasoning_effort", "api_reasoning_summary")


SYSTEM_BACKEND_HELP = ("Backend of the tested systems: local vLLM engines (default); an OpenAI-compatible "
                       "chat-completions server, such as a vLLM or SGLang server, with the paper's two steps; "
                       "or OpenAI's Responses API or Anthropic's Messages API, one request per answer with "
                       "the output constrained to the format. The simulated user and the graders always run on vLLM")


def add_api_arguments(parser: argparse.ArgumentParser, backend_option: str = "system_backend",
                      backend_help: str = SYSTEM_BACKEND_HELP) -> None:
    """Add the backend option, named backend_option, and the API options to an entry point's parser."""
    parser.add_argument(f"--{backend_option}", choices=list(SYSTEM_BACKENDS), default=VLLM_BACKEND,
                        help=backend_help)
    parser.add_argument("--api_base_url", type=str, default=None,
                        help="API root of the server, for example http://localhost:8000/v1. Required for "
                             "openai_compatible; openai and anthropic default to the provider's own "
                             "(https://api.openai.com/v1, https://api.anthropic.com without /v1)")
    parser.add_argument("--api_key_env", type=str, default=None,
                        help="Name of the environment variable that holds the API key (never the key itself). "
                             "Required for openai and anthropic. Without it, requests carry no key")
    parser.add_argument("--api_timeout", type=float, default=600.0, help="Time limit of one request, in seconds")
    parser.add_argument("--api_max_retries", type=int, default=3,
                        help="Retries of a request after a server or connection error (for openai and anthropic, "
                             "the SDK's retries); then the run stops")
    parser.add_argument("--api_max_concurrency", type=int, default=8, help="Requests in flight at once")
    parser.add_argument("--api_token_limit_parameter", choices=["max_tokens", "max_completion_tokens"],
                        default="max_tokens",
                        help="openai_compatible only: request field of the token limit")
    parser.add_argument("--api_structured_output", choices=["json_schema", "json_object"], default="json_schema",
                        help="openai_compatible only: format of the fallback copy, the request's JSON schema or "
                             "any JSON object for servers that refuse a schema whose root is a union")
    parser.add_argument("--api_reasoning", choices=["on", "off"], default="on",
                        help="openai and anthropic only: ask for the provider's reasoning (default), which is "
                             "where a system reasons, because its visible answer is only the JSON. 'off' is for "
                             "models without reasoning, which then answer with the JSON alone")
    parser.add_argument("--api_reasoning_effort", type=str, default=None,
                        choices=sorted({effort for efforts in REASONING_EFFORTS.values() for effort in efforts}),
                        help=f"openai and anthropic only: the effort level of every request (default "
                             f"{DEFAULT_REASONING_EFFORT}, for both providers). OpenAI: "
                             f"{', '.join(REASONING_EFFORTS[OPENAI_BACKEND])}; Anthropic: "
                             f"{', '.join(REASONING_EFFORTS[ANTHROPIC_BACKEND])}. A model may take fewer")
    parser.add_argument("--api_reasoning_summary", choices=["on", "off"], default="on",
                        help="openai and anthropic only: ask for a summary of the reasoning, which the trace "
                             "log keeps (default on)")


def check_api_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace, given: set[str],
                        backend_option: str = "system_backend", budget: int | None = None) -> None:
    """Stop with a usage error when the backend options do not fit together.

    An option that the chosen backend does not read is refused when the command line gives it,
    because it would have no effect. given holds the options, by dest, that the command line
    itself gives (utils.run_config.command_line_options): a machine file serves the launches of
    every backend, so its transport settings never count here. budget is the largest token
    budget of a request, for the warning on Anthropic's unstreamed requests (default:
    --system_max_tokens).
    """
    backend = getattr(args, backend_option)
    if budget is None:
        budget = getattr(args, "system_max_tokens", 0)

    def changed(names) -> list[str]:
        return sorted(name for name in names if name in given)

    def refuse(names, needs: str) -> None:
        if names:
            parser.error(f"--{', --'.join(names)} {'needs' if len(names) == 1 else 'need'} {needs}")

    if backend == VLLM_BACKEND:
        refuse(changed(name for name in vars(args) if name.startswith("api_")), f"an API backend (--{backend_option})")
        return
    if backend == OPENAI_COMPATIBLE_BACKEND:
        if not args.api_base_url:
            parser.error(f"--{backend_option} openai_compatible requires --api_base_url")
        refuse(changed(REASONING_OPTIONS), f"--{backend_option} openai or anthropic")
        return
    refuse(changed(COPY_OPTIONS), f"--{backend_option} openai_compatible")
    if not args.api_key_env:
        parser.error(f"--{backend_option} {backend} requires --api_key_env, the name of the variable that holds the key")
    if args.api_reasoning_effort is not None:
        if args.api_reasoning == "off":
            parser.error("--api_reasoning_effort needs --api_reasoning on")
        if args.api_reasoning_effort not in REASONING_EFFORTS[backend]:
            parser.error(f"--api_reasoning_effort for {backend} must be one of "
                         f"{', '.join(REASONING_EFFORTS[backend])}")
    # Anthropic's requests are not streamed: an answer must arrive within --api_timeout
    if backend == ANTHROPIC_BACKEND and budget > LONG_UNSTREAMED_BUDGET:
        logging.warning("--%s anthropic sends each request without streaming, and a budget of %d tokens "
                        "may take longer than --api_timeout (%.0f s) to answer; the SDK then retries the request, "
                        "and the run stops after its retries. Raise --api_timeout, or keep the budget at %d.",
                        backend_option, budget, args.api_timeout, LONG_UNSTREAMED_BUDGET)


def api_config_from_arguments(args: argparse.Namespace, backend_option: str = "system_backend") -> APIConfig:
    """Build the server settings from an entry point's options, and check that the key's variable is set.

    For a provider backend, it also imports the provider's SDK.

    Raises:
        ValueError: If a setting is invalid (see APIConfig), the variable that --api_key_env
            names is not set, or a provider's SDK is missing or too old (load_sdk), so that
            the run stops before any model loads.
    """
    backend = getattr(args, backend_option)
    check_key_variable(args.api_key_env)
    if backend in PROVIDER_BACKENDS:
        load_sdk(backend)
    return APIConfig(base_url=args.api_base_url or DEFAULT_BASE_URLS[backend],
                     api_key_env=args.api_key_env, timeout_seconds=args.api_timeout,
                     max_retries=args.api_max_retries, max_concurrency=args.api_max_concurrency,
                     token_limit_parameter=args.api_token_limit_parameter,
                     structured_output=args.api_structured_output)


def reasoning_config_from_arguments(args: argparse.Namespace) -> ReasoningConfig:
    """The provider backends' reasoning settings from an entry point's options."""
    return ReasoningConfig(enabled=args.api_reasoning == "on", effort=args.api_reasoning_effort,
                           summary=args.api_reasoning_summary == "on")


def api_run_settings(backend: str, config: APIConfig, reasoning: ReasoningConfig) -> dict[str, Any]:
    """The settings that decide what an API system answers, for the run settings (run_metadata.system_backend).

    For the generic backend: the server, the token field and the copy format. For a provider:
    the server, the API and the reasoning settings.
    """
    if backend == OPENAI_COMPATIBLE_BACKEND:
        return {"name": backend, "base_url": config.base_url,
                "token_limit_parameter": config.token_limit_parameter, "structured_output": config.structured_output}
    return {"name": backend, "base_url": config.base_url,
            "api": "responses" if backend == OPENAI_BACKEND else f"messages {ANTHROPIC_API_VERSION}",
            "output": "strict json_schema, one request per answer",
            "reasoning": "on" if reasoning.enabled else "off",
            # The effort that every request asks for; None only with reasoning off, when no
            # request carries an effort
            "reasoning_effort": reasoning.requested_effort(),
            "reasoning_summary": "on" if reasoning.enabled and reasoning.summary else "off"}


def api_attempt_settings(config: APIConfig) -> dict[str, Any]:
    """The transport settings of one attempt, for its record: the key's variable name, never the key."""
    return {"api_key_env": config.api_key_env, "timeout_seconds": config.timeout_seconds,
            "max_retries": config.max_retries, "max_concurrency": config.max_concurrency}


def provider_sampling_record(backend: str, model_name: str, overrides_by_model: dict[str, dict[str, Any]],
                             max_tokens: int) -> dict[str, Any]:
    """The sampling record of a provider's model, in the shape of utils.model_configs.resolve_sampling's record.

    A provider's model has no generation_config.json, and its provider's defaults are its
    makers' recommended values, so it samples with them unless the overrides file names it.
    An entry may set only the values that the provider takes (SAMPLING_KEYS): temperature and
    top_p for OpenAI, which its reasoning models refuse, and none for Anthropic. No seed is
    recorded, because neither provider takes one.

    Raises:
        ValueError: If the model's entry sets a value that the provider does not take.
    """
    overrides = overrides_by_model.get(model_folder_name(model_name))
    refused = sorted(key for key in (overrides or {}) if key not in SAMPLING_KEYS[backend])
    if refused:
        raise ValueError(f"The sampling overrides entry of {model_name} sets {', '.join(refused)}, which the "
                         f"{backend} backend cannot send; it takes only "
                         f"{', '.join(SAMPLING_KEYS[backend]) or 'no sampling values'}.")
    resolved = {**(overrides or {}), "max_tokens": max_tokens}
    record = {"model": model_name, "source": "provider defaults" + (" and overrides file" if overrides else ""),
              "overrides": overrides, "resolved": resolved}
    write_usage_record({"event": "sampling_defaults", "model": model_name, "source": record["source"],
                        "file_values": None, "overrides": overrides, "resolved": resolved})
    return record


def backend_sampling_record(backend: str, model_name: str, overrides_by_model: dict[str, dict[str, Any]],
                            max_tokens: int, seed: int) -> dict[str, Any]:
    """The sampling record of a model on a backend, in the shape of utils.model_configs.resolve_sampling's record.

    A provider's model samples with its provider's defaults and its overrides entry
    (provider_sampling_record). A model on vLLM or behind an OpenAI-compatible server resolves
    its values from its generation_config.json and the overrides file (resolve_sampling), with
    the seed.
    """
    if backend in PROVIDER_BACKENDS:
        return provider_sampling_record(backend, model_name, overrides_by_model, max_tokens)
    return resolve_sampling(model_name, overrides_by_model, max_tokens, seed=seed)


def make_api_model(backend: str, model_name: str, config: APIConfig, reasoning: ReasoningConfig,
                   sampling_kwargs: dict[str, Any], copy_max_tokens: int) -> Model:
    """Build one model for an API backend: a tested system, or a council model of the generation."""
    if backend == OPENAI_COMPATIBLE_BACKEND:
        return ModelOpenAICompatible(model_name, api=config, sampling_kwargs=sampling_kwargs,
                                     copy_max_tokens=copy_max_tokens)
    model_class = ModelOpenAIResponses if backend == OPENAI_BACKEND else ModelAnthropicMessages
    return model_class(model_name, api=config, sampling_kwargs=sampling_kwargs, reasoning=reasoning)



def build_model(backend: str, model_name: str, sampling_kwargs: dict[str, Any], copy_max_tokens: int, *,
                api: APIConfig | None = None, reasoning: ReasoningConfig | None = None,
                engine_kwargs: dict[str, Any] | None = None, max_batch_size: int | None = None,
                sleep_level: int | None = None) -> Model:
    """Build one model on its backend, in any role of either pipeline.

    On "vllm" the model is a local engine with engine_kwargs (utils.model_configs.get_engine_kwargs),
    which sends at most max_batch_size prompts per call, and sleeps between uses at sleep_level.
    Any other backend is a server behind an API, built by make_api_model with api and reasoning.
    """
    if backend == VLLM_BACKEND:
        # Imported here, so that --help, the API backends and the checks before any model loads need no vLLM
        from models.model_vllm import ModelVLLM
        assert max_batch_size is not None, "A vLLM model needs the size of its batches."
        return ModelVLLM(model_name=model_name, sampling_kwargs=sampling_kwargs, model_kwargs=engine_kwargs,
                         max_batch_size=max_batch_size, copy_max_tokens=copy_max_tokens,
                         sleep_level=sleep_level)
    assert api is not None, f"The {backend} backend needs its API settings."
    return make_api_model(backend, model_name, api, reasoning, sampling_kwargs=sampling_kwargs,  # type: ignore[arg-type]
                          copy_max_tokens=copy_max_tokens)