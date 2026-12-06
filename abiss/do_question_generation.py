"""Generate and validate the ABISS questions of one dataset with a council of models.

Every model answers each request in two steps: a free answer with its makers'
recommended sampling, then a greedy copy into the JSON format. The flags
set the reasoning budgets of the generators and the validators, the copy
allowance, the sampling overrides file and the base seed. The council runs on local vLLM
engines, or behind an API (--council_backend, models/api_backends.py).
"""
import argparse
import logging
import random
from typing import Any
from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR, collect_environment, log_run_end, tracking_path_for
from categories.category import Category
from db_datasets.db_dataset import DBDataset
from utils.prompt_utils import SCHEMA_ROWS
from generators.generator import Generator
from generators.checkpoint import write_json_atomic
from categories import categories_by_class_names, get_all_categories
from dataset_dataclasses.question import QuestionStyle, QuestionDifficulty, get_all_question_styles, get_all_question_difficulties
from models.model import Model
from models.api_backends import (
    VLLM_BACKEND,
    add_api_arguments,
    api_attempt_settings,
    api_config_from_arguments,
    api_run_settings,
    backend_sampling_record,
    build_model,
    check_api_arguments,
    reasoning_config_from_arguments,
)
from utils.model_configs import (
    DEFAULT_COPY_MAX_TOKENS,
    DEFAULT_GENERATOR_MAX_TOKENS,
    DEFAULT_SAMPLING_OVERRIDES,
    DEFAULT_SEED,
    DEFAULT_VALIDATOR_MAX_TOKENS,
    SLEEP_LEVELS,
    ENGINE_MAX_NUM_SEQS,
    get_engine_kwargs,
    load_engine_overrides,
    load_sampling_overrides,
    model_folder_name,
)
from utils.run_config import GENERATION, check_model_names, command_line_options, parse_arguments
import os


COUNCIL_BACKEND_HELP = ("Backend of the council models, which write and validate the questions: local vLLM engines "
                        "(default); an OpenAI-compatible chat-completions server, such as a vLLM or SGLang server, "
                        "with the paper's two steps; or OpenAI's Responses API or Anthropic's Messages API, one "
                        "request per answer with the output constrained to the format")
# Options that only a vLLM council reads
VLLM_OPTIONS: tuple[str, ...] = ("tensor_parallel_size", "max_num_seqs", "quantization", "gpu_memory_utilization",
                                 "sleep_level", "engine_overrides")


def get_categories_styles_difficulties_dbids(
    category_names: list[str] | None,
    style_names: list[str] | None,
    difficulty_names: list[str] | None,
    db_ids_arg: list[str] | None,
    db_dataset: DBDataset
) -> tuple[list[Category], list[QuestionStyle], list[QuestionDifficulty], list[str]]:
    # Every category by default; a name may leave out the suffix "Category"
    categories = categories_by_class_names(category_names)

    # The parser's choices have checked the names of styles and difficulties
    styles = [QuestionStyle(name) for name in style_names] if style_names else get_all_question_styles()
    difficulties = ([QuestionDifficulty(name) for name in difficulty_names] if difficulty_names
                    else get_all_question_difficulties())

    # Every database of the root, or the ones of --db_ids
    db_ids = db_dataset.select_db_ids(db_ids_arg)
    return categories, styles, difficulties, db_ids


def build_parser() -> argparse.ArgumentParser:
    """The options of the generation; parse_args adds --config and --machine."""
    parser = argparse.ArgumentParser(description="Run dataset question generation")
    parser.add_argument("--db_name", type=str, required=False,
                        help="Label of the dataset, such as bird_dev: the run settings record it, and a machine file "
                             "chooses the database root by it. The databases themselves come from --db_root_path.")
    parser.add_argument("--db_root_path", type=str, required=True, help="Path to the database root")
    parser.add_argument("--model_names", type=str, nargs='+', required=True,
                        help="The council models, which write the questions and validate them. One model is a "
                             "valid council: its model is the only voter, so its votes count")
    parser.add_argument("--n_samples", type=int, required=False, help="Candidates that each model writes per recipe (category, database, style and difficulty)", default=1)
    parser.add_argument("--tensor_parallel_size", type=int, required=False, help="Tensor parallel size for VLLM models", default=1)
    parser.add_argument("--max_num_seqs", type=int, required=False, default=None,
                        help=f"Maximum concurrent sequences of every model engine. Default: each model's own limit, "
                             f"{ENGINE_MAX_NUM_SEQS} or the max_num_seqs of its entry in MODEL_ENGINE_SETTINGS")
    parser.add_argument("--engine_overrides", type=str, required=False, default=None,
                        help="JSON file of this machine's engine settings: a model folder name -> settings that replace "
                             "or extend the model's entry in MODEL_ENGINE_SETTINGS, for example a GPU share or a request "
                             "limit. --max_num_seqs, --gpu_memory_utilization and --quantization replace its values. A "
                             "machine file may name it, from its own folder")
    parser.add_argument("--intermediate_results_folder", type=str, required=False, help="Folder to save intermediate results", default=None)
    parser.add_argument("--output_path", type=str, required=False, help="Path to save the results", default="dataset.json")
    parser.add_argument("--categories", type=str, nargs='+', required=False, help="List of category names to generate (if not specified, all categories will be used)", default=None)
    parser.add_argument("--limit_categories", action="store_true", help="Limit the categories to use as validation to the ones specified in 'categories'. This shrinks the competitor set of Stage 9 (category consistency), so do not use it for dataset runs.")
    parser.add_argument("--styles", type=str, nargs='+', required=False, choices=[s.value for s in QuestionStyle],
                        help="Question styles to generate (default: all)", default=None)
    parser.add_argument("--difficulties", type=str, nargs='+', required=False,
                        choices=[d.value for d in QuestionDifficulty],
                        help="Question difficulties to generate (default: all)", default=None)
    parser.add_argument("--db_ids", type=str, nargs='+', required=False, help="List of database IDs to use for generation (if not specified, all database IDs will be used)", default=None)
    parser.add_argument("--quantization", type=str, required=False, help="Quantization method for VLLM models (e.g. bitsandbytes, fp8, awq, gptq)", default=None)
    # Default None, as in do_interaction: a run-wide value would replace the per-model shares of --engine_overrides
    # (get_engine_kwargs), and each engine's own setting is 0.9
    parser.add_argument("--gpu_memory_utilization", type=float, required=False, default=None,
                        help="Share of each GPU's memory that every model engine takes (0.0 to 1.0). Default: each "
                             "engine's own setting (0.9), or its share in --engine_overrides")
    parser.add_argument("--sleep_level", type=int, choices=SLEEP_LEVELS, required=False, default=None,
                        help="Keep each model's engine between uses with vLLM's sleep mode instead of starting it again: "
                             "1 keeps the weights and CUDA graph pools in pinned host memory (about 440 GiB for the "
                             "three council models), 2 reads the weights again from the model files, which can fail "
                             "for quantized models such as the council's. The writers and validators of one model share one engine. "
                             "With a level, set --gpu_memory_utilization below 0.9, for example 0.85. "
                             "Default: no sleep mode.")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint (skips completed model generations and validation stages). Refused if the run settings differ from those recorded in the intermediate folder.")
    parser.add_argument("--seed", type=int, required=False, default=DEFAULT_SEED,
                        help="Base seed of every model's sampling and seed of Python's random module (default 42). "
                             "With n samples per prompt a run samples with the seeds base to base + 3n - 1, its retries "
                             "included: vLLM seeds sample i of a request with its seed + i, and try r of sample i uses "
                             "base + r * n + i. Stage 6's challengers add 1000 to the base "
                             "(SUFFICIENCY_SEED_OFFSET), so that a writer does not repeat its own query.")
    parser.add_argument("--generator_max_tokens", type=int, required=False, default=DEFAULT_GENERATOR_MAX_TOKENS,
                        help="Budget of each generator's free answer, reasoning included; reasoning that reaches it "
                             "is closed before the copy (default 8192)")
    parser.add_argument("--validator_max_tokens", type=int, required=False, default=DEFAULT_VALIDATOR_MAX_TOKENS,
                        help="Budget of each validator's free answer, reasoning included (default 8192)")
    parser.add_argument("--copy_max_tokens", type=int, required=False, default=DEFAULT_COPY_MAX_TOKENS,
                        help="Token allowance of each copy of a free answer into its JSON format (default 2048)")
    parser.add_argument("--schema_rows", type=int, required=False, default=SCHEMA_ROWS,
                        help="Sample rows per table in every prompt that shows the schema: the writers', the "
                             "challengers' and the judges' (default 5, as in the paper). 0 shows no rows. A smaller "
                             "number shortens prompts for databases with many or wide tables.")
    parser.add_argument("--sampling_overrides", type=str, required=False, default=None,
                        help="JSON file mapping a model's folder name to sampling values that replace those of its "
                             "generation_config.json, in every role. A model without that file needs an entry. "
                             "Default for a vLLM council: the paper's configs/sampling.json")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    add_api_arguments(parser, backend_option="council_backend", backend_help=COUNCIL_BACKEND_HELP)
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse the command line with its protocol and machine files, and refuse settings that cannot run."""
    parser = build_parser()
    # The protocol and machine files (--config, --machine), replaced by any flag given here
    args, run_config = parse_arguments(parser, GENERATION, argv)
    if args.schema_rows < 0:
        parser.error(f"--schema_rows must be 0 or more, got {args.schema_rows}")
    # A machine file serves the launches of every backend, so only the command line's options count here
    given = command_line_options(parser, argv)
    check_api_arguments(parser, args, given, backend_option="council_backend",
                        budget=max(args.generator_max_tokens, args.validator_max_tokens))
    if args.council_backend != VLLM_BACKEND:
        vllm_options = [name for name in VLLM_OPTIONS if name in given]
        if vllm_options:
            parser.error(f"--{', --'.join(vllm_options)} {'needs' if len(vllm_options) == 1 else 'need'} "
                         f"--council_backend vllm")
    # A model listed twice would write every question twice under the same ids, and the first
    # step would then remove every ambiguous question as an incomplete group
    if len({os.path.normpath(name) for name in args.model_names}) != len(args.model_names):
        parser.error("--model_names lists the same model more than once; give each model once")
    if args.council_backend == VLLM_BACKEND:
        check_model_names(parser, "model_names", args.model_names)
    return args, run_config


def main(argv: list[str] | None = None) -> None:
    """Generate and validate the questions of one dataset, as the options say."""
    args, run_config = parse_args(argv)

    # Seed Python's global random state. No draw of this code reads it, because each one uses its
    # own random.Random seeded by its content; the seed stays for any library that does.
    random.seed(args.seed)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    if args.intermediate_results_folder is None:
        logging.warning("No --intermediate_results_folder: the run writes no checkpoints, so a stop loses its "
                        "work, and it records neither its settings nor its environment.")
    if not args.resume and os.path.exists(args.output_path):
        logging.warning("%s exists, and this new run replaces it and its tracking file when it ends.",
                        args.output_path)

    tracking_path = tracking_path_for(args.output_path)
    usage_log_path = os.environ.get(USAGE_LOG_ENV_VAR)
    trace_log_path = os.environ.get(TRACE_LOG_ENV_VAR)

    # The dataset keeps the scoring limit. Stage 2 passes the shorter limit of reference SQL,
    # and the challengers of Stages 5 to 7 pass theirs.
    db_dataset = DBDataset(db_root_path=args.db_root_path, db_name=args.db_name)

    # The server settings of an API council; they check the key's variable and the provider's SDK
    api_config = api_config_from_arguments(args, "council_backend") if args.council_backend != VLLM_BACKEND else None
    api_reasoning = reasoning_config_from_arguments(args)

    # The usage log ends the attempt with its outcome; a setting that the checks below refuse counts too
    with log_run_end():
        # The databases and the requested categories, styles, difficulties and databases are checked
        # before any sampling value is looked up or any model is built
        categories, styles, difficulties, db_ids = get_categories_styles_difficulties_dbids(
            args.categories,
            args.styles,
            args.difficulties,
            args.db_ids,
            db_dataset
        )

        def _engine_kwargs(model_name: str) -> dict:
            """Return one model's engine settings: the per-model table with the machine's settings and this run's
            request limit, GPU share and quantization.

            An unlisted model, or an engine-overrides file that names one, stops the run here, before any
            model is loaded.
            """
            return get_engine_kwargs(model_name, args.tensor_parallel_size,
                                     engine_overrides=load_engine_overrides(args.engine_overrides),
                                     max_num_seqs=args.max_num_seqs, gpu_memory_utilization=args.gpu_memory_utilization,
                                     quantization=args.quantization)

        # An unregistered vLLM model stops the run here, with the table to add it to, before its
        # sampling values are looked up. A model behind an API needs no engine settings.
        if api_config is None:
            for model_name in args.model_names:
                _engine_kwargs(model_name)

        # Every model samples its free answer with its makers' recommended values, in both roles,
        # or, behind a provider's API, with the provider's defaults. A model without values stops
        # the run here, before any model is loaded. The two roles differ only in their budget.
        sampling_overrides: dict[str, dict[str, Any]] = load_sampling_overrides(
            args.sampling_overrides or (DEFAULT_SAMPLING_OVERRIDES if api_config is None else None),
            extra_models=[model_folder_name(model) for model in args.model_names] if api_config is not None else ())
        generator_sampling: list[dict[str, Any]] = [
            backend_sampling_record(args.council_backend, model, sampling_overrides, args.generator_max_tokens, args.seed)
            for model in args.model_names]
        validator_sampling: list[dict[str, Any]] = [
            backend_sampling_record(args.council_backend, model, sampling_overrides, args.validator_max_tokens, args.seed)
            for model in args.model_names]

        def _council_model(model_name: str, sampling_kwargs: dict[str, Any]) -> Model:
            """Build one council model on the run's backend."""
            # max_batch_size is the most prompts that a vLLM model sends in one call. The high
            # value lets a step send all its prompts in one call, and only a larger step is split.
            return build_model(args.council_backend, model_name, sampling_kwargs, args.copy_max_tokens,
                               api=api_config, reasoning=api_reasoning,
                               engine_kwargs=_engine_kwargs(model_name) if api_config is None else None,
                               max_batch_size=100000, sleep_level=args.sleep_level)

        # Every model call of generation is a council call: a model error is sampled again and
        # stops the run after MAX_TRIES tries, and an over-long request stops it at once
        models: list[Model] = [_council_model(model, {**record["resolved"], "n": args.n_samples})
                               for model, record in zip(args.model_names, generator_sampling)]
        models_validator: list[Model] = [_council_model(model, dict(record["resolved"]))
                                         for model, record in zip(args.model_names, validator_sampling)]

        # Environment of this attempt, recorded in the run manifest
        attempt_info: dict[str, Any] = {
            **collect_environment(),
            # The model files' hashes are in the run settings, which a resume compares. An API
            # council records its transport settings instead: the key's variable, never the key
            **({"engine_kwargs": {model: _engine_kwargs(model) for model in args.model_names}} if api_config is None
               else {"council_api": api_attempt_settings(api_config)}),
            "usage_log": os.path.abspath(usage_log_path) if usage_log_path else None,
            # The whole free output and the copy of every answer, by trace id
            "trace_log": os.path.abspath(trace_log_path) if trace_log_path else None,
            # Where each model's sampling values came from, and its overrides entry
            "sampling_sources": {record["model"]: {"source": record["source"], "overrides": record["overrides"]}
                                 for record in generator_sampling},
            # The protocol and machine files with their hashes, and every resolved option
            "run_config": run_config,
        }

        # The decoding settings that the models' sampling values do not show, for the run
        # settings. The resolved values, budgets and seed are in each model's sampling values.
        decoding_settings: dict[str, Any] = {"copy_max_tokens": args.copy_max_tokens}
        # An API council's server, API and reasoning settings decide its answers, so a resume
        # with another backend is refused. A vLLM council records nothing more here.
        if api_config is not None:
            decoding_settings["council_backend"] = api_run_settings(args.council_backend, api_config, api_reasoning)

        generator = Generator(
            db=db_dataset,
            writer_models=models,
            council_models=models_validator,
            competitor_categories=categories if args.limit_categories else get_all_categories(),
            n_samples=args.n_samples,
            seed=args.seed,
            intermediate_results_folder=args.intermediate_results_folder,
            attempt_info=attempt_info,
            decoding_settings=decoding_settings,
            schema_rows=args.schema_rows,
        )

        questions, generation_report = generator.run(db_ids, categories, styles, difficulties, resume=args.resume)

        # Each output is written atomically, so a crash never leaves a truncated file
        write_json_atomic(args.output_path, [q.to_dict() for q in questions])

        # Save the tracking file: the stages' records, the writer answers and the run manifest
        generation_report.save(tracking_path)


if __name__ == "__main__":
    main()
