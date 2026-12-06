"""Run the benchmark: tested systems talk with the simulated user, and the evaluators score them.

Every model of the benchmark (tested systems, the simulated-user council and the feedback
graders) answers in two steps: a free answer with its makers' recommended sampling,
then a greedy copy into the JSON format. The sampling values come from
each model's generation_config.json and the overrides file, the budgets
from the role, and every request samples with the base seed.

Every council call (the simulated user's labels and answers, and the feedback grades) is
sampled again after a model error, such as a failed copy, up to
three tries, and an answer without a valid try stops the run. The tested systems
keep their single try. A request that does not fit a model's context stops
the run in every role.
"""
import argparse
import logging
from dataset_dataclasses.question import Question, is_ambiguous
from dataset_dataclasses.benchmark import CategoryUse
from db_datasets.db_dataset import DBDataset
from benchmarks.benchmark import Benchmark
from benchmarks.checkpoint import latest_checkpoint_phase
from benchmarks.run_setup import (
    check_databases_and_references,
    check_model_paths,
    check_output_paths,
    leave_out_clock_references,
    load_question_files,
    system_names_for,
    write_outputs,
)
from agents.plugin import load_system_class, make_tested_system, system_class_record, uses_model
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
from users.simulated_user import SimulatedUser
from utils.balancing import BALANCE_SEED, balance_questions, category_key_from_dataclass, group_key_from_dataclass
from utils.model_configs import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_COPY_MAX_TOKENS,
    DEFAULT_COUNCIL_MAX_TOKENS,
    DEFAULT_SAMPLING_OVERRIDES,
    DEFAULT_SEED,
    DEFAULT_SYSTEM_MAX_TOKENS,
    ENGINE_MAX_NUM_SEQS,
    SLEEP_LEVELS,
    get_engine_kwargs,
    load_engine_overrides,
    load_sampling_overrides,
    model_folder_name,
    resolve_sampling,
)
from utils.run_config import BENCHMARK, check_model_names, command_line_options, parse_arguments
from utils.run_records import (
    TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR, collect_environment, file_sha256, input_hashes, log_run_end,
    normalize_identifier,
)
from categories import categories_by_class_names
from categories.category import Category
import os



def build_parser() -> argparse.ArgumentParser:
    """The command line of the benchmark, without the protocol and machine files."""
    parser = argparse.ArgumentParser(description="Run the ABISS benchmark: tested systems talk with the simulated user, and the run is scored")
    parser.add_argument("--db_name", type=str, required=True,
                        help="Label of the dataset, such as bird_dev; it is recorded in the run settings and, with a "
                             "machine file, selects the database root")
    parser.add_argument("--db_root_path", type=str, required=True, help="Path to the database root")
    parser.add_argument("--question_path", type=str, nargs='+', required=True,
                        help="Question files of the dataset. Several files are merged before balancing, and a question "
                             "that appears in two files stops the run")
    parser.add_argument("--model_names", type=str, nargs='+', required=True, help="Models of the simulated-user council")
    parser.add_argument("--feedback_models", type=str, nargs='+', required=False, default=None,
                        help="Models that grade the systems' feedback (if not specified, the simulated-user council)")
    parser.add_argument("--categories", type=str, nargs='+', required=False, help="Category classes of the taxonomy that the systems see (default: all). Use the categories "
                             "that generated the questions", default=None)
    parser.add_argument("--category_uses", type=str, nargs='+', required=False, help="List of category uses to test (ground_truth, predicted, no_category, no_taxonomy). If not specified, all uses will be used", default=None)
    parser.add_argument("--db_ids", type=str, nargs='+', required=False, help="List of database IDs to use for interaction (if not specified, all database IDs will be used)", default=None)
    parser.add_argument("--max_steps", type=int, required=False, help="Clarification turns that a system may take before its final turn (default 3), so a "
                             "system gets up to max_steps + 1 turns", default=3)
    parser.add_argument("--tensor_parallel_size", type=int, required=False, help="Tensor parallel size for VLLM models", default=1)
    parser.add_argument("--system_models", type=str, nargs='+', required=True, help="Paths or names of the system agent models")
    parser.add_argument("--output_paths", type=str, nargs='+', required=True, help="Output file paths, one per system model")
    parser.add_argument("--system_names", type=str, nargs='+', required=False, default=None,
                        help="One name per --system_models entry, the system's name in its result file (default: "
                             "the model's folder name). Two systems on one model, such as two --system_class "
                             "plug-ins, need two names. The council still flags its votes on a system by the "
                             "system's model, never by this name")
    parser.add_argument("--system_class", type=str, required=False, default=None,
                        help="A tested system from outside the code base: 'module:Class' or 'path/to/file.py:Class', "
                             "a subclass of agents.system.System. It replaces the built-in SystemLLM for every "
                             "--system_models entry and sees only a gold-free view of each question (docs/guides/ADD_SYSTEM.md)")
    parser.add_argument("--overwrite", action="store_true", help="Replace output files that already exist")
    parser.add_argument("--system_max_tokens", type=int, required=False, default=DEFAULT_SYSTEM_MAX_TOKENS,
                        help=f"Budget of the tested systems' free step, reasoning included. Default: {DEFAULT_SYSTEM_MAX_TOKENS}")
    parser.add_argument("--council_max_tokens", type=int, required=False, default=DEFAULT_COUNCIL_MAX_TOKENS,
                        help=f"Budget of the free step of the simulated-user council and the feedback graders, "
                             f"reasoning included. Default: {DEFAULT_COUNCIL_MAX_TOKENS}")
    parser.add_argument("--copy_max_tokens", type=int, required=False, default=DEFAULT_COPY_MAX_TOKENS,
                        help=f"Token allowance of each copy into the JSON format, for every model. "
                             f"Default: {DEFAULT_COPY_MAX_TOKENS}")
    parser.add_argument("--sampling_overrides", type=str, required=False, default=None,
                        help="JSON file that maps a model folder name to sampling values that replace its "
                             "generation_config.json, for the simulated-user council and the feedback graders. "
                             "Default: the paper's configs/sampling.json")
    parser.add_argument("--system_sampling_overrides", type=str, required=False, default=None,
                        help="The same kind of file for the tested systems. Default: the file of "
                             "--sampling_overrides for a system on vLLM, and none for a system behind an API")
    parser.add_argument("--seed", type=int, required=False, default=DEFAULT_SEED,
                        help=f"Base seed of every model request; the n-th retry of a request uses the base seed "
                             f"+ n. Default: {DEFAULT_SEED}")
    parser.add_argument("--intermediate_results_folder", type=str, required=False, help="Folder to save intermediate results for crash recovery", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from the latest intermediate checkpoint (requires --intermediate_results_folder)")
    parser.add_argument("--balanced", action="store_true", help="Balance the dataset so each category/group has equal samples")
    parser.add_argument("--balance_by", type=str, choices=["category", "group"], default="category",
                        help="Balance by fine-grained category or by the 3 groups (Answerable/Ambiguous/Unanswerable). Default: category")
    parser.add_argument("--balance_cap", type=int, required=False, default=None,
                        help="Keep at most this many questions per balancing group, an even number so that the two "
                             "meanings of an ambiguous question stay together (requires --balanced)")
    parser.add_argument("--max_num_seqs", type=int, required=False, default=None,
                        help=f"Maximum concurrent sequences of every model engine. Default: each model's own limit, "
                             f"{ENGINE_MAX_NUM_SEQS} or the max_num_seqs of its entry in MODEL_ENGINE_SETTINGS")
    parser.add_argument("--gpu_memory_utilization", type=float, required=False, default=None,
                        help="Share of each GPU's memory that every model engine takes when it runs. Default: each "
                             "engine's own setting (0.9). With sleep levels, set it lower, for example 0.85, because "
                             "every sleeping engine keeps a few GiB on each GPU")
    parser.add_argument("--engine_overrides", type=str, required=False, default=None,
                        help="JSON file of this machine's engine settings: a model folder name -> settings that replace "
                             "or extend the model's entry in MODEL_ENGINE_SETTINGS, for example a GPU share or a request "
                             "limit. --max_num_seqs and --gpu_memory_utilization replace its values. A machine file may "
                             "name it, from its own folder")
    parser.add_argument("--system_max_batch_size", type=int, required=False, default=DEFAULT_BATCH_SIZE,
                        help=f"Maximum prompts per system-model batch submitted to the backend. Default: {DEFAULT_BATCH_SIZE}")
    parser.add_argument("--council_sleep_level", type=int, choices=SLEEP_LEVELS, required=False, default=None,
                        help="Keep each council model's engine between uses with vLLM's sleep mode instead of starting it "
                             "again: 1 keeps the weights and CUDA graph pools in pinned host memory, 2 reads the weights again "
                             "from the model files, which works only for BF16 models (docs/REPRODUCIBILITY.md). "
                             "Default: no sleep mode.")
    parser.add_argument("--system_sleep_level", type=int, choices=SLEEP_LEVELS, required=False, default=None,
                        help="The same for the tested systems' engines. A system that is also a council model shares "
                             "the council's engine when both levels are equal. Default: no sleep mode.")
    parser.add_argument("--council_max_batch_size", type=int, required=False, default=DEFAULT_BATCH_SIZE,
                        help=f"Maximum prompts per council-model batch submitted to the backend. Default: {DEFAULT_BATCH_SIZE}")
    parser.add_argument("--user_chunk_size", type=int, required=False, default=DEFAULT_BATCH_SIZE,
                        help=f"Maximum conversations processed together in one user-council call; 0 or less processes "
                             f"a whole step in one call. Default: {DEFAULT_BATCH_SIZE}")
    parser.add_argument("--oracle_knowledge", action="store_true",
                        help="Run the oracle-knowledge condition on the ambiguous questions of the (balanced) set: each "
                             "conversation starts with one completed clarification turn whose answer is the meaning's "
                             "hidden knowledge, and the system answers in its final turn. The simulated user is never "
                             "called. Needs --max_steps 1 and --category_uses ground_truth")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    # The tested systems' backend: local vLLM engines, or a server behind an API (models/api_backends.py)
    add_api_arguments(parser)
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict]:
    """Parse the command line with its protocol and machine files, and check the options that need no model."""
    parser = build_parser()
    # The protocol and machine files (--config, --machine), replaced by any flag given here
    args, run_config = parse_arguments(parser, BENCHMARK, argv)
    # A machine file serves the launches of every backend, so only the command line's options count here
    check_api_arguments(parser, args, command_line_options(parser, argv))
    # The uses are compared as parsing reads them, in lower case
    parsed_uses = [use.lower() for use in args.category_uses] if args.category_uses is not None else None
    if args.oracle_knowledge and (args.max_steps != 1 or parsed_uses != ["ground_truth"]):
        parser.error("--oracle_knowledge needs --max_steps 1 and --category_uses ground_truth")
    if args.resume and not args.intermediate_results_folder:
        parser.error("--resume requires --intermediate_results_folder")
    if args.balance_cap is not None and not args.balanced:
        parser.error("--balance_cap requires --balanced")
    check_model_names(parser, "model_names", args.model_names)
    if args.feedback_models is not None:
        check_model_names(parser, "feedback_models", args.feedback_models)
    # A model behind an API has a bare name, and so does a plug-in that brings its own model
    if args.system_backend == VLLM_BACKEND and args.system_class is None:
        check_model_names(parser, "system_models", args.system_models)
    return args, run_config


def category_metadata(category: Category) -> dict[str, str | None]:
    """A category as the run settings record it."""
    return {
        "name": category.get_name(),
        "subname": category.get_subname(),
        "class_name": category.__class__.__name__,
    }


def resolve_category_uses(category_use_names: list[str] | None) -> list[CategoryUse]:
    """The category uses to run: every use, or those that --category_uses names, each at most once.

    A use named twice would run every conversation twice, which the analysis would count twice.
    """
    if category_use_names is None:
        return list(CategoryUse)
    category_uses = []
    for use_name in category_use_names:
        try:
            use = CategoryUse(use_name.lower())
        except ValueError:
            raise ValueError(f"Category use '{use_name}' not found. Valid uses: {[u.value for u in CategoryUse]}")
        if use in category_uses:
            raise ValueError(f"--category_uses names the use '{use.value}' twice; each use runs once.")
        category_uses.append(use)
    return category_uses


def check_question_categories(questions: list[Question], categories: list[Category]) -> None:
    """Raise if a question's category is not in the taxonomy that the systems see.

    In Predicted mode a system chooses among these categories only, so it could never
    classify such a question right.
    """
    names = {category.__class__.__name__ for category in categories}
    outside: dict[str, int] = {}
    for question in questions:
        name = question.category.__class__.__name__
        if name not in names:
            outside[name] = outside.get(name, 0) + 1
    if outside:
        raise ValueError(f"Questions of categories outside --categories: {dict(sorted(outside.items()))}. "
                         f"Give --categories every category of the question files, or leave it out.")


def select_questions(args: argparse.Namespace, db_dataset: DBDataset,
                     categories: list[Category]) -> tuple[list[Question], list[str], list[str]]:
    """Load, filter and balance the questions of the run.

    Returns:
        The questions, the database ids of the run and the ids of the questions left out
        because a reference of their unit reads the clock.
    """
    # Every database of the root, or the ones of --db_ids
    db_ids = db_dataset.select_db_ids(args.db_ids)

    # Load questions strictly: a problematic question that does not load as such stops the run.
    # The files of several generation rounds are merged before balancing.
    questions: list[Question] = load_question_files(args.question_path)
    check_question_categories(questions, categories)

    # Filter questions by db_id if specified
    if args.db_ids is not None:
        questions = [q for q in questions if q.db_id in db_ids]

    # Leave out every question, or pair of meanings, whose reference reads the current date or
    # time, before balancing and the oracle filter, so that every mode draws from the same pool
    questions, excluded_clock_references = leave_out_clock_references(questions)

    # Balance questions if requested
    if args.balanced:
        key_fn = category_key_from_dataclass if args.balance_by == "category" else group_key_from_dataclass
        pre_balance = len(questions)
        # Whole pairs of meanings, with an even count per group
        questions = balance_questions(questions, key_fn, seed=BALANCE_SEED, cap=args.balance_cap)
        group_count = len({key_fn(q) for q in questions})
        per_group = len(questions) // max(group_count, 1)
        print(f"Balanced {pre_balance} -> {len(questions)} questions "
              f"({args.balance_by}-level, {per_group} per group, cap {args.balance_cap})")
        # The cap only lowers the count that the smallest group sets. A cap
        # above it gives a smaller set than the launcher asked for, so say so before
        # any model loads.
        if args.balance_cap is not None and args.balance_cap > per_group:
            logging.warning(
                "--balance_cap %d is larger than the %d questions per group that balancing kept: "
                "the smallest group sets the size, so the set is smaller than the cap asks for.",
                args.balance_cap, per_group,
            )

    # The oracle condition keeps the ambiguous questions of the same set as the main run, so
    # that its ceiling is measured on the questions that the main run scores
    if args.oracle_knowledge:
        before_oracle = len(questions)
        questions = [question for question in questions if is_ambiguous(question)]
        print(f"Oracle-knowledge condition: {len(questions)} of {before_oracle} questions are ambiguous meanings")
    return questions, db_ids, excluded_clock_references


def engine_kwargs(model_name: str, args: argparse.Namespace, engine_overrides: dict[str, dict]) -> dict:
    """The vLLM engine settings of one model: its entry with the shared settings, the machine's and the run's."""
    return get_engine_kwargs(model_name, args.tensor_parallel_size, engine_overrides=engine_overrides,
                             max_num_seqs=args.max_num_seqs, gpu_memory_utilization=args.gpu_memory_utilization)


def sampling_override_files(args: argparse.Namespace, on_api: bool) -> tuple[str, str | None]:
    """The sampling files of the council and of the tested systems.

    The simulated-user council and the feedback graders take --sampling_overrides, the paper's
    file by default. The tested systems take --system_sampling_overrides. Without it, a system
    on vLLM takes the council's file, and a system behind an API takes none, because the
    paper's file holds values for vLLM that a provider may not take.
    """
    council_file = args.sampling_overrides or DEFAULT_SAMPLING_OVERRIDES
    return council_file, args.system_sampling_overrides or (None if on_api else council_file)


def build_attempt_info(args: argparse.Namespace, run_config: dict, engine_kwargs_by_model: dict[str, dict],
                       usage_log_path: str | None, trace_log_path: str | None, api_config) -> dict:
    """Environment of this attempt: the code's commit, whether it was dirty and a hash of its diff,
    the libraries, the hardware, the engine settings, the logs and the run's options.

    A resume warns when the code, the library versions or the SQLite version differ from the
    previous attempt's, and the engine settings may differ.
    """
    council_file, system_file = sampling_override_files(args, api_config is not None)
    attempt_info = {
        **collect_environment(),
        "engine_kwargs": engine_kwargs_by_model,
        "max_num_seqs": args.max_num_seqs,
        "tensor_parallel_size": args.tensor_parallel_size,
        "system_max_batch_size": args.system_max_batch_size,
        "council_max_batch_size": args.council_max_batch_size,
        "user_chunk_size": args.user_chunk_size,
        "usage_log": os.path.abspath(usage_log_path) if usage_log_path else None,
        # The whole free output and the copy of every answer, by trace id
        "trace_log": os.path.abspath(trace_log_path) if trace_log_path else None,
        "sampling_overrides": os.path.abspath(council_file),
        "system_sampling_overrides": os.path.abspath(system_file) if system_file else None,
        # The protocol and machine files with their hashes, and every resolved option
        "run_config": run_config,
    }
    if api_config is not None:
        # The server's transport settings and the name of the key's variable, never the key
        attempt_info["system_api"] = api_attempt_settings(api_config)
    return attempt_info


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark: parse, check, select the questions, build the models, run and write the results."""
    args, run_config = parse_args(argv)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    db_name: str = args.db_name
    db_root_path: str = args.db_root_path
    question_paths: list[str] = args.question_path
    model_names: list[str] = args.model_names
    feedback_model_names: list[str] | None = args.feedback_models
    max_steps: int = args.max_steps
    system_models: list[str] = args.system_models
    output_paths: list[str] = args.output_paths

    ################################################################################
    ### Checks that need no model

    if len(system_models) != len(output_paths):
        raise ValueError(
            f"--system_models and --output_paths must have the same number of entries "
            f"({len(system_models)} models, {len(output_paths)} paths)."
        )
    # A resume of a run that stopped after its evaluation, while it wrote its result files,
    # writes them again over what it wrote before. The resume validates the checkpoint's
    # metadata before it returns any result.
    overwrite = args.overwrite or bool(
        args.resume and latest_checkpoint_phase(args.intermediate_results_folder) == "evaluated")
    check_output_paths(output_paths, overwrite=overwrite)
    # Each system's name: its --system_names entry or its model's folder name
    system_agent_names: list[str] = system_names_for(system_models, args.system_names)
    usage_log_path = os.environ.get(USAGE_LOG_ENV_VAR)
    trace_log_path = os.environ.get(TRACE_LOG_ENV_VAR)
    check_model_paths(system_models + model_names + (feedback_model_names or []))
    # The machine's engine settings, checked before any model loads
    engine_overrides = load_engine_overrides(args.engine_overrides)
    # A plug-in class that cannot be loaded stops the run before any model loads
    system_class = load_system_class(args.system_class) if args.system_class else None
    # The server of the tested systems, checked before any model loads; None for vLLM
    api_config = api_config_from_arguments(args) if args.system_backend != VLLM_BACKEND else None
    api_reasoning = reasoning_config_from_arguments(args)
    categories = categories_by_class_names(args.categories)
    category_uses = resolve_category_uses(args.category_uses)

    db_dataset = DBDataset(db_root_path=db_root_path, db_name=db_name)
    questions, db_ids, excluded_clock_references = select_questions(args, db_dataset, categories)

    # Every database must exist and every reference SQL must return rows; references of
    # more than 100,000 rows are listed in the run metadata
    reference_check = check_databases_and_references(db_dataset, questions)

    ################################################################################
    ### System and Model Initialization

    # From the sampling settings on, the usage log ends the attempt with its outcome, so
    # that the log shows how each attempt of a run ended
    with log_run_end():
        # Every model samples its free step with its makers' recommended values, in every role.
        # The council and the tested systems have a file each (sampling_override_files). The
        # tested systems of a server need no engine settings, so their file may name them.
        council_file, system_file = sampling_override_files(args, api_config is not None)
        sampling_overrides = load_sampling_overrides(council_file)
        system_overrides = load_sampling_overrides(
            system_file,
            extra_models=[model_folder_name(model) for model in system_models] if api_config is not None else ())

        def _resolve_sampling(model_name: str, max_tokens: int) -> dict:
            """Resolve a model's free-step sampling for one role and return its record for the run metadata."""
            record = resolve_sampling(model_name, sampling_overrides, max_tokens, seed=args.seed)
            record["model"] = normalize_identifier(model_name)
            return record

        # Council models (simulated user and feedback graders). A model that plays both roles
        # is one instance, so it is configured once, with the council's budget.
        council_instances: dict[str, Model] = {}
        council_sampling_records: list[dict] = []
        engine_kwargs_by_model: dict[str, dict] = {}

        def _council_model(model_name: str) -> Model:
            if model_name not in council_instances:
                sampling_record = _resolve_sampling(model_name, args.council_max_tokens)
                council_sampling_records.append(sampling_record)
                model_kwargs = engine_kwargs(model_name, args, engine_overrides)
                engine_kwargs_by_model[f"council:{normalize_identifier(model_name)}"] = model_kwargs
                # Every vLLM model of the benchmark is built with build_model, and a request that
                # does not fit the context stops the run in every role
                council_instances[model_name] = build_model(
                    VLLM_BACKEND, model_name, dict(sampling_record["resolved"]), args.copy_max_tokens,
                    engine_kwargs=model_kwargs, max_batch_size=args.council_max_batch_size,
                    sleep_level=args.council_sleep_level)
            return council_instances[model_name]

        council_models: list[Model] = [_council_model(model) for model in model_names]
        feedback_models: list[Model] | None = (
            [_council_model(model) for model in feedback_model_names] if feedback_model_names is not None else None
        )

        # The council's folder names, also for a path with a trailing slash
        user_agent_name = "+".join(model_folder_name(m) for m in model_names)

        # Tested systems
        system_sampling_records: list[dict] = []
        system_instances = []
        for system_model, system_agent_name in zip(system_models, system_agent_names):
            # A plug-in class without a model (uses_model = False) gets None, and its entry is only its name
            model_system: Model | None = None
            if uses_model(system_class):
                # A provider's model has no generation_config.json: its provider's defaults, or the
                # values of its overrides entry that the provider takes (models/api_backends.py)
                sampling_record = backend_sampling_record(args.system_backend, system_model,
                                                          system_overrides, args.system_max_tokens, args.seed)
                sampling_record["model"] = normalize_identifier(system_model)
                system_sampling_records.append(sampling_record)
                # A model behind a server has the same prompts and budget (models/api_backends.py)
                model_kwargs = engine_kwargs(system_model, args, engine_overrides) if api_config is None else None
                if model_kwargs is not None:
                    engine_kwargs_by_model[f"system:{normalize_identifier(system_model)}"] = model_kwargs
                model_system = build_model(
                    args.system_backend, system_model, dict(sampling_record["resolved"]), args.copy_max_tokens,
                    api=api_config, reasoning=api_reasoning, engine_kwargs=model_kwargs,
                    max_batch_size=args.system_max_batch_size, sleep_level=args.system_sleep_level)
            # The system's name is its --system_names entry or its model's folder name. The
            # council flags its own votes by the system's model, not by this name (see the
            # Benchmark below). Without --system_class it is the built-in SystemLLM; a
            # plug-in class sees only the gold-free views (agents/plugin.py)
            system_instances.append(make_tested_system(system_class, system_agent_name,
                                                       model_system, db_dataset, categories, max_steps))

        user_instance = SimulatedUser(db_dataset, council_models, user_agent_name)

        all_model_names = sorted({normalize_identifier(m) for m in system_models + model_names + (feedback_model_names or [])})
        # The databases of the evaluated questions, the files whose hashes the run settings record
        hashes = input_hashes(db_dataset, sorted({question.db_id for question in questions}), all_model_names)

        # Configuration of the run. A resume must match it exactly.
        run_metadata = {
            "db_name": db_name,
            "db_root_path": os.path.abspath(db_root_path),
            "question_paths": [os.path.abspath(question_path) for question_path in question_paths],
            "categories": [category_metadata(category) for category in categories],
            "db_ids": sorted(db_ids),
            "balanced": args.balanced,
            "balance_by": args.balance_by,
            "max_steps": max_steps,
            "system_models": [normalize_identifier(model) for model in system_models],
            "system_agents": [system.agent_name for system in system_instances],
            "council_models": [normalize_identifier(model) for model in model_names],
            "user_agent_name": user_agent_name,
            # The feedback graders, the budgets, the copy allowance, the base seed and each
            # model's resolved free-step sampling
            "feedback_models": [normalize_identifier(model) for model in (feedback_model_names or model_names)],
            "balance_cap": args.balance_cap,
            "system_max_tokens": args.system_max_tokens,
            "council_max_tokens": args.council_max_tokens,
            "copy_max_tokens": args.copy_max_tokens,
            "seed": args.seed,
            "system_sampling": system_sampling_records,
            "council_sampling": council_sampling_records,
            "question_file_sha256": [file_sha256(question_path) for question_path in question_paths],
            "database_sha256": hashes["database_sha256"],
            # The evaluated references that return more than 100,000 rows, with their row counts
            "large_references": reference_check.large_references,
            # The questions left out because a reference of their unit reads the clock. The question
            # files decide it, so a resume computes the same list
            "excluded_clock_references": excluded_clock_references,
            # The column descriptions are part of every prompt that shows the schema (None: no descriptions)
            "column_descriptions_sha256": hashes["column_descriptions_sha256"],
            "model_files_sha256": hashes["model_files_sha256"],
        }
        # A plug-in system is part of the run's settings, with the hash of its file (agents/plugin.py).
        # The key is absent for the built-in system.
        if system_class is not None:
            run_metadata["system_class"] = system_class_record(args.system_class, system_class)
        # The same for the server of the tested systems: its address and, by backend, its token field
        # and copy format or its API and reasoning settings
        if api_config is not None:
            run_metadata["system_backend"] = api_run_settings(args.system_backend, api_config, api_reasoning)

        attempt_info = build_attempt_info(args, run_config, engine_kwargs_by_model, usage_log_path, trace_log_path,
                                          api_config)

        runner = Benchmark(
            db_dataset=db_dataset,
            systems=system_instances,
            user=user_instance,
            max_steps=max_steps,
            category_uses=category_uses,
            user_chunk_size=args.user_chunk_size,
            run_metadata=run_metadata,
            feedback_models=feedback_models,
            attempt_info=attempt_info,
            oracle_knowledge=args.oracle_knowledge,
            # The model of each system, by which the council flags its labels and grades on that
            # system (is_tested_system), whatever the system's name
            system_models=[model_folder_name(model) for model in system_models],
        )

        all_results = runner.run(questions=questions,
                                 intermediate_results_folder=args.intermediate_results_folder,
                                 resume=args.resume)

        # The intermediate folder is kept; delete it only after checking these files
        write_outputs(output_paths, all_results, overwrite=overwrite)


if __name__ == "__main__":
    main()
