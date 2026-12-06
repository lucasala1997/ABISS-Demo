"""Protocol and machine files of the two entry points, read with --config and --machine.

Both files are TOML, and both are optional. Each key of a file is the name of a
command-line option of the entry point, as argparse stores it, so `council_max_tokens = 8192`
in a file means `--council_max_tokens 8192` on the command line.

A protocol file holds the settings that define a run, in its [protocol] table: the dataset,
the council, the budgets, the sampling file, the seed and the category uses. A machine file
holds the settings of one machine: `models_dir`, a folder with one subfolder per model; a
[databases] table with the database root of each dataset, by db_name; and one table per entry
point ([generation], [benchmark]) with settings such as the parallelism and the batch sizes.

The values of both files become command-line arguments placed before the real ones, so a
value comes from, in rising order: the option's default, the protocol file, the machine
file and the command line. The parser checks every value as it checks a flag, and a
top-level key that a file may not hold, such as a misspelled table name, stops the parse.
The run manifest records the files' paths and SHA-256 hashes, and every resolved option.

Presets of the paper's runs are in configs/paper/, and configs/machine.example.toml is a
template of a machine file (see configs/README.md).
"""
import argparse
import os
import sys
import tomllib
from typing import Any

from utils.run_records import file_sha256

GENERATION = "generation"
BENCHMARK = "benchmark"

# The top-level keys of each file; any other key, such as a misspelled table, stops the parse
PROTOCOL_FILE_KEYS: frozenset[str] = frozenset({"kind", "description", "protocol"})
MACHINE_FILE_KEYS: frozenset[str] = frozenset({"models_dir", "databases", GENERATION, BENCHMARK})

# Protocol keys that hold a path, read from the protocol file's folder, so that a preset can
# name the sampling files next to it
PATH_KEYS: frozenset[str] = frozenset({"sampling_overrides", "system_sampling_overrides"})
# Machine-table keys that hold a path, read from the machine file's folder like models_dir
MACHINE_PATH_KEYS: frozenset[str] = frozenset({"engine_overrides"})
# Protocol keys that hold model names. A bare name, without a path separator, becomes
# <models_dir>/<name> when the machine file sets models_dir.
MODEL_KEYS: frozenset[str] = frozenset({"model_names", "feedback_models"})
# The value of every path in configs/machine.example.toml, which a machine file replaces
PLACEHOLDER = "__SET_ME__"
# The settings that a machine file's table of each entry point may hold: where and how fast a run
# goes, never what it measures. Any other option belongs in the protocol file or on the command line.
_TRANSPORT_KEYS: frozenset[str] = frozenset({"api_timeout", "api_max_retries", "api_max_concurrency"})
MACHINE_KEYS: dict[str, frozenset[str]] = {
    GENERATION: frozenset({"tensor_parallel_size", "gpu_memory_utilization", "max_num_seqs", "engine_overrides",
                           "sleep_level", "verbose"}) | _TRANSPORT_KEYS,
    BENCHMARK: frozenset({"tensor_parallel_size", "gpu_memory_utilization", "max_num_seqs", "engine_overrides",
                          "council_sleep_level", "system_sleep_level", "system_max_batch_size",
                          "council_max_batch_size", "user_chunk_size", "verbose"}) | _TRANSPORT_KEYS,
}


def _load_toml(path: str, keys: frozenset[str], parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Read a TOML file, and stop the parse when it holds a top-level key that it may not hold."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    unknown = sorted(set(data) - keys)
    if unknown:
        parser.error(f"{path} holds {', '.join(unknown)}; its top-level keys are {', '.join(sorted(keys))}")
    return data


def _given(option: str, command_line: list[str]) -> bool:
    """Return whether the command line gives the option, as `--option value` or `--option=value`."""
    return any(argument == option or argument.startswith(option + "=") for argument in command_line)


def command_line_options(parser: argparse.ArgumentParser, argv: list[str] | None = None) -> set[str]:
    """Return the options, by dest, that the command line itself gives, not the protocol or machine file.

    A machine file serves the launches of every backend, so a check that refuses the options of
    another backend looks only at these.
    """
    command_line = sys.argv[1:] if argv is None else list(argv)
    return {action.dest for action in parser._actions
            if any(_given(option, command_line) for option in action.option_strings)}


def check_model_names(parser: argparse.ArgumentParser, option: str, names: list[str]) -> None:
    """Stop the parse on a model name that names no local folder and no Hugging Face id.

    A model of a vLLM engine is a local folder or a hub id of the form org/name. A bare name such
    as gpt-oss-120b that is no folder here is a protocol file's council name without the machine
    file's models_dir, or a tested system given by its folder name alone.
    """
    unresolved = [name for name in names if "/" not in name and os.sep not in name and not os.path.isdir(name)]
    if unresolved:
        parser.error(f"--{option}: {', '.join(unresolved)} is neither a local model folder nor a Hugging Face id "
                     f"(org/name). Give the model's path or hub id, or set models_dir in the machine file for "
                     f"the bare names of a protocol file.")


def _with_models_dir(name: str, models_dir: str | None) -> str:
    """A bare model name becomes <models_dir>/<name>; a path or a hub id ("org/name") stays as it is."""
    if models_dir is None or "/" in name or os.sep in name:
        return name
    return os.path.join(models_dir, name)


def _as_arguments(values: dict[str, Any], parser: argparse.ArgumentParser) -> list[str]:
    """Write file values as command-line arguments: a list gives several values, and true a flag."""
    options = {action.dest: action for action in parser._actions}  # argparse has no public list
    arguments: list[str] = []
    for key, value in values.items():
        action = options.get(key)
        option = action.option_strings[-1] if action is not None and action.option_strings else f"--{key}"
        if isinstance(value, bool) and action is not None and action.nargs == 0:
            arguments += [option] if value else []
        else:
            arguments += [option, *map(str, value if isinstance(value, list) else [value])]
    return arguments


def parse_arguments(parser: argparse.ArgumentParser, kind: str,
                    argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse an entry point's command line with its optional protocol and machine files.

    Args:
        parser: The entry point's parser, with every option added.
        kind: "generation" or "benchmark", the table of the machine file that applies.
        argv: The arguments, sys.argv[1:] by default.

    Returns:
        The parsed options, and the record for the run manifest: each file's path and
        SHA-256 (None without the file) and every resolved option ("arguments").
    """
    parser.add_argument("--config", type=str, default=None,
                        help=f"Protocol file (TOML) with the settings that define the run, such as "
                             f"configs/paper/{kind}_bird.toml. Flags given here replace its values")
    parser.add_argument("--machine", type=str, default=None,
                        help="Machine file (TOML) with the paths, parallelism and batch sizes of this machine "
                             "(template: configs/machine.example.toml). Flags given here replace its values")
    parser.allow_abbrev = False
    command_line = sys.argv[1:] if argv is None else list(argv)

    # The two files, and db_name, which chooses the database root, are read before the parse
    pre_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for option in ("--config", "--machine", "--db_name"):
        pre_parser.add_argument(option, type=str, default=None)
    known, _ = pre_parser.parse_known_args(command_line)

    protocol: dict[str, Any] = {}
    machine: dict[str, Any] = {}
    record: dict[str, Any] = {"protocol_file": None, "protocol_sha256": None,
                              "machine_file": None, "machine_sha256": None}
    if known.config:
        protocol = dict(_load_toml(known.config, PROTOCOL_FILE_KEYS, parser).get("protocol", {}))
        folder = os.path.dirname(os.path.abspath(known.config))
        for key in PATH_KEYS & protocol.keys():
            protocol[key] = os.path.normpath(os.path.join(folder, protocol[key]))
        record.update(protocol_file=os.path.abspath(known.config), protocol_sha256=file_sha256(known.config))
    if known.machine:
        data = _load_toml(known.machine, MACHINE_FILE_KEYS, parser)
        if data.get("models_dir") == PLACEHOLDER:
            parser.error(f"{known.machine}: models_dir is still {PLACEHOLDER}. Replace it with the folder of your models.")
        for table, allowed in MACHINE_KEYS.items():
            other = sorted(set(data.get(table, {})) - allowed)
            if other:
                parser.error(f"{known.machine}: [{table}] holds {', '.join(other)}, which a machine file may not set. "
                             f"Give it in the protocol file or on the command line. The [{table}] table may "
                             f"set {', '.join(sorted(allowed))}.")
        folder = os.path.dirname(os.path.abspath(known.machine))
        models_dir = os.path.normpath(os.path.join(folder, data["models_dir"])) if "models_dir" in data else None
        for key in MODEL_KEYS & protocol.keys():
            protocol[key] = [_with_models_dir(name, models_dir) for name in protocol[key]]
        machine = dict(data.get(kind, {}))
        for key in MACHINE_PATH_KEYS & machine.keys():
            machine[key] = os.path.normpath(os.path.join(folder, machine[key]))
        db_name = known.db_name or protocol.get("db_name")
        databases = data.get("databases", {})
        if db_name in databases:
            if databases[db_name] == PLACEHOLDER:
                parser.error(f"{known.machine}: the database root of '{db_name}' is still {PLACEHOLDER}. "
                             f"Replace it with the folder that holds the dataset's databases.")
            machine["db_root_path"] = os.path.normpath(os.path.join(folder, databases[db_name]))
        elif db_name is not None and not _given("--db_root_path", command_line):
            parser.error(f"{known.machine} has no database root for the dataset '{db_name}' in its [databases] table. "
                         f"Add one, or pass --db_root_path.")
        record.update(machine_file=os.path.abspath(known.machine), machine_sha256=file_sha256(known.machine))

    args = parser.parse_args(_as_arguments(protocol, parser) + _as_arguments(machine, parser) + command_line)
    record["arguments"] = dict(sorted(vars(args).items()))
    return args, record
