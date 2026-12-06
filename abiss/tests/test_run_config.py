"""Tests of the protocol and machine files (utils/run_config.py), the presets in configs/paper/
and the launchers in scripts/.

The launcher tests run a launcher with a stand-in Python that records the arguments it
receives. The tests need bash but no GPU and no vLLM.
"""
import argparse
import json
import os
import runpy
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import utils.run_config as run_config
from tests.helpers.vllm_stub import install_vllm_stub
from utils.run_config import BENCHMARK, GENERATION
from utils.run_records import file_sha256

CODE_ROOT: Path = Path(__file__).resolve().parents[1]
PRESETS: Path = CODE_ROOT / "configs" / "paper"
MACHINE_TEMPLATE: Path = CODE_ROOT / "configs" / "machine.example.toml"
ENTRY_POINTS: dict[str, str] = {GENERATION: "do_question_generation.py", BENCHMARK: "do_interaction.py"}
# The paths that the test machine has; the launchers get the same ones through their variables
MODELS_DIR = "/models"
DATABASE_ROOTS = {"bird_dev": "/data/bird/dev_databases", "spider_test": "/data/spider/test_databases"}


class _Parsed(Exception):
    """Raised after an entry point parsed its options, so that the test stops it before any work."""

    def __init__(self, options, record, parser):
        super().__init__("parsed")
        # Exception reserves the name args
        self.options, self.record, self.parser = options, record, parser


def parse_entry_point(kind: str, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> _Parsed:
    """Run an entry point as __main__ up to its parse_arguments call and return what it parsed."""
    install_vllm_stub()
    original = run_config.parse_arguments

    def stop_after_parsing(parser, entry_kind, argv=None):
        args, record = original(parser, entry_kind, argv)
        raise _Parsed(args, record, parser)

    with monkeypatch.context() as patch:
        patch.setattr(run_config, "parse_arguments", stop_after_parsing)
        patch.setattr(sys, "argv", [ENTRY_POINTS[kind], *argv])
        with pytest.raises(_Parsed) as parsed:
            runpy.run_path(str(CODE_ROOT / ENTRY_POINTS[kind]), run_name="__main__")
    return parsed.value


def write_machine_file(path: Path) -> Path:
    """The shipped template with this test machine's paths in place of its placeholders."""
    text = MACHINE_TEMPLATE.read_text(encoding="utf-8")
    text = text.replace('models_dir = "__SET_ME__"', f'models_dir = "{MODELS_DIR}"')
    for db_name, root in DATABASE_ROOTS.items():
        text = text.replace(f'{db_name} = "__SET_ME__"', f'{db_name} = "{root}"')
    assert not [line for line in text.splitlines() if "__SET_ME__" in line and not line.lstrip().startswith("#")], \
        "The machine template has a placeholder that this test does not fill."
    path.write_text(text, encoding="utf-8")
    return path


def run_launcher(launcher: str, launcher_args: list[str], tmp_path: Path,
                 extra_environment: dict[str, str] | None = None) -> list[list[str]]:
    """Run a launcher with a stand-in Python and return the arguments of each entry-point call."""
    calls = tmp_path / "calls.jsonl"
    fake_python = tmp_path / "python"
    # `python -c` runs for real (a launcher's own checks use it); any other call records its arguments
    fake_python.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "-c" ]; then exec "{sys.executable}" "$@"; fi\n'
        f'exec "{sys.executable}" -c \'import json, sys; open(sys.argv[1], "a").write(json.dumps(sys.argv[2:]) + "\\n")\' '
        f'"{calls}" "$@"\n')
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IEXEC)
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHON": str(fake_python), "MODELS_DIR": MODELS_DIR,
        "GENERATION_RUN_DIR": "/generation_run", **(extra_environment or {}),
    }
    completed = subprocess.run(["bash", str(CODE_ROOT / "scripts" / launcher), *launcher_args], env=environment,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]


def _minimal_argv(kind: str, tmp_path: Path) -> list[str]:
    if kind == GENERATION:
        return ["--db_root_path", str(tmp_path), "--model_names", "m"]
    return ["--db_name", "d", "--db_root_path", str(tmp_path), "--question_path", "q.json", "--model_names", "m",
            "--system_models", "s", "--output_paths", "o.json"]


def _protocol_file(path: Path, body: str, kind: str = BENCHMARK) -> Path:
    path.write_text(f'kind = "{kind}"\n[protocol]\n{body}\n', encoding="utf-8")
    return path


@pytest.mark.parametrize("preset", sorted(PRESETS.glob("*.toml")), ids=lambda path: path.stem)
def test_every_preset_parses_with_a_machine_file(preset, tmp_path, monkeypatch):
    """A preset is the only copy of its run's settings, so each one must parse for its entry point."""
    kind = GENERATION if preset.stem.startswith(GENERATION) else BENCHMARK
    launch = [] if kind == GENERATION else ["--question_path", "q.json", "--system_models", "s", "--output_paths", "o.json"]
    machine = write_machine_file(tmp_path / "machine.toml")
    parsed = parse_entry_point(kind, ["--config", str(preset), "--machine", str(machine), *launch], monkeypatch)
    options = parsed.options
    assert options.db_name in preset.stem.replace("bird", "bird_dev").replace("spider", "spider_test")
    assert options.db_root_path == DATABASE_ROOTS[options.db_name]
    assert options.sampling_overrides == str(CODE_ROOT / "configs" / "sampling.json")
    assert options.model_names and all(name.startswith(f"{MODELS_DIR}/") for name in options.model_names)
    assert parsed.record["protocol_sha256"] == file_sha256(str(preset))


def test_a_flag_replaces_a_file_value(tmp_path, monkeypatch):
    machine = write_machine_file(tmp_path / "machine.toml")
    preset = PRESETS / "benchmark_bird.toml"
    parsed = parse_entry_point(BENCHMARK, [
        "--config", str(preset), "--machine", str(machine), "--council_max_tokens", "4096",
        "--tensor_parallel_size", "1", "--question_path", "q.json", "--system_models", "s",
        "--output_paths", "o.json"], monkeypatch)
    assert parsed.options.council_max_tokens == 4096 and parsed.options.tensor_parallel_size == 1
    assert parsed.options.model_names == [f"{MODELS_DIR}/{name}" for name in
                                       ("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8")]
    assert parsed.options.db_root_path == DATABASE_ROOTS["bird_dev"]
    record = parsed.record
    assert record["protocol_file"] == str(preset) and record["protocol_sha256"] == file_sha256(str(preset))
    assert record["machine_sha256"] == file_sha256(str(machine))
    assert record["arguments"]["council_max_tokens"] == 4096
    json.dumps(record)  # the record goes into the run manifest


def test_without_files_the_command_line_alone_sets_the_options(tmp_path, monkeypatch):
    parsed = parse_entry_point(BENCHMARK, _minimal_argv(BENCHMARK, tmp_path), monkeypatch)
    assert parsed.record["protocol_file"] is None and parsed.record["machine_file"] is None
    assert parsed.options.max_steps == 3 and parsed.options.model_names == ["m"]


def test_a_protocol_file_names_the_systems_sampling_file_from_its_folder(tmp_path, monkeypatch):
    """Like the council's file, the tested systems' sampling file is read from the protocol file's folder."""
    folder = tmp_path / "presets"
    folder.mkdir()
    protocol = _protocol_file(folder / "protocol.toml", 'system_sampling_overrides = "systems.json"')
    parsed = parse_entry_point(BENCHMARK, ["--config", str(protocol), *_minimal_argv(BENCHMARK, tmp_path)], monkeypatch)
    assert parsed.options.system_sampling_overrides == str(folder / "systems.json")


@pytest.mark.parametrize("protocol", ["max_step = 3", "max_steps = 'three'", "balance_by = 'subcategory'"],
                         ids=["unknown-key", "wrong-type", "wrong-choice"])
def test_the_parser_checks_file_values(protocol, tmp_path, monkeypatch):
    argv = ["--config", str(_protocol_file(tmp_path / "protocol.toml", protocol))]
    with pytest.raises(SystemExit):
        parse_entry_point(BENCHMARK, argv + _minimal_argv(BENCHMARK, tmp_path), monkeypatch)


@pytest.mark.parametrize("option, text", [("--config", 'kind = "benchmark"\n[protocols]\nseed = 42\n'),
                                          ("--machine", "[generaton]\ntensor_parallel_size = 4\n")],
                         ids=["protocol", "machine"])
def test_a_misspelled_table_is_refused(option, text, tmp_path, monkeypatch, capsys):
    path = tmp_path / "file.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_entry_point(BENCHMARK, [option, str(path), *_minimal_argv(BENCHMARK, tmp_path)], monkeypatch)
    assert ("protocols" if option == "--config" else "generaton") in capsys.readouterr().err


def test_an_abbreviated_option_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        parse_entry_point(BENCHMARK, ["--conf", str(PRESETS / "benchmark_bird.toml"),
                                      *_minimal_argv(BENCHMARK, tmp_path)], monkeypatch)


def test_the_sleep_levels_come_from_the_machine_file(tmp_path, monkeypatch):
    machine = tmp_path / "machine.toml"
    machine.write_text("[generation]\nsleep_level = 1\n[benchmark]\ncouncil_sleep_level = 1\nsystem_sleep_level = 2\n"
                       "gpu_memory_utilization = 0.85\n", encoding="utf-8")
    generation = parse_entry_point(GENERATION, ["--machine", str(machine), *_minimal_argv(GENERATION, tmp_path)],
                                   monkeypatch)
    assert generation.options.sleep_level == 1 and generation.record["arguments"]["sleep_level"] == 1
    benchmark = parse_entry_point(BENCHMARK, ["--machine", str(machine), *_minimal_argv(BENCHMARK, tmp_path)],
                                  monkeypatch)
    assert (benchmark.options.council_sleep_level, benchmark.options.system_sleep_level) == (1, 2)
    assert benchmark.options.gpu_memory_utilization == 0.85


def test_a_machine_file_names_its_engine_overrides_from_its_folder(tmp_path, monkeypatch):
    """A relative engine-overrides file in a machine file is read from the machine file's folder, like models_dir."""
    folder = tmp_path / "machine"
    folder.mkdir()
    machine = folder / "machine.toml"
    machine.write_text('[benchmark]\nengine_overrides = "engines.json"\n', encoding="utf-8")
    parsed = parse_entry_point(BENCHMARK, ["--machine", str(machine), *_minimal_argv(BENCHMARK, tmp_path)], monkeypatch)
    assert parsed.options.engine_overrides == str(folder / "engines.json")


@pytest.mark.parametrize("kind", [GENERATION, BENCHMARK])
def test_the_engine_overrides_keep_their_shares_without_a_run_wide_share(kind, tmp_path, monkeypatch):
    """Without --gpu_memory_utilization, each engine takes its share from the engine-overrides file in both entry
    points: a run-wide default would replace the shares, and a resident worker warmed with them would then start a
    second engine of each model during the job's generation (the booth's light council, 4 Dec 2026)."""
    import importlib
    from utils.model_configs import get_engine_kwargs
    folder = tmp_path / "machine"
    folder.mkdir()
    (folder / "engines.json").write_text(json.dumps({"tuned-model": {"gpu_memory_utilization": 0.3}}), encoding="utf-8")
    machine = folder / "machine.toml"
    machine.write_text(f'[{kind}]\nengine_overrides = "engines.json"\n', encoding="utf-8")
    parsed = parse_entry_point(kind, ["--machine", str(machine), *_minimal_argv(kind, tmp_path)], monkeypatch)
    assert parsed.options.gpu_memory_utilization is None
    monkeypatch.setitem(importlib.import_module("utils.model_configs").MODEL_ENGINE_SETTINGS, "tuned-model", {})
    kwargs = get_engine_kwargs("tuned-model", 2, engine_overrides={"tuned-model": {"gpu_memory_utilization": 0.3}},
                               gpu_memory_utilization=parsed.options.gpu_memory_utilization)
    assert kwargs["gpu_memory_utilization"] == 0.3


@pytest.mark.skipif(shutil.which("bash") is None, reason="the launchers need bash")
@pytest.mark.parametrize("launcher, launcher_args, environment, presets, condition_args", [
    ("run_full_benchmark.sh", ["big"], {}, ["benchmark_bird", "benchmark_spider"], []),
    ("run_full_benchmark.sh", ["big"], {"CONDITION": "floor"}, ["benchmark_bird", "benchmark_spider"],
     ["--max_steps", "0"]),
    ("run_full_benchmark.sh", ["big"], {"CONDITION": "oracle"}, ["benchmark_bird", "benchmark_spider"],
     ["--oracle_knowledge", "--max_steps", "1", "--category_uses", "ground_truth"]),
    ("run_qwen_only_benchmark.sh", [], {"QWEN_ONLY_CAP": "8"}, ["benchmark_bird"],
     ["--model_names", f"{MODELS_DIR}/Qwen3.5-122B-A10B-FP8", "--feedback_models",
      *(f"{MODELS_DIR}/{name}" for name in ("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"))]),
    ("run_qwen_only_benchmark.sh", [], {"QWEN_ONLY_CAP": "8", "USER_COUNCIL": "three"}, ["benchmark_bird"], []),
], ids=["main", "floor", "oracle", "qwen-only", "qwen-only-three-model-user"])
def test_the_benchmark_launchers_run_their_presets_with_the_machine_file(launcher, launcher_args, environment, presets,
                                                                         condition_args, tmp_path):
    environment = {**environment, "MACHINE": "/machine.toml", "RUN_DIR": str(tmp_path / "run")}
    calls = run_launcher(f"benchmark/{launcher}", [*launcher_args, "--council_sleep_level", "1"], tmp_path,
                         environment)
    assert [call[call.index("--config") + 1] for call in calls] == [
        str(PRESETS / f"{preset}.toml") for preset in presets]
    for call in calls:
        assert call[call.index("--machine") + 1] == "/machine.toml"
        assert "--resume" not in call
        assert call[-2 - len(condition_args):] == [*condition_args, "--council_sleep_level", "1"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="the launchers need bash")
@pytest.mark.parametrize("launcher, presets", [
    ("run_three_model_generation.sh", ["generation_bird", "generation_spider"]),
    ("run_qwen_only_generation.sh", ["generation_bird_qwen_only"]),
], ids=["three-model", "qwen-only"])
def test_the_generation_launchers_run_their_presets_with_the_machine_file(launcher, presets, tmp_path):
    environment = {"MACHINE": "/machine.toml", "RUN_DIR": str(tmp_path / "run")}
    calls = run_launcher(f"generation/{launcher}", ["--sleep_level", "1"], tmp_path, environment)
    assert [call[call.index("--config") + 1] for call in calls] == [
        str(PRESETS / f"{preset}.toml") for preset in presets]
    for call in calls:
        assert call[call.index("--machine") + 1] == "/machine.toml"
        assert "--resume" not in call
        assert call[-2:] == ["--sleep_level", "1"]


@pytest.mark.skipif(shutil.which("bash") is None, reason="the launchers need bash")
@pytest.mark.parametrize("missing_tracking, started", [(False, ["spider_test_big"]), (True, ["bird_dev_big", "spider_test_big"])],
                         ids=["finished", "partly-written"])
def test_a_resumed_benchmark_launch_skips_a_run_whose_files_all_exist(missing_tracking, started, tmp_path):
    run_dir = tmp_path / "run"
    results = run_dir / "results"
    results.mkdir(parents=True)
    for model in ("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"):
        (results / f"bird_dev_sys_{model}.json").write_text("{}")
        if not (missing_tracking and model == "gpt-oss-120b"):
            (results / f"bird_dev_sys_{model}_council_tracking.json").write_text("{}")
    calls = run_launcher("benchmark/run_full_benchmark.sh", ["big"], tmp_path,
                         {"MACHINE": "/machine.toml", "RUN_DIR": str(run_dir), "RESUME": "1"})
    assert [call[call.index("--intermediate_results_folder") + 1].rsplit("/", 1)[-1] for call in calls] == started
    # RESUME=1 reaches every launch as --resume (scripts/common.sh, run_entry_point)
    assert all("--resume" in call for call in calls)


@pytest.mark.parametrize("script", ["do_question_generation.py", "do_interaction.py"])
def test_the_help_text_needs_neither_vllm_nor_torch_nor_the_api_sdks(script):
    """A machine without vLLM, torch or the optional API SDKs can read the options of both entry points."""
    blocker = (
        "import sys, runpy\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('vllm', 'torch', 'openai', 'anthropic'):\n"
        "            raise ImportError('blocked: ' + name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.argv = [{script!r}, '--help']\n"
        f"runpy.run_path({script!r}, run_name='__main__')\n")
    completed = subprocess.run([sys.executable, "-c", blocker], cwd=CODE_ROOT, capture_output=True, text=True,
                               timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert "--config" in completed.stdout and "--machine" in completed.stdout


@pytest.mark.parametrize("placeholder", ["models_dir", "bird_dev"])
def test_a_placeholder_that_the_run_uses_is_refused(placeholder, tmp_path, monkeypatch, capsys):
    """A path of the template that is still __SET_ME__ names no folder, so the parse stops and says what
    to replace. The placeholder of a dataset that the run does not use stays allowed."""
    machine = write_machine_file(tmp_path / "machine.toml")
    text = machine.read_text(encoding="utf-8")
    spider = f'spider_test = "{DATABASE_ROOTS["spider_test"]}"'
    used = f'models_dir = "{MODELS_DIR}"' if placeholder == "models_dir" else f'bird_dev = "{DATABASE_ROOTS["bird_dev"]}"'
    bird_run = ["--config", str(PRESETS / "generation_bird.toml"), "--machine", str(machine)]
    machine.write_text(text.replace(spider, 'spider_test = "__SET_ME__"'), encoding="utf-8")
    assert parse_entry_point(GENERATION, bird_run, monkeypatch).options.db_name == "bird_dev"
    machine.write_text(text.replace(used, used.split(" = ")[0] + ' = "__SET_ME__"'), encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_entry_point(GENERATION, bird_run, monkeypatch)
    assert "__SET_ME__" in capsys.readouterr().err


def test_a_machine_file_without_the_runs_dataset_needs_the_root(tmp_path, monkeypatch, capsys):
    """Without a root for the run's dataset, the parse names the dataset and the machine file, instead of
    argparse's bare "--db_root_path is required"; the root on the command line is enough."""
    machine = tmp_path / "machine.toml"
    machine.write_text(f'models_dir = "{MODELS_DIR}"\n[databases]\nspider_test = "/data/spider"\n', encoding="utf-8")
    bird_run = ["--config", str(PRESETS / "generation_bird.toml"), "--machine", str(machine)]
    with pytest.raises(SystemExit):
        parse_entry_point(GENERATION, bird_run, monkeypatch)
    assert "bird_dev" in capsys.readouterr().err
    assert parse_entry_point(GENERATION, [*bird_run, "--db_root_path", "/data/bird"], monkeypatch).options.db_root_path \
        == "/data/bird"


def test_a_bare_model_name_that_names_no_folder_is_refused(tmp_path, monkeypatch, capsys):
    """A path, a hub id (org/name) and a local folder name a model; a bare name that is no folder does not."""
    parser = argparse.ArgumentParser()
    (tmp_path / "local-model").mkdir()
    monkeypatch.chdir(tmp_path)
    run_config.check_model_names(parser, "model_names", ["/models/gpt-oss-120b", "Qwen/Qwen2.5-7B-Instruct", "local-model"])
    with pytest.raises(SystemExit):
        run_config.check_model_names(parser, "system_models", ["Qwen2.5-7B-Instruct"])
    assert "Qwen2.5-7B-Instruct" in capsys.readouterr().err


@pytest.mark.parametrize("table, key, value", [("generation", "seed", "43"), ("generation", "n_samples", "2"),
                                               ("benchmark", "max_steps", "1")])
def test_a_machine_file_may_not_set_a_protocol_option(table, key, value, tmp_path, monkeypatch, capsys):
    """A machine file changes where and how fast a run goes, never what it measures, so a protocol option
    in either of its tables stops the parse and says where the option belongs."""
    machine = write_machine_file(tmp_path / "machine.toml")
    machine.write_text(machine.read_text(encoding="utf-8").replace(f"[{table}]\n", f"[{table}]\n{key} = {value}\n"),
                       encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_entry_point(GENERATION, ["--config", str(PRESETS / "generation_bird.toml"), "--machine", str(machine)],
                          monkeypatch)
    error = capsys.readouterr().err
    assert key in error and "protocol file" in error


def test_an_api_council_ignores_the_machine_files_vllm_settings(tmp_path, capsys):
    """The machine file serves the launches of both backends, so its tensor_parallel_size does not stop a
    generation whose council runs behind an API; the same option on the command line still does."""
    install_vllm_stub()
    import do_question_generation
    machine = write_machine_file(tmp_path / "machine.toml")
    api_run = ["--config", str(PRESETS / "generation_bird.toml"), "--machine", str(machine),
               "--council_backend", "openai_compatible", "--api_base_url", "http://localhost:8000/v1"]
    args, _ = do_question_generation.parse_args(api_run)
    assert args.council_backend == "openai_compatible"
    with pytest.raises(SystemExit):
        do_question_generation.parse_args([*api_run, "--tensor_parallel_size", "4"])
    assert "--tensor_parallel_size" in capsys.readouterr().err

