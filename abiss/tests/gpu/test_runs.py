"""A tiny generation run and a tiny benchmark run with real models, checked as the CPU pipeline tests check theirs.

The generation runs on one database with one sample per recipe, one style and one
difficulty, and the council writes and validates. The benchmark runs the chosen systems in
every category use, on the questions of --questions balanced with two questions per category,
or on every question of the generation's output. That output is too small to balance: a
category often keeps a single question, which the balancing refuses. Both run as subprocesses with the suite's
--engine-overrides file as their --engine_overrides, with their usage and trace logs in the output folder.

The output checks (tests/pipeline_checks.py) must hold for any correct run.
"""
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from analysis.results.inputs import load_runs
from analysis.results.tables import build_summary, render_markdown
from utils.run_records import tracking_path_for
from dataset_dataclasses.question import get_all_question_difficulties, get_all_question_styles
from db_datasets.db_dataset import DBDataset
from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR
from tests.pipeline_checks import (
    check_benchmark_outputs, check_generation_outputs, check_trace_ids,
)
from utils.model_configs import model_folder_name

CODE_DIR = Path(__file__).resolve().parents[2]
# The smallest even cap: two questions, or one ambiguous pair, per category
BALANCE_CAP = 2
_STDERR_TAIL = 3000


@dataclass
class EntryPointRun:
    folder: Path
    returncode: int

    @property
    def usage_log(self) -> str:
        return str(self.folder / "usage.jsonl")

    @property
    def trace_log(self) -> str:
        return str(self.folder / "trace.jsonl")

    def require_finished(self) -> None:
        if self.returncode != 0:
            pytest.skip(f"the run in {self.folder} did not finish (see its test of the exit code)")

    def stderr_tail(self) -> str:
        return (self.folder / "stderr.log").read_text(errors="replace")[-_STDERR_TAIL:]


def run_end_outcomes(usage_log: str) -> list[str]:
    """The outcome of each attempt that the usage log records, in order."""
    with open(usage_log, encoding="utf-8") as f:
        return [record["outcome"] for record in map(json.loads, f) if record.get("event") == "end"]


def run_script(script: str, arguments: list[str], folder: Path, gpu_options) -> EntryPointRun:
    """Run an entry point with the machine's engine overrides, with its logs and the applied overrides in folder."""
    folder.mkdir(parents=True)
    (folder / "engine_overrides.json").write_text(json.dumps({
        "file": gpu_options.engine_overrides_path, "engine_overrides": gpu_options.engine_overrides,
        "gpu_memory_utilization": gpu_options.gpu_memory_utilization}, indent=2))
    if gpu_options.engine_overrides_path:
        arguments = [*arguments, "--engine_overrides", gpu_options.engine_overrides_path]
    run = EntryPointRun(folder, returncode=-1)
    env = {**os.environ, USAGE_LOG_ENV_VAR: run.usage_log, TRACE_LOG_ENV_VAR: run.trace_log}
    with open(folder / "stdout.log", "w") as stdout, open(folder / "stderr.log", "w") as stderr:
        run.returncode = subprocess.run([sys.executable, script, *arguments], cwd=CODE_DIR, env=env,
                                        stdout=stdout, stderr=stderr).returncode
    return run


def common_arguments(gpu_options, db_id: str) -> list[str]:
    arguments = ["--db_name", gpu_options.db_name, "--db_root_path", gpu_options.db_root, "--db_ids", db_id,
                 "--model_names", *gpu_options.council, "--tensor_parallel_size", str(gpu_options.tensor_parallel_size)]
    if gpu_options.gpu_memory_utilization is not None:
        arguments += ["--gpu_memory_utilization", str(gpu_options.gpu_memory_utilization)]
    if gpu_options.sampling_overrides_path:
        arguments += ["--sampling_overrides", gpu_options.sampling_overrides_path]
    return arguments


@pytest.fixture(scope="module")
def db(gpu_options):
    if gpu_options.db_root is None:
        pytest.skip("the runs need --db-root")
    dataset = DBDataset(gpu_options.db_root, gpu_options.db_name)
    yield dataset
    dataset.close_connections()


@pytest.fixture(scope="module")
def db_id(gpu_options, db) -> str:
    return gpu_options.db_id or db.get_db_ids()[0]


@pytest.fixture(scope="module")
def generation(gpu_options, gpu_out, db_id) -> EntryPointRun:
    folder = gpu_out / "generation"
    arguments = [*common_arguments(gpu_options, db_id), "--n_samples", "1",
                 "--styles", get_all_question_styles()[0].value,
                 "--difficulties", get_all_question_difficulties()[0].value,
                 "--intermediate_results_folder", str(folder / "run"), "--output_path", str(folder / "questions.json")]
    return run_script("do_question_generation.py", arguments, folder, gpu_options)


@pytest.fixture(scope="module")
def benchmark(request, gpu_options, gpu_out, db_id) -> tuple[EntryPointRun, list[str]]:
    """The benchmark run and its result files, one per system."""
    if not gpu_options.systems:
        pytest.skip("the benchmark run needs --systems")
    questions = gpu_options.questions
    # A given question file is balanced; the generation's few questions are all used
    balancing = ["--balanced", "--balance_cap", str(BALANCE_CAP)] if questions else []
    if not questions:
        generated = request.getfixturevalue("generation")
        generated.require_finished()
        questions = [str(generated.folder / "questions.json")]
    folder = gpu_out / "benchmark"
    outputs = [str(folder / f"{model_folder_name(system)}.json") for system in gpu_options.systems]
    arguments = [*common_arguments(gpu_options, db_id), "--question_path", *questions,
                 "--system_models", *gpu_options.systems, "--output_paths", *outputs,
                 *balancing, "--intermediate_results_folder", str(folder / "run")]
    return run_script("do_interaction.py", arguments, folder, gpu_options), outputs


def test_the_generation_run_finishes(generation):
    assert generation.returncode == 0, f"The generation run stopped:\n{generation.stderr_tail()}"
    assert run_end_outcomes(generation.usage_log)[-1:] == ["finished"]


def test_the_generation_output_passes_every_output_check(generation, gpu_options, db):
    generation.require_finished()
    check_generation_outputs(str(generation.folder / "questions.json"), str(generation.folder / "run"), db,
                             council=gpu_options.council)


def test_every_generation_record_points_to_a_trace_line(generation):
    generation.require_finished()
    check_trace_ids([tracking_path_for(str(generation.folder / "questions.json"))], generation.trace_log)


def test_the_benchmark_run_finishes(benchmark):
    run, _ = benchmark
    assert run.returncode == 0, f"The benchmark run stopped:\n{run.stderr_tail()}"
    assert run_end_outcomes(run.usage_log)[-1:] == ["finished"]


def test_the_benchmark_output_passes_every_output_check(benchmark):
    run, outputs = benchmark
    run.require_finished()
    check_benchmark_outputs(outputs)


def test_every_benchmark_record_points_to_a_trace_line(benchmark):
    run, outputs = benchmark
    run.require_finished()
    check_trace_ids([*outputs, *map(tracking_path_for, outputs)], run.trace_log)


def test_the_benchmark_results_load_in_the_analysis(benchmark):
    run, outputs = benchmark
    run.require_finished()
    runs = load_runs(outputs)
    assert render_markdown(build_summary(runs, [r.system for r in runs]))
