"""Options, start checks and shared fixtures of the GPU suite.

Without --gpu every test here is skipped. With --gpu the suite first checks, before any model
loads, that vLLM is installed and not replaced by the CPU tests' stub, and that a CUDA GPU is
visible for each tensor-parallel rank. It stops with one message that lists every problem.

The suite keeps its outputs (logs and run folders) in --gpu-out, or in a pytest temporary folder.
"""
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from utils.model_configs import load_engine_overrides

GPU_DIR = Path(__file__).resolve().parent
_SKIP_REASON = "GPU suite: run it with `pytest tests/gpu --gpu --council MODEL,MODEL ...` (see docs/TESTING.md)"


def _listed(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class GpuOptions:
    council: list[str]
    systems: list[str]
    db_root: str | None
    db_name: str
    db_id: str | None
    questions: list[str]
    out: str | None
    tensor_parallel_size: int
    gpu_memory_utilization: float | None
    engine_overrides_path: str | None
    sampling_overrides_path: str | None
    engine_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: pytest.Config) -> "GpuOptions":
        return cls(council=_listed(config.getoption("--council")), systems=_listed(config.getoption("--systems")),
                   db_root=config.getoption("--db-root"), db_name=config.getoption("--db-name"),
                   db_id=config.getoption("--db-id"), questions=_listed(config.getoption("--questions")),
                   out=config.getoption("--gpu-out"), tensor_parallel_size=config.getoption("--tensor-parallel-size"),
                   gpu_memory_utilization=config.getoption("--gpu-memory-utilization"),
                   engine_overrides_path=config.getoption("--engine-overrides"),
                   sampling_overrides_path=config.getoption("--sampling-overrides"))

    @property
    def models(self) -> list[str]:
        """The council and the systems, each once."""
        return list(dict.fromkeys(self.council + self.systems))


_OPTIONS = pytest.StashKey[GpuOptions]()


def _environment_problems(options: GpuOptions) -> list[str]:
    problems = []
    loaded = sys.modules.get("vllm")
    if loaded is not None and not getattr(loaded, "__file__", None):
        problems.append("a stub of vLLM is loaded: run the GPU suite in its own session (`pytest tests/gpu ...`), "
                        "not together with the CPU tests")
    elif loaded is None and importlib.util.find_spec("vllm") is None:
        problems.append("vLLM is not installed (pip install -r requirements-gpu.txt on a machine with a CUDA GPU)")
    try:
        import torch
        if not torch.cuda.is_available():
            problems.append(f"no CUDA GPU is visible (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
        elif torch.cuda.device_count() < options.tensor_parallel_size:
            problems.append(f"--tensor-parallel-size {options.tensor_parallel_size} needs that many GPUs, "
                            f"{torch.cuda.device_count()} are visible")
    except ImportError:
        problems.append("torch is not installed")
    return problems


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    gpu_items = [item for item in items if GPU_DIR in item.path.parents]
    for item in gpu_items:
        item.add_marker(pytest.mark.gpu)
    if not config.getoption("--gpu"):
        for item in gpu_items:
            # First, so that this reason wins over the skip of an empty model list
            item.add_marker(pytest.mark.skip(reason=_SKIP_REASON), append=False)


def pytest_sessionstart(session: pytest.Session) -> None:
    config = session.config
    if not config.getoption("--gpu"):
        return
    # The start checks below ask torch for the GPUs, and after that a forked child of this
    # process cannot use CUDA. vLLM notices only once a model has loaded, so it would fork the
    # first engine, which then fails. Every engine process is therefore spawned, as vLLM
    # already does for the later models.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    options = GpuOptions.from_config(config)
    problems = _environment_problems(options)
    if problems:
        raise pytest.UsageError("The GPU suite cannot start:\n" + "\n".join(f"  - {problem}" for problem in problems))
    options.engine_overrides = load_engine_overrides(options.engine_overrides_path)
    config.stash[_OPTIONS] = options



@pytest.fixture(scope="session")
def gpu_options(pytestconfig: pytest.Config) -> GpuOptions:
    return pytestconfig.stash[_OPTIONS]


@pytest.fixture(scope="session")
def gpu_out(gpu_options: GpuOptions, tmp_path_factory: pytest.TempPathFactory) -> Path:
    if gpu_options.out is None:
        return tmp_path_factory.mktemp("gpu")
    if os.path.isdir(gpu_options.out) and os.listdir(gpu_options.out):
        raise pytest.UsageError(f"--gpu-out {gpu_options.out} is not empty: give a new folder, because each run writes "
                                f"its own run folder there")
    os.makedirs(gpu_options.out, exist_ok=True)
    return Path(gpu_options.out)
