"""Settings, options and fixtures shared by every test.

The model layer writes the usage log and the trace log to the paths in ABISS_USAGE_LOG and
ABISS_TRACE_LOG. A shell that exports them, for example after sourcing a launcher's
settings, would otherwise collect the lines of fake models in a real run's logs.

The fixture db is the small 'shop' database of the generation and validation tests. A test
module that needs other tables or rows defines its own db, which takes precedence.

The options of the GPU suite are registered here, so that pytest knows them in every
session; tests/gpu/conftest.py uses them. The tests marked model_files read real tokenizer
files from the local Hugging Face cache and run only with --model-files.
"""
import pytest

# The shared helpers and checks hold asserts of their own, so pytest rewrites them as it does
# the test modules. This must come before they are imported.
pytest.register_assert_rewrite("tests.helpers", "tests.pipeline_checks")

from db_datasets.db_dataset import DBDataset  # noqa: E402
from utils.run_records import TRACE_LOG_ENV_VAR, USAGE_LOG_ENV_VAR  # noqa: E402
from tests.helpers.pipeline import build_shop_database  # noqa: E402


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--model-files", action="store_true",
                     help="Run the tests marked model_files, which read real tokenizer files from the local "
                          "Hugging Face cache.")
    gpu = parser.getgroup("gpu", "GPU suite (tests/gpu, opt-in; lists are comma-separated)")
    gpu.addoption("--gpu", action="store_true", help="Run the GPU suite in tests/gpu.")
    gpu.addoption("--council", default="", help="Council models (folders or hub ids), two or more, e.g. /m/a,/m/b,/m/c.")
    gpu.addoption("--systems", default="", help="Tested-system models; without them the benchmark run is skipped.")
    gpu.addoption("--db-root", default=None, help="Database root: <root>/<db_id>/<db_id>.sqlite.")
    gpu.addoption("--db-name", default="smoke", help="Dataset name recorded in the outputs.")
    gpu.addoption("--db-id", default=None, help="The one database of the runs (default: the first of the root).")
    gpu.addoption("--questions", default="", help="Question files of the benchmark run (default: the generation run's output).")
    gpu.addoption("--gpu-out", default=None, help="New folder for the outputs and logs (default: a pytest temporary folder).")
    gpu.addoption("--tensor-parallel-size", type=int, default=1, help="Tensor parallel size of every model.")
    gpu.addoption("--gpu-memory-utilization", type=float, default=None, help="GPU memory share of every engine.")
    gpu.addoption("--engine-overrides", default=None,
                  help="JSON file: model folder name -> engine settings applied over utils/model_configs.py.")
    gpu.addoption("--sampling-overrides", default=None, help="Sampling overrides file passed to both entry points.")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--model-files"):
        return
    skip = pytest.mark.skip(reason="reads real tokenizer files from the local Hugging Face cache; run with --model-files")
    for item in items:
        if item.get_closest_marker("model_files"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def no_run_logs_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset both log paths for the test; a test that needs a log sets its own path."""
    monkeypatch.delenv(USAGE_LOG_ENV_VAR, raising=False)
    monkeypatch.delenv(TRACE_LOG_ENV_VAR, raising=False)


@pytest.fixture
def db(tmp_path) -> DBDataset:
    """A dataset with one database 'shop' of three items."""
    dataset = DBDataset(db_root_path=str(build_shop_database(tmp_path / "root")), db_name="test")
    yield dataset
    dataset.close_connections()
