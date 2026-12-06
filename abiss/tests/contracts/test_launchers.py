"""Contract between the launchers in scripts/, the presets in configs/paper/ and the code.

Run `pytest tests/contracts` after you change a launcher, a preset or the model list. Every
model folder that a launcher or a preset names must have settings in utils/model_configs.py,
or the run stops at startup. The tests read the files as text and need no GPU.
"""
import re
import tomllib
from pathlib import Path

import pytest

from utils.model_configs import MODEL_ENGINE_SETTINGS

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
PRESETS = SCRIPTS.parent / "configs" / "paper"

def _launcher_model_folders() -> list[tuple[str, str]]:
    """Return (launcher or preset, model folder name) for every model that a launcher or a preset names.

    A launcher names a model as "${MODELS_DIR}/<folder>" or in a SYSTEMS=(...) or COUNCIL=(...)
    list, and a preset in its model_names and feedback_models.
    """
    found: list[tuple[str, str]] = []
    for path in sorted(SCRIPTS.rglob("*.sh")):
        text = path.read_text(encoding="utf-8")
        names = re.findall(r"\$\{MODELS_DIR\}/([\w.-]+)", text)
        for group in re.findall(r"\b(?:SYSTEMS|COUNCIL)=\(([^)]*)\)", text):
            names.extend(group.split())
        launcher = str(path.relative_to(SCRIPTS.parent))
        found.extend((launcher, name) for name in dict.fromkeys(names) if "__SET_ME__" not in name)
    for path in sorted(PRESETS.glob("*.toml")):
        protocol = tomllib.loads(path.read_text(encoding="utf-8"))["protocol"]
        names = protocol.get("model_names", []) + protocol.get("feedback_models", [])
        found.extend((str(path.relative_to(SCRIPTS.parent)), name) for name in dict.fromkeys(names))
    return found


@pytest.mark.parametrize("launcher, folder", _launcher_model_folders(),
                         ids=lambda value: value)
def test_every_model_that_a_launcher_names_has_engine_settings(launcher, folder):
    assert folder in MODEL_ENGINE_SETTINGS, (
        f"{launcher} names the model folder '{folder}', which MODEL_ENGINE_SETTINGS in utils/model_configs.py "
        f"does not list, so the run would stop at startup. Add the model there, or fix the folder name.")


def test_launchers_turn_deep_gemm_off():
    """Both pipelines must run the same FP8 kernels, with DeepGEMM off: the shared library sets it, and both
    pipelines' libraries source the shared one."""
    text = (SCRIPTS / "common.sh").read_text(encoding="utf-8")
    for line in ("export VLLM_USE_DEEP_GEMM=0", "export VLLM_MOE_USE_DEEP_GEMM=0"):
        assert re.search(rf"^{line}$", text, re.MULTILINE), (
            f"scripts/common.sh does not contain '{line}'. Both pipelines must run the same FP8 kernels, "
            f"with DeepGEMM off.")
    for library in ("generation/common.sh", "benchmark/common.sh"):
        assert 'source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"' in (SCRIPTS / library).read_text(
            encoding="utf-8"), f"scripts/{library} does not source scripts/common.sh, which turns DeepGEMM off."
