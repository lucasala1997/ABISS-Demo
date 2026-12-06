"""The requirement files pin the versions of the paper's runs.

An unpinned package installs whatever release is current, which can change a prompt
(transformers' chat templates), the JSON grammars (xgrammar), the SQL fragments that the
simulated user sees (sqlglot) or the stated-answer check (pydantic), without any error.
"""
from pathlib import Path
import re

CODE = Path(__file__).resolve().parents[2]
PIN = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==[0-9][A-Za-z0-9.+\-]*$")


def requirement_lines(name):
    lines = []
    for raw in (CODE / name).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    return lines


def test_every_requirement_pins_one_exact_version():
    for name in ("requirements.txt", "requirements-gpu.txt"):
        for line in requirement_lines(name):
            assert PIN.match(line), f"{name}: '{line}' does not pin one exact version with =="


def test_the_gpu_file_pins_the_engine_and_what_decides_prompts_and_decoding():
    pinned = {line.split("==")[0].lower() for line in requirement_lines("requirements-gpu.txt")}
    assert {"vllm", "xgrammar", "transformers"} <= pinned


# Import names whose package is published under another name
DISTRIBUTION_OF = {"huggingface_hub": "huggingface-hub"}


def listed_packages():
    names = set()
    for name in ("requirements.txt", "requirements-gpu.txt", "requirements-api.txt"):
        for line in requirement_lines(name):
            names.add(re.split(r"[=<>;\s\[]", line, maxsplit=1)[0].lower().replace("_", "-"))
    return names


def test_every_imported_package_is_listed():
    # A package that a module imports but no requirement file names installs only by chance, through
    # another package, and an install without that package fails at the import. The annotation tool
    # has its own requirements file.
    import ast
    import sys
    local = {p.name for p in CODE.iterdir() if p.is_dir()} | {p.stem for p in CODE.glob("*.py")}
    missing = {}
    for path in CODE.rglob("*.py"):
        if "annotation_tool" in path.parts or "__pycache__" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module.split(".")[0]]
            else:
                continue
            for module in modules:
                if module in sys.stdlib_module_names or module in local:
                    continue
                package = DISTRIBUTION_OF.get(module, module).lower().replace("_", "-")
                if package not in listed_packages():
                    missing.setdefault(package, str(path.relative_to(CODE)))
    assert not missing, f"imported but listed in no requirement file: {missing}"
