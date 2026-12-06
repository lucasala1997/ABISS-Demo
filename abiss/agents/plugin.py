"""Tested systems from outside the code base: the --system_class option of do_interaction.py.

A plug-in system is a subclass of agents.system.System that do_interaction.py loads from
"module:Class" (an importable module) or "path/to/file.py:Class". The benchmark builds one
instance per --system_models entry with the keyword arguments of the built-in SystemLLM:

    Class(agent_name=..., model=..., db=..., categories=..., max_steps=...)

agent_name is the system's name: its --system_names entry, or its model's folder name. The
council flags its votes on the system by the entry's model, never by this name. model is the
entry's model, built with the run's backend, budget and sampling values, or None when the
class sets uses_model = False; then no model is built, and the entry only names the model
that the council's flags compare with.
Like every tested system, the instance sees each question and conversation only through the
gold-free views of agents/question_view.py, which the benchmark builds. The guide is
docs/guides/ADD_SYSTEM.md, and examples/single_turn_system.py is an example class.
"""
from hashlib import sha256
import importlib
import importlib.util
import inspect
import os
import sys
from typing import Any

from agents.system import System
from agents.system_llm import SystemLLM
from categories.category import Category


def load_system_class(spec: str) -> type[System]:
    """Load a plug-in system class from "module:Class" or "path/to/file.py:Class".

    Raises:
        ValueError: If the spec has no class part, the module or the class cannot be found,
            or the class is not a concrete subclass of agents.system.System.
    """
    module_part, separator, class_name = spec.rpartition(":")
    if not separator or not module_part or not class_name:
        raise ValueError(f"--system_class must be 'module:Class' or 'path/to/file.py:Class', got '{spec}'.")
    if module_part.endswith(".py") or os.sep in module_part or "/" in module_part:
        path = os.path.abspath(module_part)
        if not os.path.isfile(path):
            raise ValueError(f"--system_class: no file {path}.")
        module_name = f"abiss_plugin_{os.path.splitext(os.path.basename(path))[0]}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ValueError(f"--system_class: {path} is not a Python file; give path/to/my_system.py:{class_name}.")
        module = importlib.util.module_from_spec(module_spec)
        # Registered before it runs, so that dataclasses and pickling inside the module work
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(module_part)
        except ModuleNotFoundError as e:
            raise ValueError(f"--system_class: cannot import module '{module_part}' ({e}). Give an importable "
                             f"module or a file path such as path/to/my_system.py:{class_name}.") from e
    system_class = getattr(module, class_name, None)
    if not isinstance(system_class, type) or not issubclass(system_class, System):
        raise ValueError(f"--system_class: '{class_name}' in '{module_part}' is not a subclass of agents.system.System.")
    if inspect.isabstract(system_class):
        raise ValueError(f"--system_class: '{class_name}' is abstract; it must implement get_system_response.")
    return system_class


def uses_model(system_class: type[System] | None) -> bool:
    """Whether the benchmark builds a model for each system: always for SystemLLM (None), else by the class's uses_model."""
    return system_class is None or system_class.uses_model


def system_class_record(spec: str, system_class: type[System]) -> dict[str, Any]:
    """The run-metadata record of a plug-in class: its spec and the SHA-256 of the file that defines it.

    The hash identifies the plug-in's code, which the run's git record does not cover when
    the file lies outside the repository. A resume compares the spec and records the hash.
    """
    source = inspect.getsourcefile(system_class)
    if source is None:
        return {"spec": spec, "module_sha256": None}
    with open(source, "rb") as f:
        return {"spec": spec, "module_sha256": sha256(f.read()).hexdigest()}


def make_tested_system(system_class: type[System] | None, agent_name: str, model: Any, db: Any,
                       categories: list[Category], max_steps: int) -> System:
    """Build one tested system: the built-in SystemLLM without a plug-in class, else an instance of the plug-in class."""
    if system_class is None:
        return SystemLLM(agent_name, model=model, db=db, categories=categories, max_steps=max_steps)
    arguments = dict(agent_name=agent_name, model=model, db=db, categories=categories, max_steps=max_steps)
    try:
        inspect.signature(system_class).bind(**arguments)
    except TypeError as error:
        raise ValueError(f"--system_class: {system_class.__name__} must accept the keyword arguments "
                         f"{', '.join(arguments)} ({error}).") from None
    # System.__init__ takes three of these arguments, and a plug-in class takes all five.
    # The bind check above enforces the five at run time.
    return system_class(**arguments)  # type: ignore[call-arg]
