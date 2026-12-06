"""A stub vllm package, so that models.model_vllm imports on a machine without vLLM.

Nothing is installed when vLLM is installed or already loaded, so the stub never hides the
real package. The stub modules carry a module spec, so importlib.util.find_spec works on them.
"""
import importlib.machinery
import importlib.util
import sys
import types


def install_vllm_stub() -> None:
    """Register empty vllm modules with the few class names that models.model_vllm imports."""
    if "vllm" in sys.modules or importlib.util.find_spec("vllm") is not None:
        return
    modules = {name: types.ModuleType(name) for name in ("vllm", "vllm.sampling_params")}
    for name, module in modules.items():
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    for module_name, class_names in (("vllm", ("LLM", "SamplingParams")),
                                     ("vllm.sampling_params", ("SamplingParams", "StructuredOutputsParams"))):
        for class_name in class_names:
            setattr(modules[module_name], class_name,
                    type(class_name, (), {"__init__": lambda self, *args, **kwargs: None}))
    sys.modules.update(modules)
