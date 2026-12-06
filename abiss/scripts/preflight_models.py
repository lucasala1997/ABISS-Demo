"""Check, on a CPU and before any engine starts, that a council of models can run (python scripts/preflight_models.py).

A model that ABISS does not know stops a run only once the job has started, and a model whose reasoning markers do not
fit the adapter runs without closing its reasoning, which is visible only in its answers. This script checks each model
of a council in the folder that the runs read (models_dir of the machine file) without loading any weights on a GPU:

1. the folder holds config.json and the weights, and the sum of the weights;
2. vLLM's registry knows the model's architecture (the installed vLLM, which the runs use);
3. utils/model_configs.py has the model's engine entry (MODEL_ENGINE_SETTINGS), as every run requires;
4. the sampling values come from the run's sampling file or from the model's generation_config.json;
5. the tokenizer loads, the chat template renders a user message, and the reasoning markers that the adapter reads
   (models/model_vllm.read_reasoning_markers): an override, a pair of single tokens, or none;
6. with --tensor-parallel and --shares, that the weights of every model fit on each GPU inside its share, and that the
   shares together leave room on the GPUs (the models stay awake together, so their shares add up).

Example, the light council of the demonstration's booth on two GPUs:

    python scripts/preflight_models.py --models_dir ~/abiss-live/models \\
        --models gemma-4-26B-A4B-it Qwen3.6-35B-A3B-FP8 Inkling-2-Mini \\
        --sampling configs/sampling_light.json --tensor-parallel 2 \\
        --shares '{"gemma-4-26B-A4B-it": 0.30, "Qwen3.6-35B-A3B-FP8": 0.26, "Inkling-2-Mini": 0.22}'

It exits with 1 when a check fails, and prints one line per check.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.model_configs import MODEL_ENGINE_SETTINGS, load_sampling_overrides, read_generation_config  # noqa: E402

# The share of a GPU that the engines of one machine may take together: vLLM and CUDA keep the rest
MAX_TOTAL_SHARE = 0.95
# The KV cache needs room beyond the weights in each model's share: at least this fraction of the share
MIN_KV_FRACTION = 0.2


def weights_gib(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.glob("*.safetensors")) / 2**30


def gpu_memory_gib() -> list[float]:
    """Total memory of each GPU, from nvidia-smi (no CUDA context, so no GPU memory is taken)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [int(x) / 1024 for x in out.split()]


def check_model(folder: Path, sampling: dict, report: list[tuple[str, str, bool, str]]) -> float:
    name = folder.name

    def add(check: str, ok: bool, detail: str) -> None:
        report.append((name, check, ok, detail))

    config_path = folder / "config.json"
    if not config_path.is_file():
        add("files", False, f"{config_path} is missing: download the weights first")
        return 0.0
    size = weights_gib(folder)
    add("files", size > 0, f"{size:.1f} GiB of safetensors")
    config = json.loads(config_path.read_text())
    architectures = config.get("architectures") or []
    try:
        from vllm.model_executor.models import registry
        known = set(getattr(registry, "_VLLM_MODELS", {})) or set(registry.ModelRegistry.get_supported_archs())
        add("vLLM architecture", any(a in known for a in architectures),
            f"{architectures} {'supported' if any(a in known for a in architectures) else 'NOT in the installed vLLM'}")
    except ImportError:
        add("vLLM architecture", False, "vLLM is not installed in this Python (run it in the runs' environment)")
    add("engine entry", name in MODEL_ENGINE_SETTINGS,
        "MODEL_ENGINE_SETTINGS has it" if name in MODEL_ENGINE_SETTINGS else "add it to utils/model_configs.py")
    generation = read_generation_config(str(folder))
    add("sampling", name in sampling or generation is not None,
        "entry in the sampling file" if name in sampling else
        ("generation_config.json" if generation is not None else "no entry and no generation_config.json"))
    try:
        from transformers import AutoTokenizer
        from models.model_vllm import read_reasoning_markers
        tokenizer = AutoTokenizer.from_pretrained(str(folder))
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": "Hello"}], tokenize=False,
                                                 add_generation_prompt=True)
        add("chat template", bool(rendered), f"renders {len(rendered)} characters")
        markers = read_reasoning_markers(tokenizer, str(folder))
        add("reasoning markers", True,
            "none: the model's reasoning is not closed by the adapter" if markers is None else
            ("override (answer header)" if markers.open_id is None else f"single tokens {markers.open_id} / "
             f"{markers.answer_header}"))
    except Exception as exc:  # noqa: BLE001 - every failure of the tokenizer is a failed check, with its message
        add("tokenizer", False, f"{type(exc).__name__}: {exc}")
    return size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models_dir", required=True, type=Path)
    parser.add_argument("--models", required=True, nargs="+", help="folder names in models_dir")
    parser.add_argument("--sampling", type=Path, help="the run's sampling overrides file")
    parser.add_argument("--tensor-parallel", type=int, default=2)
    parser.add_argument("--shares", type=json.loads, default=None,
                        help="JSON object: the gpu_memory_utilization of each model, all awake together")
    args = parser.parse_args()

    sampling = load_sampling_overrides(str(args.sampling)) if args.sampling else {}
    report: list[tuple[str, str, bool, str]] = []
    sizes = {m: check_model(args.models_dir.expanduser() / m, sampling, report) for m in args.models}

    if args.shares is not None:
        gpus = gpu_memory_gib()
        gpu = min(gpus) if gpus else 139.8
        total = sum(args.shares.get(m, 0.0) for m in args.models)
        report.append(("council", "shares", total <= MAX_TOTAL_SHARE,
                       f"{total:.2f} of each GPU together (at most {MAX_TOTAL_SHARE})"))
        for m in args.models:
            share = args.shares.get(m)
            if share is None:
                report.append((m, "memory", False, "no share given"))
                continue
            per_gpu = sizes[m] / args.tensor_parallel
            room = share * gpu
            report.append((m, "memory", 0 < per_gpu <= room * (1 - MIN_KV_FRACTION),
                           f"{per_gpu:.1f} GiB of weights per GPU in a share of {room:.1f} GiB "
                           f"(tensor parallel {args.tensor_parallel}, GPU of {gpu:.1f} GiB)"))

    failed = 0
    for model, check, ok, detail in report:
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {model:40s} {check:18s} {detail}")
    print(f"\n{'All checks passed' if not failed else f'{failed} check(s) failed'}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
