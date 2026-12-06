"""What the scripts of the Qwen-only comparison share: the council models, the cells, the loader of a setting's
runs, the comparison of Qwen3.5's change with the other models' changes, and the rule of the fixed test."""
from analysis.results.inputs import Run, load_run
from analysis.results.intervals import percentile_interval

QWEN = "Qwen3.5-122B-A10B-FP8"
OTHERS = ["gpt-oss-120b", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]
# (metric, mode) of each cell of the comparison
CELLS = [("ex", "ground_truth"), ("ex", "predicted"), ("fb", "ground_truth"), ("fb", "predicted")]


def load_setting(paths: list[str], label: str) -> dict[str, Run]:
    """The three council models' BIRD runs of one setting, by model in the order of `paths`, relabelled with the
    dataset `label` so that the bootstrap draws the setting's questions on their own."""
    runs = []
    for path in paths:
        run = load_run(path)
        if run.dataset != "bird_dev":
            raise ValueError(f"{path}: expected a BIRD run, got {run.dataset}")
        run.dataset = label
        runs.append(run)
    if sorted(run.system for run in runs) != sorted([QWEN] + OTHERS):
        raise ValueError(f"expected one run of each council model, got {sorted(run.system for run in runs)}")
    return {run.system: run for run in runs}


def qwen_minus_others(change: dict, drawn: dict) -> dict:
    """Qwen3.5's change minus each other council model's change, with the 95% interval of the drawn differences.
    `change` holds each model's change and `drawn` its change in every bootstrap round."""
    return {other: {"difference": change[QWEN] - change[other], "interval": percentile_interval(drawn[QWEN] - drawn[other])}
            for other in OTHERS}


def holds(comparisons: dict) -> bool:
    """The rule of the fixed test: it holds when every interval of `qwen_minus_others` lies above zero. Any other
    outcome is undecided."""
    return all(c["interval"] is not None and c["interval"][0] > 0 for c in comparisons.values())
