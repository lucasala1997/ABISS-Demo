"""Token use and cost of evaluating one system on the benchmark (Appendix M, the paragraph on evaluation).

From the usage logs of the main benchmark run (one log per dataset and group of systems): the tokens of ABISS's
own side, the simulated user (stages user_label and user_answer) and the feedback graders (stage
feedback_grading), which the three council models run, divided by the nine evaluated systems; their cost at
the council models' provider prices and extrapolated at frontier models' prices; the tested systems' own
tokens (stages system_classification and system_response), which each system pays at its own price; and
the GPU time per evaluated system, the main part's wall clock on two H200 GPUs divided by the systems. Only
finished launches count (common.py). The evaluated systems are the tested systems of the logs, and the script stops
when they differ from the systems whose models the result files record, or when a council model has no price. The
conversations per system come from the result files.

Usage, from the root of the code:
    python -m analysis.paper.cost.benchmark_cost --prices analysis/paper/cost/prices_2026-11-15.json \
        --logs USAGE/main_*.jsonl --results RESULTS/main_*.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from analysis.paper.cost.common import cost, load_prices, model_name, open_model_costs, read_log, totals

ROLES = {"system_classification": "tested system", "system_response": "tested system",
         "user_label": "simulated user", "user_answer": "simulated user", "feedback_grading": "graders"}
GPUS = 2


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prices", required=True)
    parser.add_argument("--logs", nargs="+", required=True, help="Usage logs of the main benchmark run")
    parser.add_argument("--results", nargs="+", required=True, help="The main benchmark run's result files, one per system and dataset")
    args = parser.parse_args(argv)
    prices = load_prices(args.prices)

    logs = [read_log(path) for path in args.logs]
    rows = [row for log in logs for row in log.finished]
    by_role = totals(rows, lambda row: ROLES.get(row.get("stage"), row.get("stage")))
    by_role_model = totals(rows, lambda row: (ROLES.get(row.get("stage"), row.get("stage")), model_name(row)))
    tested = {model: c for (role, model), c in by_role_model.items() if role == "tested system"}

    # The logs name a model by its folder name, so each result file's system is the folder of its recorded model
    result_systems, conversations = set(), 0
    for path in args.results:
        data = json.loads(Path(path).read_text())
        metadata = data["run_metadata"]
        result_systems.add(Path(metadata["system_models"][metadata["system_index"]]).name)
        conversations += len(data["conversations"])
    if set(tested) != result_systems:
        raise ValueError(f"The usage logs and the result files cover different systems: only in the logs "
                         f"{sorted(set(tested) - result_systems)}, only in the result files "
                         f"{sorted(result_systems - set(tested))}")
    n = len(tested)
    conversations //= n

    council = Counter()
    council_cost = 0.0
    for role in ("simulated user", "graders"):
        council.update(by_role[role])
        role_models = {model: c for (r, model), c in by_role_model.items() if r == role}
        for value in open_model_costs(role_models, prices).values():
            council_cost += value
    print(f"Main benchmark run: {n} evaluated systems, {conversations:,} conversations per system (both datasets, four modes)")
    print(f"ABISS's own side (simulated user and graders), per evaluated system: input {council['input'] / n / 1e6:.1f}M, "
          f"output {council['output'] / n / 1e6:.1f}M; per conversation input {council['input'] / n / conversations:,.0f}, "
          f"output {council['output'] / n / conversations:,.0f}")
    print(f"   at the council models' provider prices: ${council_cost / n:,.1f} per evaluated system")
    for model, price in prices["frontier_models"].items():
        print(f"   extrapolated at {model} prices: ${cost(council, price) / n:,.1f} per evaluated system")
    print("The tested systems' own tokens:")
    for model, c in sorted(tested.items()):
        print(f"   {model:<42} input {c['input'] / 1e6:6.1f}M, output {c['output'] / 1e6:5.1f}M")
    print(f"   range: input {min(c['input'] for c in tested.values()) / 1e6:.0f}M to {max(c['input'] for c in tested.values()) / 1e6:.0f}M, "
          f"output {min(c['output'] for c in tested.values()) / 1e6:.1f}M to {max(c['output'] for c in tested.values()) / 1e6:.1f}M")
    hours = sum(log.hours for log in logs)
    print(f"Wall clock of the main part: {hours:.2f} h on {GPUS} H200 GPUs, {GPUS * hours / n:.1f} GPU-hours per evaluated "
          f"system, its own inference included")


if __name__ == "__main__":
    main()
