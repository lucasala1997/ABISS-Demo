"""Token use and cost of the generation (Appendix M, Table "Tokens and time of the generation" and the
cost sentences).

For each generation run: its retained questions and units (a unit is an ambiguous question's pair, counted
once), its input tokens (cached ones in parentheses), output tokens, tokens per retained question, and
GPU-seconds per retained question on two H200 GPUs. Then its cost: the same open models at their API
providers' prices (cached input charged at the full price, because those providers list no cache price),
extrapolations at frontier models' list prices (cached input at the cache-hit price), and its own GPU time.
Every token of every finished launch counts, also those of candidates that a later stage removed. The script
stops when a model of the logs has no provider price.

Each run is given as NAME LOGS QUESTIONS HOURS: its usage log(s), its question file(s) and its wall-clock
hours, several files joined by "+". The hours are the generation stages' wall clock in the launcher's
status file (status.jsonl), from the launch's start to the stage's end; the usage log's first and last
call give a few minutes less.

Usage, from the root of the code:
    python -m analysis.paper.cost.generation_cost --prices analysis/paper/cost/prices_2026-11-15.json \
        --run ABISS-BIRD USAGE/bird_dev_three_models.jsonl QUESTIONS/bird_dev_three_models.json 8.27 \
        --run ABISS-Spider USAGE/spider_test_three_models.jsonl QUESTIONS/spider_test_three_models.json 6.02 \
        --run Both USAGE/bird_dev_three_models.jsonl+USAGE/spider_test_three_models.jsonl \
            QUESTIONS/bird_dev_three_models.json+QUESTIONS/spider_test_three_models.json 14.29 \
        --run "ABISS-BIRD (Qwen3.5 alone)" USAGE/bird_dev_qwen_only.jsonl QUESTIONS/bird_dev_qwen_only.json 6.17
"""
import argparse
import json
from pathlib import Path

from analysis.paper.cost.common import cost, load_prices, model_name, open_model_costs, read_log, totals

GPUS = 2


def questions_and_units(paths: list[str]) -> tuple[int, int]:
    """Retained questions, and units: each ambiguous pair once, every other question once."""
    questions = [q for path in paths for q in json.loads(Path(path).read_text())]
    groups = {q["ambiguity_group_id"] for q in questions if q.get("ambiguity_group_id")}
    singles = sum(1 for q in questions if not q.get("ambiguity_group_id"))
    return len(questions), len(groups) + singles


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prices", required=True)
    parser.add_argument("--run", nargs=4, action="append", required=True, metavar=("NAME", "LOGS", "QUESTIONS", "HOURS"))
    args = parser.parse_args(argv)
    prices = load_prices(args.prices)
    print(f"Prices read on {prices['read_on']} ({prices['unit']}).\n")
    print("| Dataset | Questions (units) | Input (cached) | Output | Per question: input / output | GPU-s per question |")
    print("|---|---|---|---|---|---|")
    costs = []
    for name, logs, question_files, hours in args.run:
        rows, abandoned = [], []
        for path in logs.split("+"):
            log = read_log(path)
            rows += log.finished
            abandoned += log.other
        questions, units = questions_and_units(question_files.split("+"))
        hours = float(hours)
        a = totals(rows)["all"]
        print(f"| {name} | {questions:,} ({units:,}) | {a['input'] / 1e6:.1f}M ({a['cached'] / 1e6:.1f}M) | "
              f"{a['output'] / 1e6:.1f}M | {a['input'] / questions:,.0f} / {a['output'] / questions:,.0f} | "
              f"{GPUS * hours * 3600 / questions:.1f} |")
        costs.append((name, rows, abandoned, questions, units, hours))
    for name, rows, abandoned, questions, units, hours in costs:
        a = totals(rows)["all"]
        print(f"\n## {name}: {questions:,} retained questions ({units:,} units), {hours:.2f} h on {GPUS} H200 GPUs")
        if abandoned:
            b = totals(abandoned)["all"]
            print(f"Abandoned launches, not counted above: input {b['input'] / 1e6:.1f}M (cached {b['cached'] / 1e6:.1f}M), "
                  f"output {b['output'] / 1e6:.1f}M")
        total = 0.0
        for model, value in open_model_costs(totals(rows, model_name), prices).items():
            total += value
            print(f"   same model through API providers, {model}: ${value:,.0f}")
        print(f"   same models through API providers, total ${total:,.0f}, ${total / questions:.3f} per retained "
              f"question, ${total / units:.3f} per unit")
        for model, price in prices["frontier_models"].items():
            value = cost(a, price)
            print(f"   extrapolated at {model} prices: ${value:,.0f}, ${value / questions:.3f} per retained question")
        gpu = prices["gpu_hour"]["H200"]
        low, high = (float(x) for x in gpu["range"].split("-"))
        gpu_hours = GPUS * hours
        print(f"   own GPUs: {gpu_hours:.1f} H200 GPU-hours, ${gpu_hours * gpu['typical']:,.0f} at ${gpu['typical']}/GPU-h "
              f"(${gpu_hours * low:,.0f} to ${gpu_hours * high:,.0f} over the listed range), "
              f"${gpu_hours * gpu['typical'] / questions:.3f} per retained question")


if __name__ == "__main__":
    main()
