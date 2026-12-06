"""Reading the usage logs: every batched model call is one "generate" line with its model, pipeline stage,
input tokens (and how many of them vLLM served from its prefix cache), output tokens and elapsed seconds.

A launch is one process (pid). Only launches whose "end" event has the outcome "finished" count; an
abandoned launch, whose work a later launch repeated, is reported apart, so that every count describes the
run that made the result."""
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple


class Log(NamedTuple):
    """One usage log, split by launch."""
    # The generate lines of the finished launches
    finished: list[dict]
    # The generate lines of the other launches
    other: list[dict]
    # Hours from the first to the last line (of any event) of the finished launches
    hours: float


def read_log(path: str | Path) -> Log:
    """The generate lines of a log's finished launches and of its other launches, and the finished launches' hours."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    finished = {row.get("pid") for row in rows if row["event"] == "end" and row.get("outcome") == "finished"}
    generate = [row for row in rows if row["event"] == "generate"]
    times = [datetime.fromisoformat(row["time"]) for row in rows if row.get("pid") in finished]
    return Log(finished=[row for row in generate if row.get("pid") in finished],
               other=[row for row in generate if row.get("pid") not in finished],
               hours=(max(times) - min(times)).total_seconds() / 3600 if times else 0.0)


def totals(rows: list[dict], key=lambda row: "all") -> dict[str, Counter]:
    """Input, cached input and output tokens of the rows, grouped by key(row)."""
    groups: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        group = groups[key(row)]
        group["input"] += row["input_tokens"]
        group["cached"] += row.get("cached_input_tokens") or 0
        group["output"] += row["output_tokens"]
    return groups


def model_name(row: dict) -> str:
    return (row.get("model") or "").rsplit("/", 1)[-1]


def load_prices(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def cost(counts: Counter, price: dict) -> float:
    """Dollars for the tokens of `counts` at a price per million tokens. Cached input is charged at the price's
    "cached" entry when it has one (the frontier models), and at the full input price otherwise (the open models,
    whose providers list no cache price)."""
    if "cached" in price:
        uncached = counts["input"] - counts["cached"]
        return (uncached / 1e6 * price["input"] + counts["cached"] / 1e6 * price["cached"]
                + counts["output"] / 1e6 * price["output"])
    return counts["input"] / 1e6 * price["input"] + counts["output"] / 1e6 * price["output"]


def open_model_costs(by_model: dict[str, Counter], prices: dict) -> dict[str, float]:
    """The cost of each model's tokens at its provider price (`open_models` of the price file), in the price file's
    order. It raises for a model without a price, whose tokens would otherwise cost nothing."""
    missing = sorted(model for model in by_model if model not in prices["open_models"])
    if missing:
        raise ValueError(f"The price file has no provider price for {', '.join(missing)}")
    return {model: cost(by_model[model], price) for model, price in prices["open_models"].items() if model in by_model}
