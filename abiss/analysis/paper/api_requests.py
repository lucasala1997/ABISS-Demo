"""Requests, refusals, answers without reasoning, tokens and cost of a system that answers through an API, from its
result files (Appendix E, the paragraph on Claude Haiku 5.5, and Appendix M, the paragraph on evaluation).

A result file keeps the record of every answer of the tested system: the classification of each question, which
the four modes' conversations of a part share, and each response. A record carries the request's trace id, its
finish reason and its token counts. A request is one trace id. A request is refused when its finish reason is
"refusal", and its answer has no reasoning when it records no reasoning tokens (zero, or none at all, as for a
refused request). The cost uses the input, cached-input and output prices that the price file lists for the model.

The script counts one request per record, as an API system answers each step in one request. A record with tokens
of a copy step (the second request that the open systems' answers need) stops the script.

Usage, from the root of the code:
    python -m analysis.paper.api_requests --main RESULTS/main_*_sys_MODEL.json --floor RESULTS/floor_*_sys_MODEL.json \
        --oracle RESULTS/oracle_*_sys_MODEL.json --prices analysis/paper/cost/prices_2026-11-15.json \
        --price-model "Claude Haiku 5.5"
"""
import argparse
import json
from collections import Counter

PARTS = ("main", "floor", "oracle")


def requests(path: str) -> tuple[str, dict]:
    """The dataset of a result file and its requests, keyed by trace id, as (kind, record) with kind
    "classification" or "response"."""
    run = json.load(open(path))
    found = {}
    for conversation in run["conversations"]:
        records = [("classification", conversation.get("classification_record"))]
        records += [("response", interaction["system_response"].get("response_record"))
                    for interaction in conversation["interactions"]]
        for kind, record in records:
            if record is None:  # the oracle's given clarification, or a turn that no request answered
                continue
            if record["tokens"].get("copy_input_tokens") or record["tokens"].get("copy_output_tokens"):
                raise SystemExit(f"{path}: a record has tokens of a copy step; this script counts one request "
                                 "per record")
            found[record["trace_id"]] = (kind, record)
    return run["dataset_name"], found


def counts(found: dict) -> Counter:
    c = Counter()
    for kind, record in found.values():
        tokens = record["tokens"]
        c["requests"] += 1
        refused = record.get("finish_reason") == "refusal"
        c["refused"] += refused
        c[f"refused {kind}"] += refused
        c["no_reasoning"] += not tokens.get("free_reasoning_tokens")
        c["zero_reasoning"] += tokens.get("free_reasoning_tokens") == 0
        c["input"] += tokens.get("free_input_tokens") or 0
        c["cached"] += tokens.get("free_cached_input_tokens") or 0
        c["output"] += tokens.get("free_output_tokens") or 0
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for part in PARTS:
        parser.add_argument(f"--{part}", nargs="*", default=[], help=f"result files of the {part} part")
    parser.add_argument("--prices", required=True,
                        help="price file, for example analysis/paper/cost/prices_2026-11-15.json")
    parser.add_argument("--price-model", required=True, help="the model's name among the price file's frontier models")
    args = parser.parse_args()
    price = json.load(open(args.prices))["frontier_models"][args.price_model]

    def cost(c: Counter) -> float:
        return ((c["input"] - c["cached"]) * price["input"] + c["cached"] * price["cached"]
                + c["output"] * price["output"]) / 1e6

    def line(label: str, c: Counter) -> None:
        print(f"{label:22s} {c['requests']:6,} requests, {c['refused']} refused ({c['refused classification']} "
              f"classification, {c['refused response']} response); no reasoning tokens "
              f"{c['no_reasoning']:4,} ({100 * c['no_reasoning'] / c['requests']:.1f}%; zero reasoning tokens only "
              f"{100 * c['zero_reasoning'] / c['requests']:.1f}%); input {c['input'] / 1e6:.1f}M (cached "
              f"{c['cached'] / 1e6:.1f}M), output {c['output'] / 1e6:.2f}M; ${cost(c):.2f}")

    total = Counter()
    for part in PARTS:
        part_total = Counter()
        for path in getattr(args, part):
            dataset, found = requests(path)
            c = counts(found)
            line(f"{part} {dataset}", c)
            part_total += c
        if getattr(args, part):
            line(f"{part}, all datasets", part_total)
            total += part_total
    line("all parts", total)
    print(f"Prices of {args.price_model} per million tokens: input ${price['input']}, cached input ${price['cached']}, "
          f"output ${price['output']}")


if __name__ == "__main__":
    main()
