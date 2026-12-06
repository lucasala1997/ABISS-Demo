"""Names, inputs, bootstrap draws and small helpers that the scripts of this folder share.

The bootstrap is the paper's (analysis.results.intervals). The unit is the question, with the two meanings of an
ambiguous pair as one unit, and each round draws the units again inside each dataset and subcategory. One random
generator serves the datasets in name order, so the draws equal those behind the intervals of the paper's tables.
Every statistic of every system, mode and part uses the same draws, so every difference is paired. A statistic on the
floor or the oracle part, or on a subset of the questions, uses the draws of its questions. Every statistic of the
analyses is a ratio of two sums over conversations, and ratio_of_sums gives its value in each round.
"""
import argparse
import gzip
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from analysis.results.intervals import ROUNDS, SEED, percentile_interval, stratified_weights, unit_of
from analysis.results.metrics import MODE_LABELS as MODE_LABEL
from analysis.results.metrics import MODES, SUBCATEGORY_ORDER, subcategory_label

# In name order, the order in which the bootstrap draws them
DATASETS = ["bird_dev", "spider_test"]
# Each system's model and its name in the paper, in the order of the paper's tables (the council first)
SYSTEM_NAMES = {
    "Qwen3.5-122B-A10B-FP8": "Qwen3.5",
    "gpt-oss-120b": "GPT-OSS",
    "NVIDIA-Nemotron-3-Super-120B-A12B-FP8": "Nemotron",
    "Qwen3.8-Flash-Next-FP8": "Qwen3.8-Flash",
    "Qwen2.5-Coder-32B-Instruct": "Qwen2.5-Coder-32B",
    "Qwen2.5-32B-Instruct": "Qwen2.5-32B",
    "gemma-3-27b-it": "Gemma-3-27B",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-24B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "claude-haiku-5-5": "Claude Haiku 5.5",
}
# Systems that answer through an API with another protocol (Claude Haiku 5.5)
API_SYSTEMS = {"claude-haiku-5-5"}
# The systems by their names in the paper, in the order of the paper's tables
SYSTEMS = list(SYSTEM_NAMES.values())
# The open systems, those that do not answer through an API, by their names in the paper. They take the place of the
# systems of a table where a statistic needs a public model size (the size groups of size_groups) or a shared sampling
# seed (the bound of repeated_prompts), and in the second rank correlation of interaction.a1_interaction_stats.
OPEN_SYSTEMS = [name for model, name in SYSTEM_NAMES.items() if model not in API_SYSTEMS]
# The council models, which also wrote the questions, and the held-out system of the same size class
COUNCIL = ["Qwen3.5", "GPT-OSS", "Nemotron"]
HELD_OUT = "Qwen3.8-Flash"
# The subcategory labels in the paper's order
SUBCATEGORIES = [subcategory_label(key) for key in SUBCATEGORY_ORDER]


def table_systems(names) -> list[str]:
    """The systems of a table, given the names in the paper of its rows, in the order of the paper's tables: the
    systems over which a script averages and counts."""
    present = set(names)
    return [system for system in SYSTEMS if system in present]


def question_type(category: dict) -> str:
    """'answerable', 'ambiguous' or 'unanswerable', from the flags of a category."""
    if category["answerable"]:
        return "answerable"
    return "ambiguous" if category["solvable"] else "unanswerable"


def subcategory(category: dict) -> str:
    """The label of a category's subcategory, as the paper's tables print it: 'Name / Subname', or 'Name'."""
    return subcategory_label((category["name"], category.get("subname")))


def parse_args(argv: list[str] | None = None, questions_dir: bool = True, tracking: bool = False,
               databases: bool = False, writes: bool = True) -> argparse.Namespace:
    """The command line of the subfolders' scripts (argv, or the program's arguments). A script that writes no file
    (writes=False) needs no output folder. The output folder is created when the script writes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat", required=True,
                        help="folder with conversations.jsonl.gz and questions.json.gz, written by analysis.paper.flatten")
    if questions_dir:
        parser.add_argument("--questions-dir", required=True,
                            help="folder of the generated question files {dataset}_three_models.json")
    parser.add_argument("--output-dir", required=writes,
                        help="folder for the outputs" if writes else "not needed: this script only prints")
    if tracking:
        parser.add_argument("--tracking", required=True, help="folder of the generation's council tracking files")
    if databases:
        parser.add_argument("--bird-databases", required=True, help="BIRD dev databases, one folder per database")
        parser.add_argument("--spider-databases", required=True, help="Spider test databases, one folder per database")
    args = parser.parse_args(argv)
    if writes:
        os.makedirs(args.output_dir, exist_ok=True)
    return args


def read_flat_questions(flat) -> dict:
    """The evaluated questions, keyed 'dataset|qid' (flatten's questions.json.gz)."""
    with gzip.open(os.path.join(flat, "questions.json.gz"), "rt") as handle:
        return json.load(handle)


def read_conversations(flat, part: str | None = None):
    """The conversations of flatten's conversations.jsonl.gz, one dict each, of one part or of every part."""
    with gzip.open(os.path.join(flat, "conversations.jsonl.gz"), "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if part is None or row["part"] == part:
                yield row


def read_question_files(questions_dir) -> dict:
    """The records of the generated question files, keyed 'dataset|question_id'."""
    records = {}
    for dataset in DATASETS:
        with open(os.path.join(questions_dir, f"{dataset}_three_models.json")) as handle:
            for record in json.load(handle):
                records[f"{dataset}|{record['question_id']}"] = record
    return records


def bootstrap_draws(flat, questions_dir) -> tuple[dict, dict]:
    """The paper's bootstrap draws over the evaluated questions.

    Returns (columns, weights): columns[dataset][qid] is the column of the question's unit, and weights[dataset] is the
    (ROUNDS, units) matrix of how often each unit is drawn in each round. The units are sorted, and the strata are the
    subcategories in the order in which the sorted units first meet them, as in analysis.results.intervals. A unit is
    the question with both meanings of a pair together (analysis.results.intervals.unit_of).
    """
    records = read_question_files(questions_dir)
    evaluated = read_flat_questions(flat)
    rng = np.random.default_rng(SEED)
    columns, weights = {}, {}
    for dataset in DATASETS:
        unit_of_question, stratum = {}, {}
        for key in evaluated:
            ds, qid = key.split("|", 1)
            if ds == dataset:
                record = records[key]
                unit_of_question[qid] = unit_of(record)
                stratum.setdefault(unit_of_question[qid], (record["category"]["name"], record["category"].get("subname")))
        units = sorted(stratum)
        column = {name: position for position, name in enumerate(units)}
        members = defaultdict(list)
        for name in units:
            members[stratum[name]].append(column[name])
        weights[dataset] = stratified_weights(list(members.values()), len(units), ROUNDS, rng)
        columns[dataset] = {qid: column[name] for qid, name in unit_of_question.items()}
    return columns, weights


def ratio_of_sums(weights: dict, num: dict, den: dict, scale: float = 1.0) -> tuple:
    """A ratio of two sums and its value in each bootstrap round: (point, draws).

    weights[block] is a (rounds, columns) matrix of how often each column is drawn in each round: a dataset's matrix
    of bootstrap_draws, whose columns are its units, or such a matrix with a column per row of a table, which takes
    the weights of the row's unit. num[block] and den[block] hold the sums of the numerator and the denominator per
    column along their first axis; a second axis holds separate ratios, for example one per system. The blocks of num
    are pooled by adding their sums. point is scale * sum(num) / sum(den), with every column once, and draws is
    scale * sum(W @ num) / sum(W @ den). A zero denominator with a zero numerator gives nan.
    """
    point_num = sum(num[block].sum(0) for block in num)
    point_den = sum(den[block].sum(0) for block in num)
    drawn_num = sum(weights[block] @ num[block] for block in num)
    drawn_den = sum(weights[block] @ den[block] for block in num)
    with np.errstate(invalid="ignore", divide="ignore"):
        return scale * point_num / point_den, scale * drawn_num / drawn_den


def interval(draws) -> tuple[float, float]:
    """The paper's 95% percentile interval of the defined rounds, or (nan, nan) when no round defines the value."""
    bounds = percentile_interval(np.asarray(draws, dtype=float))
    return (bounds[0], bounds[1]) if bounds else (float("nan"), float("nan"))


def spearman(x, y) -> float:
    """Spearman's rank correlation: the Pearson correlation of the ranks, with tied values at their average rank. A
    pair with a missing value is left out."""
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


class Printer:
    """Prints lines and keeps them, so that a script can also write what it printed to a file."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, *parts) -> None:
        line = " ".join(str(part) for part in parts)
        print(line)
        self.lines.append(line)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"
