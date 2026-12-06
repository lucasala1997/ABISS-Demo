"""Flatten the benchmark's result files into the two tables that every paper script reads.

Each result file holds the conversations of one system on one dataset. This script writes
one line per conversation (conversations.jsonl.gz) and one record per question
(questions.json.gz), so that the analyses can join conversations with the question's
category, hidden knowledge and reference without reading the large result files again.
The feedback texts are cut to their first 500 characters, because the analyses read only
whether a turn or a conversation gave feedback. Every other text is kept in full.

The three parts of the benchmark are passed separately: the main benchmark, the floor (the system
answers at once) and the oracle (each ambiguous question starts with a completed
clarification).

Usage, from the root of the code:
    python -m analysis.paper.flatten --main RESULT.json ... --floor RESULT.json ... \
        --oracle RESULT.json ... --output-dir OUT
"""
import argparse
import gzip
import json
from pathlib import Path

from analysis.results.inputs import check_output_dir, load_run


def cut(text: str | None) -> str | None:
    """The first 500 characters of a feedback text."""
    return None if text is None else text[:500]


def turn_record(interaction: dict) -> dict:
    """One clarification turn: the system's action, the council's label and the user's reply."""
    response = interaction["system_response"]
    record = response.get("response_record") or {}
    free_answer = record.get("free_answer") or ""
    return {
        "q": response.get("system_question"),
        "sql": response.get("system_sql"),
        "fb": cut(response.get("system_feedback")),
        "label": interaction.get("relevance"),
        "reply": interaction.get("user_response"),
        "status": record.get("status"),
        "forced": bool(record.get("forced_closure")),
        "finish": record.get("finish_reason"),
        # A text test of whether the free answer asked, whatever action the copy step made of it:
        # the answer names "system_question" (also when it states SQL) or ends with "?".
        "free_asks": ("system_question" in free_answer) or free_answer.strip().endswith("?"),
    }


def conversation_record(part: str, dataset: str, system: str, conversation: dict) -> dict:
    question = conversation["question"]
    return {
        "part": part, "dataset": dataset, "system": system, "mode": conversation["category_use"],
        "qid": question["question_id"],
        "solved": conversation.get("solved"), "explained": conversation.get("explained"),
        "ex_status": conversation.get("ex_status"),
        "recognition": conversation.get("recognition"), "classification": conversation.get("classification"),
        "predicted_category": conversation.get("predicted_category"),
        "other_meaning": conversation.get("matches_other_meaning"),
        "hedgeable": conversation.get("hedgeable"), "hedged": conversation.get("hedged"),
        "predicted_sql": conversation.get("predicted_sql"),
        "predicted_feedback": cut(conversation.get("predicted_feedback")),
        "turns": [turn_record(interaction) for interaction in conversation.get("interactions") or []],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for part in ("main", "floor", "oracle"):
        parser.add_argument(f"--{part}", nargs="+", default=[], metavar="RESULT_JSON",
                            help=f"result files of the {part} part")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    inputs = [Path(path) for part in ("main", "floor", "oracle") for path in getattr(args, part)]
    check_output_dir(args.output_dir, ["conversations.jsonl.gz", "questions.json.gz"], inputs)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    questions, rows = {}, 0
    with gzip.open(args.output_dir / "conversations.jsonl.gz", "wt") as out:
        for part in ("main", "floor", "oracle"):
            for path in sorted(getattr(args, part)):
                run = load_run(path)
                for conversation in run.conversations:
                    question = conversation["question"]
                    questions.setdefault(f"{run.dataset}|{question['question_id']}", {
                        "question": question["question"], "evidence": question.get("evidence"),
                        "hidden_knowledge": question.get("hidden_knowledge"), "sql": question.get("sql"),
                        "category": question["category"], "db_id": question["db_id"],
                        "ambiguity_group_id": question.get("ambiguity_group_id")})
                    out.write(json.dumps(conversation_record(part, run.dataset, run.system, conversation),
                                         ensure_ascii=False) + "\n")
                    rows += 1
    with gzip.open(args.output_dir / "questions.json.gz", "wt") as out:
        json.dump(questions, out, ensure_ascii=False)
    print(rows, "conversations,", len(questions), "questions")


if __name__ == "__main__":
    main()
