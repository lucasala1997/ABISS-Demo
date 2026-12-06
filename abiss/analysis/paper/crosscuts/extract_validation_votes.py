"""Extract, for each evaluated question, the council's votes in the validation stages that
select on a council model's own ability to answer: evidence necessity (Stage 5),
information sufficiency (Stage 6) and unsolvability verification (Stage 7).

Source: the generation's council tracking files. Output: validation_votes.json in the output folder,
keyed "dataset|qid", which writer_selection reads.
"""

import json
import os

from ..common import DATASETS, SYSTEM_NAMES, parse_args, read_flat_questions


def short(path):
    return SYSTEM_NAMES[os.path.basename(path)]


def validation_votes(flat, tracking) -> dict:
    """The votes of Stages 5, 6 and 7 on each evaluated question, keyed "dataset|qid"."""
    questions = read_flat_questions(flat)
    result = {}
    for ds in DATASETS:
        evaluated = {k.split("|")[1] for k in questions if k.startswith(ds + "|")}
        track = json.load(open(f"{tracking}/{ds}_three_models_council_tracking.json"))
        stages = {s["stage_name"]: s for s in track["stages"]}
        for name in ["evidence_necessity", "information_sufficiency"]:
            for qv in stages[name]["question_votes"]:
                qid = qv["question_id"]
                if qid not in evaluated:
                    continue
                rec = result.setdefault(f"{ds}|{qid}", {})
                rec[name] = {short(v["model_name"]): {"vote": v["vote"], "wrote": v["wrote_question"]} for v in qv["votes"]}
                rec[name + "_kept"] = qv["aggregate_result"]
        for name in ["unsolvability_verification"]:
            for qv in stages[name]["question_votes"]:
                qid = qv["question_id"]
                if qid not in evaluated:
                    continue
                rec = result.setdefault(f"{ds}|{qid}", {})
                rec[name] = {short(v["model_name"]): {"vote": v["vote"], "wrote": v["wrote_question"]} for v in qv["votes"]}
                rec[name + "_kept"] = qv["aggregate_result"]
            for aj in stages[name]["attempt_judgments"]:
                qid = aj["question_id"]
                if qid not in evaluated:
                    continue
                rec = result.setdefault(f"{ds}|{qid}", {})
                votes = [jv.get("vote") for jv in aj["judge_votes"]]
                rec.setdefault("unsolvability_attempts", []).append({
                    "model": short(aj["attempt_model"]),
                    "judge_votes": votes,
                    "accepted": aj.get("accepted", aj.get("aggregate_result")),
                    "keys": sorted(aj.keys()),
                })
        del track
    return result


def main(argv=None):
    args = parse_args(argv, tracking=True)
    result = validation_votes(args.flat, args.tracking)
    with open(os.path.join(args.output_dir, "validation_votes.json"), "w") as fh:
        json.dump(result, fh, indent=0)
    print(len(result), "questions with votes")


if __name__ == "__main__":
    main()
