"""What each council member changes in Stages 3 to 10 of the validation (Appendix B, the table of council
disagreement and the paragraphs "What each council member changes." and "The writer's own votes.").

The council of the validation pipeline has three members, and the member that wrote a question does not count
on it: two members decide each question. A unit is what a stage judges at once: an ambiguous question counts once
(both interpretations together) at Stages 3, 9 and 10, each interpretation counts at Stages 4 and 6, and each
question counts at Stages 5, 7 and 8, which check no ambiguous question. The council's decision is the one that
the tracking file records, and the script checks that it follows from the counted votes by the stage's rule.

A member M deciding alone keeps a unit when it votes to keep it (Stages 3, 4, 8, 10), when its SQL without the
evidence misses the reference result (Stage 5), when its SQL reaches the reference result (Stage 6), when the
counted judges do not accept its own attempt at the unanswerable question (Stage 7), and when its confirmed vote
names the question's own category against every competitor (Stage 9). At Stage 9, questions without a
competitor have no votes and pass; they count as units but not in the members' columns.

The script prints, both datasets together:
1. per stage: the units, the council's removals, and the decisions that differ from the stage's rule over all
   three votes (the writer's included; at Stage 7, an attempt counts as an answer when a majority of all three
   judges accept it); for each member M on the units that M did not write, the share of the council's removals
   that M alone would have kept (at Stage 6, the share of the council's keeps that M alone would have removed)
   and the divergence, the share of M's units on which M alone decides otherwise; and how many removals (keeps
   at Stage 6) rest on one counted member, because the two counted members decide differently;
2. per stage and writer W: W's keep rate on its own units, from its recorded but uncounted outcome, and the gap
   to each other member N on the same units (W's keep rate minus N's, in points), with a 95% interval from a
   paired bootstrap, or the exact two-sided McNemar p where fewer than 30 units are discordant;
3. the adjusted gap: the gap minus W's and N's difference on the units of the third member, where both are
   counted, with a 95% bootstrap interval;
4. the ranges and counts that the paper's text gives, over the stages that it groups.

The bootstrap draws W's units again 10,000 times with replacement inside each subcategory, the two
interpretations of an ambiguous question together, as the paper's bootstrap does (analysis.results.intervals).
Each cell draws with its own generator, numpy.random.default_rng([seed, stage index, dataset index, writer
index]) with stage index 0 to 7 for Stages 3 to 10, BIRD 0 and Spider 1, and the writers in the order of
MEMBERS; the units of both datasets are drawn inside their own dataset. The adjusted gap draws all units of a
stage at once, one generator per dataset, default_rng([seed, 100 + stage index, dataset index]), so that its two
terms move together.

The tracking files record each vote and the writer of each question (the vote marked wrote_question), but not the
question's category and subcategory, which the bootstrap needs as its stratum, nor its ambiguity group. The script
therefore also reads the table of the questions that the council voted on, which ships next to each tracking file
and gives each question's writer, category, subcategory and ambiguity group, as the generation's checkpoint after
duplicate removal records them.

Usage, from the root of the code:
    python -m analysis.paper.council_disagreement --tracking TRACKING_DIR --categories CATEGORIES_DIR \
        --output council_disagreement.json
TRACKING_DIR holds the generation's council tracking files {dataset}_three_models_council_tracking.json, and
CATEGORIES_DIR the tables {dataset}_three_models_validation_categories.json; in the released data both are the
same folder.
"""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from analysis.paper.common import DATASETS, SYSTEM_NAMES
from analysis.results.intervals import ROUNDS, SEED, percentile_interval, stratified_weights

# The council members in the order of the table's columns; the position is also the writer index of the bootstrap
MEMBERS = ["GPT-OSS", "Qwen3.5", "Nemotron"]
# (stage, its name in the tracking files, its unit, its name in the table)
STAGES = [
    (3, "category_conformance", "pair", "Category conformance"),
    (4, "gt_satisfaction", "interpretation", "Ground truth satisfaction"),
    (5, "evidence_necessity", "question", "Evidence necessity"),
    (6, "information_sufficiency", "interpretation", "Information sufficiency"),
    (7, "unsolvability_verification", "question", "Unsolvability verification"),
    (8, "feedback_quality_check", "question", "Feedback quality"),
    (9, "category_consistency", "pair", "Category consistency"),
    (10, "style_conformance", "pair", "Style conformance"),
]
# Fewer discordant units than this: the exact McNemar test replaces the bootstrap interval
MCNEMAR_BELOW = 30
# The stages that the text of the paper groups for its ranges
TEXT_GROUPS = {"divergence": [[3, 7, 8, 9, 10], [4], [5, 6]], "own keep rate": [[3, 4, 8, 9, 10]],
               "gap": [[3, 7, 8, 9, 10], [4], [5], [6]], "adjusted gap": [[4], [6], [3, 7, 8, 9, 10], [5]]}


def member(model_path: str) -> str:
    return SYSTEM_NAMES[os.path.basename(model_path)]


def majority(votes: list) -> bool:
    """More Yes than No; a tie rejects."""
    yes = sum(1 for vote in votes if vote)
    return yes > len(votes) - yes


def stage_keeps(stage: int, votes: list[dict]) -> bool:
    """The stage's decision over the given votes (True keeps the unit), as the stage's code takes it."""
    if stage == 5:  # one SQL that reaches the reference result without the evidence removes the question
        return not any(v["vote"] is True for v in votes)
    if stage == 6:  # one SQL that reaches the reference result with the withheld information keeps it
        return any(v["vote"] is True for v in votes)
    if stage == 7:  # one attempt that the judges accept as an answer removes the question
        return not any(v["vote"] for v in votes)
    if stage == 9:  # the own category (vote 0) must win a strict majority against every competitor
        by_competitor = defaultdict(list)
        for v in votes:
            by_competitor[v["competitor"]].append(v["vote"] == 0)
        return all(majority(own) for own in by_competitor.values())
    return majority([v["vote"] for v in votes])


def alone_keeps(stage: int, votes: list[dict]) -> bool:
    """Whether a member deciding alone keeps the unit, from its own votes on it (one per competitor at Stage 9)."""
    if stage == 9:
        return all(v["vote"] == 0 for v in votes)
    (vote,) = [v["vote"] for v in votes]
    if stage == 5:
        return vote is not True
    if stage == 7:
        return vote is False
    return vote is True


def read_units(tracking_path: str, categories_path: str) -> dict[int, list[dict]]:
    """The units of Stages 3 to 10 of one dataset, each with its votes, the council's decision and, for a unit with
    votes, every member's decision alone and the decision over every vote."""
    questions = {q["question_id"]: q for q in json.load(open(categories_path))["questions"]}
    stages = {s["stage_name"]: s for s in json.load(open(tracking_path))["stages"]}
    units = {}
    for stage, name, unit_kind, _ in STAGES:
        attempts = defaultdict(list)  # Stage 7: the judges' votes on each attempt at a question
        for judgment in stages[name]["attempt_judgments"]:
            attempts[judgment["question_id"]].append([v["vote"] for v in judgment["judge_votes"]])
        by_key = {}
        for record in stages[name]["question_votes"]:
            qid = record["question_id"]
            question = questions[qid]
            group = question.get("ambiguity_group_id")
            key = group if unit_kind == "pair" and group else qid
            votes = [{"member": member(v["model_name"]), "vote": v["vote"], "wrote": v["wrote_question"],
                      "competitor": v["competitor"]} for v in record["votes"]]
            if key in by_key:  # the other interpretation of a pair carries the same votes and decision
                assert by_key[key]["votes"] == votes and by_key[key]["kept"] == record["aggregate_result"], key
                continue
            by_key[key] = {"votes": votes, "kept": record["aggregate_result"], "category": question["category"],
                           "writer": SYSTEM_NAMES[question["generator_model"]], "cluster": group or qid,
                           "stratum": (question["category"], question["subcategory"] or ""), "attempts": attempts[qid]}
        for unit in by_key.values():
            if unit["votes"]:
                judge(stage, unit)
            else:  # a question without a competitor at Stage 9
                assert stage == 9 and unit["kept"], unit
        units[stage] = list(by_key.values())
    return units


def judge(stage: int, unit: dict) -> None:
    """Checks the votes of a unit and adds each member's decision alone and the decision over every vote."""
    votes = unit["votes"]
    judgments = defaultdict(list)  # one judgment per competitor at Stage 9, one otherwise
    for v in votes:
        judgments[v["competitor"] if stage == 9 else None].append(v)
    for judgment in judgments.values():
        assert sorted(v["member"] for v in judgment) == sorted(MEMBERS), unit
        assert [v["member"] for v in judgment if v["wrote"]] == [unit["writer"]], unit
    assert stage_keeps(stage, [v for v in votes if not v["wrote"]]) == unit["kept"], unit
    unit["alone"] = {m: alone_keeps(stage, [v for v in votes if v["member"] == m]) for m in MEMBERS}
    if stage == 7:
        unit["every"] = not any(majority(judges) for judges in unit["attempts"])
    else:
        unit["every"] = stage_keeps(stage, votes)


def draws(units: list[dict], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap draws over the units: (ROUNDS, clusters) weights and the cluster column of each unit. A cluster is
    an ambiguous question's pair or a single question; the strata are the subcategories, in sorted order, and the
    clusters of a stratum are drawn in sorted order."""
    strata = defaultdict(set)
    for unit in units:
        strata[unit["stratum"]].add(unit["cluster"])
    order = [cluster for stratum in sorted(strata) for cluster in sorted(strata[stratum])]
    members, start = [], 0
    for stratum in sorted(strata):
        members.append(list(range(start, start + len(strata[stratum]))))
        start += len(strata[stratum])
    column = {cluster: position for position, cluster in enumerate(order)}
    weights = stratified_weights(members, len(order), ROUNDS, rng)
    return weights, np.array([column[unit["cluster"]] for unit in units], dtype=int)


def drawn_keeps(by_dataset: dict[str, list[dict]], seed_of) -> tuple[dict, dict]:
    """Per bootstrap round, over the given units of both datasets: how many units each writer X wrote (count[X])
    and how many of them each member M alone keeps (keeps[X][M]), each unit counted as often as its cluster is
    drawn. Each dataset is drawn with its own generator, default_rng(seed_of(dataset index))."""
    count = {x: np.zeros(ROUNDS) for x in MEMBERS}
    keeps = {x: {m: np.zeros(ROUNDS) for m in MEMBERS} for x in MEMBERS}
    for d, ds in enumerate(DATASETS):
        units = by_dataset[ds]
        weights, columns = draws(units, np.random.default_rng(seed_of(d)))
        for x in MEMBERS:
            wrote = np.array([u["writer"] == x for u in units], dtype=float)
            count[x] += weights @ np.bincount(columns, weights=wrote, minlength=weights.shape[1])
            for m in MEMBERS:
                kept = wrote * np.array([u["alone"][m] for u in units], dtype=float)
                keeps[x][m] += weights @ np.bincount(columns, weights=kept, minlength=weights.shape[1])
    return count, keeps


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p: a binomial test with p = 1/2 on the b + c discordant units."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}"


def signed(x: float) -> str:
    return f"{100 * x:+.1f}"


def p_text(p: float) -> str:
    return f"p={p:.2f}" if p >= 0.01 else (f"p={p:.3f}" if p >= 0.001 else "p<0.001")


def stage_numbers(s_idx: int, stage: int, reached: dict[str, list[dict]]) -> dict:
    """Every number of one stage, both datasets together, from the units that reached it in each dataset."""
    units = [u for ds in DATASETS for u in reached[ds]]
    by_dataset = {ds: [u for u in reached[ds] if u["votes"]] for ds in DATASETS}
    voted = [u for ds in DATASETS for u in by_dataset[ds]]
    decided_kind = stage == 6  # the council's keeps at Stage 6, its removals elsewhere
    out = {"units": len(units), "removed": sum(not u["kept"] for u in units),
           "without_votes": {"units": len(units) - len(voted),
                             "categories": sorted({u["category"] for u in units if not u["votes"]})},
           "changed": sum(u["every"] != u["kept"] for u in voted),
           "removed_but_every_vote_keeps": sum(u["every"] and not u["kept"] for u in voted),
           "kept_but_every_vote_removes": sum(u["kept"] and not u["every"] for u in voted),
           "decided": sum(u["kept"] == decided_kind for u in voted),
           "one_counted_member": sum(len({u["alone"][m] for m in MEMBERS if m != u["writer"]}) == 2 for u in voted),
           "members": {}, "writers": {}}
    for m in MEMBERS:
        mine = [u for u in voted if u["writer"] != m]
        decided = [u for u in mine if u["kept"] == decided_kind]
        out["members"][m] = {"units": len(mine), "decided": len(decided),
                             "overturned": sum(u["alone"][m] != u["kept"] for u in decided),
                             "divergent": sum(u["alone"][m] != u["kept"] for u in mine)}

    # The adjusted gap draws all units of the stage at once
    all_count, all_keeps = drawn_keeps(by_dataset, lambda d: [SEED, 100 + s_idx, d])
    for w_idx, w in enumerate(MEMBERS):
        own = [u for u in voted if u["writer"] == w]
        own_count, own_keeps = drawn_keeps({ds: [u for u in by_dataset[ds] if u["writer"] == w] for ds in DATASETS},
                                           lambda d: [SEED, s_idx, d, w_idx])
        row = {"units": len(own), "own_keeps": sum(u["alone"][w] for u in own), "against": {}}
        for n in MEMBERS:
            if n == w:
                continue
            third = next(m for m in MEMBERS if m not in (w, n))
            on_third = [u for u in voted if u["writer"] == third]
            b = sum(u["alone"][w] and not u["alone"][n] for u in own)
            c = sum(u["alone"][n] and not u["alone"][w] for u in own)
            gap = row["own_keeps"] / len(own) - sum(u["alone"][n] for u in own) / len(own)
            baseline = (sum(u["alone"][w] for u in on_third) - sum(u["alone"][n] for u in on_third)) / len(on_third)
            gap_drawn = (all_keeps[w][w] - all_keeps[w][n]) / all_count[w]
            baseline_drawn = (all_keeps[third][w] - all_keeps[third][n]) / all_count[third]
            row["against"][n] = {
                "gap": gap, "discordant": [b, c],
                "interval": percentile_interval((own_keeps[w][w] - own_keeps[w][n]) / own_count[w]),
                "mcnemar_p": mcnemar(b, c), "shown": "mcnemar" if b + c < MCNEMAR_BELOW else "interval",
                "baseline": baseline, "adjusted": gap - baseline,
                "adjusted_interval": percentile_interval(gap_drawn - baseline_drawn)}
        out["writers"][w] = row
    return out


def span(values: list[float]) -> str:
    return f"{signed(min(values))} to {signed(max(values))}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tracking", required=True, help="folder of the generation's council tracking files")
    parser.add_argument("--categories", required=True,
                        help="folder of the tables of the questions that the council voted on")
    parser.add_argument("--output", required=True, help="JSON file for the numbers")
    args = parser.parse_args()

    units = {}
    for ds in DATASETS:
        units[ds] = read_units(os.path.join(args.tracking, f"{ds}_three_models_council_tracking.json"),
                               os.path.join(args.categories, f"{ds}_three_models_validation_categories.json"))
    result = {stage: stage_numbers(s_idx, stage, {ds: units[ds][stage] for ds in DATASETS})
              for s_idx, (stage, _, _, _) in enumerate(STAGES)}
    with open(args.output, "w") as fh:
        json.dump(result, fh, indent=1)

    print("Each member alone against the council, both datasets. Removals kept: the share of the council's removals "
          "that the member alone would have kept (at Stage 6, of its keeps that the member alone would have removed)")
    names = " ".join(f"{m:>8s}" for m in MEMBERS)
    print(f"{'':31s} {'units':>6s} {'removed':>8s} {'changed':>8s} | removals kept: {names} | divergence: {names}")
    for stage, _, _, label in STAGES:
        r = result[stage]["members"]
        kept = " ".join(f"{pct(r[m]['overturned'], r[m]['decided']):>8s}" for m in MEMBERS)
        divergence = " ".join(f"{pct(r[m]['divergent'], r[m]['units']):>8s}" for m in MEMBERS)
        r = result[stage]
        print(f"{stage:>2d} {label:28s} {r['units']:>6,d} {r['removed']:>8,d} {r['changed']:>8,d} | {'':15s}{kept}"
              f" | {'':12s}{divergence}")
    without = result[9]["without_votes"]
    print(f"Stage 9: {without['units']} units have no competitor and pass without votes "
          f"(category: {', '.join(without['categories'])})")

    print("\nThe writer's own votes, both datasets: own keep rate, then the gap to each other member in points")
    for stage, _, _, _ in STAGES:
        cells = []
        for w in MEMBERS:
            row = result[stage]["writers"][w]
            for n, a in row["against"].items():
                shown = p_text(a["mcnemar_p"]) if a["shown"] == "mcnemar" else \
                    f"[{signed(a['interval'][0])}, {signed(a['interval'][1])}]"
                cells.append(f"{n} {signed(a['gap'])} {shown}")
            print(f"{stage:>2d} writer {w:8s} own {pct(row['own_keeps'], row['units']):>5s} (n {row['units']:,d})  "
                  + "   ".join(cells[-2:]))

    print("\nAdjusted gap: the gap minus W's and N's difference on the third member's units, with 95% interval")
    for stage, _, _, _ in STAGES:
        for w in MEMBERS:
            for n, a in result[stage]["writers"][w]["against"].items():
                low, high = a["adjusted_interval"]
                print(f"{stage:>2d} W {w:8s} N {n:8s} gap {signed(a['gap'])} baseline {signed(a['baseline'])} "
                      f"adjusted {signed(a['adjusted'])} [{signed(low)}, {signed(high)}]")

    print("\nDecisions that rest on one counted member, and decisions that the writer rule changed")
    for stage, _, _, label in STAGES:
        r = result[stage]
        kind = "keeps" if stage == 6 else "removals"
        print(f"{stage:>2d} {label:28s} one counted member decides {r['one_counted_member']:,d} of the "
              f"{r['decided']:,d} {kind}; changed {r['changed']:,d}: removed but kept by every vote "
              f"{r['removed_but_every_vote_keeps']:,d}, kept but removed by every vote "
              f"{r['kept_but_every_vote_removes']:,d}")
    voted = sum(result[s]["units"] - result[s]["without_votes"]["units"] for s in result)
    changed = sum(result[s]["changed"] for s in result)
    print(f"Changed in Stages 3 to 10: {changed:,d} of {voted:,d} decisions with votes")

    print("\nRanges over the stages that the paper's text groups")
    for what, groups in TEXT_GROUPS.items():
        for stages in groups:
            if what == "divergence":
                values = [r["divergent"] / r["units"] for s in stages for r in result[s]["members"].values()]
                print(f"{what}, Stages {stages}: {pct(min(values), 1)}% to {pct(max(values), 1)}%")
            elif what == "own keep rate":
                values = [r["own_keeps"] / r["units"] for s in stages for r in result[s]["writers"].values()]
                print(f"{what}, Stages {stages}: {pct(min(values), 1)}% to {pct(max(values), 1)}%")
            else:
                cells = [a for s in stages for r in result[s]["writers"].values() for a in r["against"].values()]
                if what == "gap":
                    print(f"{what}, Stages {stages}: {span([a['gap'] for a in cells])} points")
                else:
                    above = sum(a["adjusted_interval"][0] > 0 for a in cells)
                    below = sum(a["adjusted_interval"][1] < 0 for a in cells)
                    print(f"{what}, Stages {stages}: {span([a['adjusted'] for a in cells])} points; of its "
                          f"{len(cells)} intervals {above} lie above zero, {below} below zero and "
                          f"{len(cells) - above - below} include zero")


if __name__ == "__main__":
    main()
