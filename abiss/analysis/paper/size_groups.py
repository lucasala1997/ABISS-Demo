"""Values of the paper's text for two size groups of the open systems (Introduction, Section 6.3, Appendices A, I
and J).

The four large systems are the three council systems and the held-out Qwen3.8-Flash (120B to 125B parameters); the
other five are the remaining open systems of common.OPEN_SYSTEMS (7B to 32B). A group value is the plain mean over the
group's systems of each system's value, as the paper averages systems, and every line also gives the mean over all
systems of the table ("all"). A system without a public size, such as Claude Haiku 5.5, belongs to neither group.
Each section calls the functions of the released script that it names, with the definition that script uses, on
the main part unless it says otherwise:

1. Oracle minus main EX on ambiguous questions after a Relevant reply, on the same conversations, per mode, both
   datasets pooled per system (interaction.a2_decomposition), and the largest group value over the modes.
2. The ask rate on ambiguous questions that the system's own classification calls answerable, per mode, both
   datasets pooled per system (interaction.a1_interaction_stats). That script also pools the conversations of all
   systems, so this section also gives each group's pooled rate.
3. On unanswerable questions where the system asked, the share of conversations that end in SQL, and the same share
   for the same system, mode and question in the floor, all modes and both datasets pooled per system
   (unanswerable.analysis, part 5b).
4. Missing Relationships: FB in the Ground Truth mode minus FB in the Predicted mode, per dataset (FB as the main
   analysis computes it per subcategory: the share of true feedback flags among the set ones).
5. Predicted mode, both datasets: the share of conversations whose classification has the ambiguous type, for
   Attachment, Scope, Entity Ambiguity and Lexical Overlap (the classifier's recall of diagnosis.a04_confusions and
   diagnosis.a05_systems), and its range over the four.
6. Ambiguous questions: the share that the classifier recognizes as ambiguous, per dataset, and, over both datasets,
   the share whose first turn is a clarification in the Taxonomy-Free mode next to the classifier's share
   (diagnosis.a05_systems, part 1).
7. The floor's Ground Truth mode: the share of ambiguous questions that end in feedback, per dataset
   (unanswerable.analysis.feedback_sums).
8. The ask rate on answerable questions per dataset and mode, and its range over the datasets in the modes with a
   label and in the two label-free modes (interaction.a5_overasking).
9. Predicted mode, Attachment and Scope Ambiguity: the share of resolved pairs, the share that independently answered
   interpretations would resolve, both as the mean of the two datasets, and the ratio of the two (pair_resolution).
10. ABISS-BIRD, Ground Truth mode: EX on ambiguous interpretations by the number of council models whose Stage 6
    query reproduced the reference, per system, and whether that EX is highest at three for every system
    (witness_check).
11. Table 1's FB in the Predicted mode minus FB in each label-free mode, per dataset, with the 95% percentile interval
    of the group mean over the paper's bootstrap draws (analysis.paper.common.bootstrap_draws; FB as in section 4,
    over all question types).
Sections 4 and 11 compute FB from the flat tables with the definition of the main analysis
(analysis.results.metrics), whose code reads result files.
A share is 100 times a count over a count, and a group value the plain mean of its systems' shares.

Usage, from the root of the code:
    python -m analysis.paper.size_groups --flat FLAT --questions-dir QUESTIONS_DIR --tracking TRACKING_DIR \
        --output-dir OUT
FLAT is the folder that analysis.paper.flatten writes, QUESTIONS_DIR holds the generated question files
{dataset}_three_models.json and TRACKING_DIR the generation's council tracking files. The values also go to
OUT/size_groups.json.
"""
import json
import os
from collections import defaultdict

import numpy as np

from analysis.paper.common import (COUNCIL, DATASETS, HELD_OUT, MODE_LABEL, MODES, OPEN_SYSTEMS, SYSTEM_NAMES,
                                   bootstrap_draws, interval, parse_args, ratio_of_sums, read_conversations,
                                   read_question_files, table_systems)
from analysis.paper.diagnosis import common as diagnosis
from analysis.paper.diagnosis.a05_systems import explicit_recall, implicit_recall
from analysis.paper.interaction import common as interaction
from analysis.paper.interaction.a1_interaction_stats import called_answerable
from analysis.paper.interaction.a2_decomposition import ambiguous_paths, gap_after_relevant
from analysis.paper.interaction.a5_overasking import ask_rate
from analysis.paper.pair_resolution import ambiguous_cells, pair_endings, selected
from analysis.paper.unanswerable import analysis as unanswerable
from analysis.paper.unanswerable.common import Sums, total
from analysis.paper.witness_check import ex_by_reproduction, scored_bird_ground_truth, stage6_votes

LARGE = COUNCIL + [HELD_OUT]
SMALL = [s for s in OPEN_SYSTEMS if s not in LARGE]
DATASET_LABEL = {"bird_dev": "ABISS-BIRD", "spider_test": "ABISS-Spider"}
LABEL_FREE = ["no_category", "no_taxonomy"]
WITH_LABEL = ["ground_truth", "predicted"]
MISSING_RELATIONSHIPS = "Missing Schema Elements / Missing Relationships"
ATTACHMENT, SCOPE = "Structure Ambiguity / Attachment Ambiguity", "Structure Ambiguity / Scope Ambiguity"
RARELY_RECOGNIZED = [ATTACHMENT, SCOPE, "Semantic Mapping Ambiguity / Entity Ambiguity",
                     "Semantic Mapping Ambiguity / Lexical Overlap"]


def share(values) -> float:
    """100 times the mean of the values (booleans or numbers), or nan when there is none."""
    values = list(values)
    return 100 * sum(values) / len(values) if values else float("nan")


def group_means(groups: dict, per_system: dict) -> dict:
    return {group: sum(per_system[s] for s in members) / len(members) for group, members in groups.items()}


def report(out: dict, groups: dict, key: str, label: str, per_system: dict) -> dict:
    """Prints the group means of a per-system value and stores them, with the per-system values, under key."""
    means = group_means(groups, per_system)
    out[key] = {**means, "per_system": per_system}
    print(f"  {label}: " + ", ".join(f"{group} {value:.1f}" for group, value in means.items()))
    return means


def report_range(out: dict, groups: dict, key: str, label: str, keys: list[str]) -> None:
    """Prints, per group, the lowest and the highest of the group means stored under keys."""
    out[key] = {group: [min(out[k][group] for k in keys), max(out[k][group] for k in keys)] for group in groups}
    print(f"  {label}: " + ", ".join(f"{group} {lo:.1f} to {hi:.1f}" for group, (lo, hi) in out[key].items()))


def count_share(num, den) -> float:
    """100 times a count over a count, as a Python float like share(): group_means adds the values with sum(), which
    compensates the rounding of Python floats only."""
    return float(100 * num / den) if den else float("nan")


def main(argv=None) -> None:
    args = parse_args(argv, tracking=True)
    draws = bootstrap_draws(args.flat, args.questions_dir)
    recs, _ = interaction.load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    groups = {"all": systems, "four large": LARGE, "other five": SMALL}
    cell = defaultdict(list)  # (system, dataset, mode, question type) -> its main-part conversations
    for r in recs:
        if r["part"] == "main":
            cell[(r["system"], r["dataset"], r["mode"], r["type"])].append(r)

    def rows(system, datasets, modes, kind):
        return [r for ds in datasets for m in modes for r in cell[(system, ds, m, kind)]]

    out = {"groups": {group: members for group, members in groups.items() if group != "all"}}
    print("Plain means over the systems of each group: " + "; ".join(f"{g}: {', '.join(m)}" for g, m in groups.items()))

    print("\n1. Oracle minus main EX on ambiguous questions after a Relevant reply, same conversations, both datasets")
    bt = interaction.Boot(systems, draws)
    amb = ambiguous_paths(recs)
    keys = []
    for m in MODES:
        point, _ = gap_after_relevant(bt, [r for r in amb if r["mode"] == m])
        report(out, groups, f"oracle_gap_after_relevant|{m}", MODE_LABEL[m],
               {s: float(point[j]) for j, s in enumerate(systems)})
        keys.append(f"oracle_gap_after_relevant|{m}")
    report_range(out, groups, "oracle_gap_after_relevant|range", "range over the modes", keys)

    print("\n2. Ask rate on ambiguous questions that the system's own classification calls answerable, both datasets")
    for m in MODES:
        called = {s: called_answerable([r for r in amb if r["mode"] == m], s) for s in systems}
        report(out, groups, f"ask_when_called_answerable|{m}", MODE_LABEL[m],
               {s: share(r["asked"] for r in called[s]) for s in systems})
        pooled = {group: share(r["asked"] for s in members for r in called[s]) for group, members in groups.items()}
        out[f"ask_when_called_answerable|{m}"]["pooled"] = pooled
        print(f"    pooled over the group's conversations: " + ", ".join(f"{g} {v:.1f}" for g, v in pooled.items()))

    print("\n3. Unanswerable questions where the system asked: share ending in SQL, main part and the same questions "
          "in the floor, all modes and both datasets")
    df, _, unit_weights = unanswerable.frame(args.flat, args.questions_dir)
    A = Sums(df, unanswerable.IND, "g_mainask", unit_weights)
    for part, label in (("main", "main part"), ("floor", "floor")):
        sums = {s: unanswerable.asked_sql(A, part, system=s) for s in systems}
        report(out, groups, f"unanswerable_asked_sql|{part}", label,
               {s: count_share(total(sums[s][0]), total(sums[s][1])) for s in systems})

    def fb(system, ds, mode, sub):
        return share(bool(r["explained"]) for r in rows(system, [ds], [mode], "unanswerable")
                     if r["subcat"] == sub and r["explained"] is not None)

    print("\n4. Missing Relationships: FB in the Ground Truth mode minus FB in the Predicted mode")
    for ds in DATASETS:
        report(out, groups, f"missing_relationships_fb_gain|{ds}", DATASET_LABEL[ds], {
            s: fb(s, ds, "ground_truth", MISSING_RELATIONSHIPS) - fb(s, ds, "predicted", MISSING_RELATIONSHIPS)
            for s in systems})

    print("\n5. Predicted mode: share recognized as ambiguous (the classification's type), both datasets")
    B = diagnosis.Boot(diagnosis.load(args.flat), draws)
    keys = []
    for sub in RARELY_RECOGNIZED:
        report(out, groups, f"recognized_ambiguous|{sub}", sub, {
            s: float(explicit_recall(B, s, lambda ds: B.qmask(ds, sub=sub), DATASETS)[0]) for s in systems})
        keys.append(f"recognized_ambiguous|{sub}")
    report_range(out, groups, "recognized_ambiguous|range", "range over the four subcategories", keys)

    print("\n6. Ambiguous questions: recognized by the classifier (Predicted mode), and the first turn without a label")
    ambiguous = B.of_type("ambiguous")
    for ds in DATASETS:
        report(out, groups, f"classifier_recognizes_ambiguous|{ds}", f"classifier, {DATASET_LABEL[ds]}",
               {s: float(explicit_recall(B, s, ambiguous, [ds])[0]) for s in systems})
    report(out, groups, "first_turn_clarification|no_taxonomy",
           "first turn a clarification, Tax.-Free, both datasets",
           {s: float(implicit_recall(B, s, "no_taxonomy", ambiguous, DATASETS)[0]) for s in systems})
    report(out, groups, "classifier_recognizes_ambiguous|both", "classifier, both datasets",
           {s: float(explicit_recall(B, s, ambiguous, DATASETS)[0]) for s in systems})

    print("\n7. Floor, Ground Truth mode: share of ambiguous questions that end in feedback")
    T = Sums(df, unanswerable.IND, "g_type", unit_weights)
    for ds in DATASETS:
        sums = {s: unanswerable.feedback_sums(T, ds, "ground_truth", s, "ambiguous", "floor") for s in systems}
        report(out, groups, f"floor_feedback_on_ambiguous|{ds}", DATASET_LABEL[ds],
               {s: count_share(total(sums[s][0]), total(sums[s][1])) for s in systems})

    print("\n8. Ask rate on answerable questions")
    answerable = [r for r in recs if r["part"] == "main" and r["type"] == "answerable"]
    for ds in DATASETS:
        for m in MODES:
            point, _ = ask_rate(bt, [r for r in answerable if r["mode"] == m], (ds,))
            report(out, groups, f"ask_on_answerable|{ds}|{m}", f"{DATASET_LABEL[ds]}, {MODE_LABEL[m]}",
                   {s: float(point[j]) for j, s in enumerate(systems)})
    for name, modes in (("with_label", WITH_LABEL), ("label_free", LABEL_FREE)):
        report_range(out, groups, f"ask_on_answerable|{name}", f"range, {' and '.join(MODE_LABEL[m] for m in modes)}",
                     [f"ask_on_answerable|{ds}|{m}" for ds in DATASETS for m in modes])

    print("\n9. Predicted mode: resolved pairs against independently answered interpretations, mean of the two "
          "datasets")
    pairs = ambiguous_cells(args.flat)
    for sub in (ATTACHMENT, SCOPE):
        resolved, null = {}, {}
        for s in systems:
            per_dataset = []
            for ds in DATASETS:
                convs = selected(pairs, "main", [ds], "predicted", s, sub)
                per_dataset.append((share(o == ["right", "right"] for o in pair_endings(convs)),
                                    share(c["outcome"] == "right" for c in convs) ** 2 / 100))
            resolved[s] = sum(p[0] for p in per_dataset) / len(per_dataset)
            null[s] = sum(p[1] for p in per_dataset) / len(per_dataset)
        print(f"  {sub}")
        a = report(out, groups, f"resolved_pairs|{sub}", "  resolved pairs", resolved)
        b = report(out, groups, f"independence_null|{sub}", "  independence null", null)
        out[f"resolved_over_null|{sub}"] = {group: a[group] / b[group] for group in groups}
        print("    resolved / null: " + ", ".join(f"{g} {v:.2f}" for g, v in out[f"resolved_over_null|{sub}"].items()))

    print("\n10. ABISS-BIRD, Ground Truth mode: EX on ambiguous interpretations by the number of council models that "
          "reproduced the reference in Stage 6")
    votes = stage6_votes(os.path.join(args.tracking, "bird_dev_three_models_council_tracking.json"))
    final = {key.split("|", 1)[1]: record for key, record in read_question_files(args.questions_dir).items()
             if key.startswith("bird_dev|")}
    by_count = ex_by_reproduction(scored_bird_ground_truth(read_conversations(args.flat, "main"), final), final, votes,
                                  lambda model: SYSTEM_NAMES[model])
    out["ex_by_reproduction"] = {}
    for s in systems:
        counts = {k: by_count[(s, "ambiguous", k)] for k in (3, 2, 1)}
        ex = {k: count_share(*counts[k]) for k in (3, 2, 1)}
        highest = all(ex[3] > ex[k] for k in (2, 1))
        out["ex_by_reproduction"][s] = {"ex": ex, "n": {k: counts[k][1] for k in (3, 2, 1)}, "three_highest": highest}
        print(f"  {s}: " + ", ".join(f"{k} {ex[k]:.1f} ({counts[k][1]})" for k in (3, 2, 1))
              + f"; highest at three: {'yes' if highest else 'no'}")
    every = all(v["three_highest"] for v in out["ex_by_reproduction"].values())
    out["ex_by_reproduction_three_highest_for_every_system"] = every
    print(f"  highest at three for every system: {'yes' if every else 'no'}")

    print("\n11. Table 1's FB: Predicted mode minus each label-free mode, group mean with a 95% bootstrap interval")
    columns, weights = draws

    def fb_point_and_draws(system, ds, mode):
        flags = np.zeros((2, weights[ds].shape[1]))  # per unit: true feedback flags, set flags
        for kind in ("answerable", "ambiguous", "unanswerable"):
            for r in cell[(system, ds, mode, kind)]:
                if r["explained"] is not None:
                    flags[:, columns[ds][r["qid"]]] += (bool(r["explained"]), 1)
        return ratio_of_sums({ds: weights[ds]}, {ds: flags[0]}, {ds: flags[1]}, scale=100)

    for ds in DATASETS:
        fb_mode = {(s, m): fb_point_and_draws(s, ds, m) for s in systems for m in ["predicted"] + LABEL_FREE}
        for other in LABEL_FREE:
            entry, parts = {}, []
            for group, members in groups.items():
                point = sum(fb_mode[(s, "predicted")][0] - fb_mode[(s, other)][0] for s in members) / len(members)
                drawn = np.mean([fb_mode[(s, "predicted")][1] - fb_mode[(s, other)][1] for s in members], axis=0)
                low, high = interval(drawn)
                entry[group] = {"difference": point, "interval": [low, high]}
                parts.append(f"{group} {point:+.1f} [{low:+.1f}, {high:+.1f}]")
            out[f"fb_predicted_minus|{ds}|{other}"] = entry
            print(f"  {DATASET_LABEL[ds]}, Pred. minus {MODE_LABEL[other]}: " + ", ".join(parts))

    with open(os.path.join(args.output_dir, "size_groups.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
