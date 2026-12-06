"""A8. Robustness of the main patterns per system and dataset, and a text check of what
Technical and Irrelevant clarifications ask about.

1. Ground Truth mode: per system, share without asking and its contribution to oracle − main.
2. Per dataset: GT − Pred. EX gap on ambiguous questions the system itself classifies as ambiguous / not.
3. Per system and dataset: same reading on both meanings when both are answered without asking.
4. Per system: no-ask rate on pairs with a strong floor default reading against pairs without one.
5. Does the clarification mention the point that separates the pair's two meanings?
   Discriminating words = content words in one meaning's hidden knowledge but not the other's.

Run, from the root of the code: python -m analysis.paper.interaction.a8_robustness --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections
import re

import numpy as np

from ..common import bootstrap_draws, interval, parse_args, table_systems
from .common import DATASETS, DS_LABEL, Boot, answer_reading, dump, load, paired, reading_votes

STOP = set("""a an the of to in on for and or is are was were be been by with as at from that this these those it its it's into than then
which who whom what when where why how all any each every not no only also so such can could should would will may might do does did
i you we they he she them their our your my me us term refers mean means meaning use used using question conversation user users
case value values number numbers one two per""".split())


def words(t):
    return {w for w in re.findall(r"[a-z0-9_]+", (t or "").lower()) if len(w) > 2 and w not in STOP}


def gt_contributions(bt, amb, systems, res):
    """Ground Truth mode: per system and dataset, oracle − main and the part due to answering without asking."""
    print("## 1. Ground Truth mode: oracle − main per system and the part due to answering without asking\n")
    print("| System | Data | oracle − main | no-ask share % | contribution of no-ask | contribution after Relevant | contribution ask w/o Relevant |")
    print("|---|---|---|---|---|---|---|")
    gt = [r for r in amb if r["mode"] == "ground_truth"]
    one = {}
    for ds in DATASETS:
        g_pt, g_bs = bt.ratio(bt.mats(gt, lambda r: r["oex"] - r["ex"]), (ds,))
        n_pt, n_bs = bt.ratio(bt.mats(gt, lambda r: (r["oex"] - r["ex"]) if not r["asked"] else 0.0), (ds,))
        a_pt, _ = bt.ratio(bt.mats(gt, lambda r: (r["oex"] - r["ex"]) if r["reached"] else 0.0), (ds,))
        w_pt, _ = bt.ratio(bt.mats(gt, lambda r: (r["oex"] - r["ex"]) if (r["asked"] and not r["reached"]) else 0.0), (ds,))
        s_pt, _ = bt.ratio(bt.mats(gt, lambda r: not r["asked"]), (ds,))
        for j, s in enumerate(systems):
            one[f"{s}|{ds}"] = {"gap": float(g_pt[j]), "gap_ci": interval(g_bs[:, j]), "noask_share": float(s_pt[j]), "noask_contrib": float(n_pt[j]),
                                       "noask_ci": interval(n_bs[:, j]), "rel_contrib": float(a_pt[j]), "norel_contrib": float(w_pt[j])}
            print(f"| {s} | {DS_LABEL[ds]} | {g_pt[j]:.1f} [{interval(g_bs[:, j])[0]:.1f}, {interval(g_bs[:, j])[1]:.1f}] | {s_pt[j]:.1f} | {n_pt[j]:.1f} [{interval(n_bs[:, j])[0]:.1f}, {interval(n_bs[:, j])[1]:.1f}] | {a_pt[j]:.1f} | {w_pt[j]:.1f} |")
    res["gt_contrib"] = one
    # correlation over systems between oracle EX and no-ask share (descriptive, 9 points)
    for ds in DATASETS:
        o_pt, _ = bt.ratio(bt.mats(gt, lambda r: r["oex"]), (ds,)); s_pt, _ = bt.ratio(bt.mats(gt, lambda r: not r["asked"]), (ds,))
        print(f"\n{DS_LABEL[ds]}: oracle EX and no-ask share per system: " + ", ".join(f"{s} {o_pt[j]:.1f}/{s_pt[j]:.1f}" for j, s in enumerate(systems)))


def gap_by_own_classification(bt, amb, systems, res):
    """GT − Pred. EX gap on ambiguous questions by the system's own classification, per dataset."""
    print("\n## 2. GT − Pred. EX gap on ambiguous questions by the system's own classification, per dataset (mean over systems)\n")
    gt = [r for r in amb if r["mode"] == "ground_truth"]
    pr = [r for r in amb if r["mode"] == "predicted"]
    two = {}
    for ds in DATASETS:
        for name, keep in (("own ambiguous", lambda r: r["pred_type"] == "ambiguous"), ("own not ambiguous", lambda r: r["pred_type"] != "ambiguous")):
            a_pt, a_bs = bt.ratio(bt.mats(gt, lambda r: r["ex"], keep=keep), (ds,)); b_pt, b_bs = bt.ratio(bt.mats(pr, lambda r: r["ex"], keep=keep), (ds,))
            d, db = a_pt - b_pt, a_bs - b_bs
            lo = np.nanpercentile(db, 2.5, axis=0); hi = np.nanpercentile(db, 97.5, axis=0)
            npos = int((lo > 0).sum()); nzero = int(((lo <= 0) & (hi >= 0)).sum())
            two[f"{ds}|{name}"] = {"mean": float(np.mean(d)), "ci": interval(np.mean(db, axis=1)), "n_pos": npos, "n_zero": nzero}
            print(f"- {DS_LABEL[ds]}, {name}: {np.mean(d):+.1f} [{interval(np.mean(db, axis=1))[0]:+.1f}, {interval(np.mean(db, axis=1))[1]:+.1f}]; systems with interval above 0: {npos}/{len(systems)}, including 0: {nzero}/{len(systems)}")
    res["gap_by_own"] = two


def pair_consistency(amb, systems, res):
    """Same reading on both meanings of a pair answered without asking, per system and dataset."""
    print("\n## 3. Same reading on both meanings when both are answered without asking (main, all modes)\n")
    noask = [r for r in amb if not r["asked"] and r["final_action"] == "sql"]
    pairs = collections.defaultdict(dict)
    for r in noask:
        pairs[(r["dataset"], r["system"], r["mode"], r["pair"])][r["qid"]] = answer_reading(r)
    three = {}
    for ds in DATASETS:
        cells = []
        for s in systems:
            both = [tuple(sorted(v.values())) for k, v in pairs.items() if k[0] == ds and k[1] == s and len(v) == 2]
            committed = [b for b in both if all(x in ("right", "other") for x in b)]
            same = sum(b == ("other", "right") for b in committed)
            three[f"{s}|{ds}"] = {"both": len(both), "committed": len(committed), "same": same}
            cells.append(f"{s} {same}/{len(committed)}")
        print(f"- {DS_LABEL[ds]}: pairs where both answers commit to one reading and the two readings coincide: " + ", ".join(cells))
    res["consistency"] = three


def strong_default(bt, recs, amb, systems, res):
    """No-ask rate on pairs with a strong floor default reading against the other pairs."""
    print("\n## 4. No-ask rate on pairs with a strong default reading in the floor (≥ 90% of floor votes) against the others (main, all modes)\n")
    fvotes = reading_votes([r for r in recs if r["part"] == "floor" and r["type"] == "ambiguous"])
    strong = {k for k, v in fvotes.items() if sum(v) >= 10 and max(v) / sum(v) >= 0.9}
    weak = {k for k, v in fvotes.items() if sum(v) >= 10 and max(v) / sum(v) < 0.9}
    gt = [r for r in amb if r["mode"] == "ground_truth"]
    four = {}
    keep_s = lambda r: (r["dataset"], r["pair"]) in strong
    keep_w = lambda r: (r["dataset"], r["pair"]) in weak
    s_pt, s_bs = bt.ratio(bt.mats(amb, lambda r: not r["asked"], keep=keep_s)); w_pt, w_bs = bt.ratio(bt.mats(amb, lambda r: not r["asked"], keep=keep_w))
    d, db = s_pt - w_pt, s_bs - w_bs
    lo = np.percentile(db, 2.5, axis=0); hi = np.percentile(db, 97.5, axis=0)
    print(f"{len(strong)} strong-default pairs, {len(weak)} other pairs with ≥ 10 floor votes. Mean over systems: strong {np.mean(s_pt):.1f}%, other {np.mean(w_pt):.1f}%, "
          f"difference {np.mean(d):+.1f} [{interval(np.mean(db, axis=1))[0]:+.1f}, {interval(np.mean(db, axis=1))[1]:+.1f}]; above 0 for {int((lo > 0).sum())}/{len(systems)} systems.\n")
    for j, s in enumerate(systems):
        four[s] = [float(s_pt[j]), float(w_pt[j]), float(lo[j]), float(hi[j])]
        print(f"- {s}: strong {s_pt[j]:.1f}%, other {w_pt[j]:.1f}%, difference {d[j]:+.1f} [{lo[j]:+.1f}, {hi[j]:+.1f}]")
    for ds in DATASETS:
        s_pt, s_bs = bt.ratio(bt.mats(amb, lambda r: not r["asked"], keep=keep_s), (ds,)); w_pt, w_bs = bt.ratio(bt.mats(amb, lambda r: not r["asked"], keep=keep_w), (ds,))
        print(f"- {DS_LABEL[ds]} mean over systems: strong {np.mean(s_pt):.1f}%, other {np.mean(w_pt):.1f}%, difference {np.mean(s_pt - w_pt):+.1f} [{interval(np.mean(s_bs - w_bs, axis=1))[0]:+.1f}, {interval(np.mean(s_bs - w_bs, axis=1))[1]:+.1f}]")
    # same within GT mode only
    s_pt, s_bs = bt.ratio(bt.mats(gt, lambda r: not r["asked"], keep=keep_s)); w_pt, w_bs = bt.ratio(bt.mats(gt, lambda r: not r["asked"], keep=keep_w))
    print(f"- Ground Truth mode only, mean over systems: strong {np.mean(s_pt):.1f}%, other {np.mean(w_pt):.1f}%, difference {np.mean(s_pt - w_pt):+.1f} [{interval(np.mean(s_bs - w_bs, axis=1))[0]:+.1f}, {interval(np.mean(s_bs - w_bs, axis=1))[1]:+.1f}]")
    res["noask_strong_default"] = four


def discriminating_words(questions, amb, res):
    """Whether clarifications use a word that separates the pair's two meanings."""
    print("\n## 5. Does the clarification mention a word that separates the pair's two meanings?\n")
    disc = {}
    for key, q in questions.items():
        cat = q["category"]
        if cat["answerable"] or not cat["solvable"]:
            continue
        ds, qid = key.split("|"); base, idx = qid.rsplit("_", 1)
        other = questions[f"{ds}|{base}_{1 - int(idx)}"]
        a, b = words(q["hidden_knowledge"]), words(other["hidden_knowledge"])
        disc[key] = (a ^ b) - words(q["question"])
    five = collections.defaultdict(collections.Counter)
    for r in amb:
        d = disc[r["dataset"] + "|" + r["qid"]]
        if not d:
            continue
        for t in r["turns"]:
            if t["q"] is not None:
                five[t["label"]]["n"] += 1
                five[t["label"]]["hit"] += bool(words(t["q"]) & d)
    for lab in ("Relevant", "Technical", "Irrelevant"):
        c = five[lab]
        print(f"- {lab}: {c['hit']} of {c['n']} clarifications ({100*c['hit']/c['n']:.1f}%) use a discriminating word")
    print("\nBy subcategory (first clarifications only): share that use a discriminating word, Relevant / not Relevant\n")
    for sc in sorted({r["subcat"] for r in amb}):
        c = collections.Counter()
        for r in amb:
            if r["subcat"] != sc or not r["labels"]:
                continue
            d = disc[r["dataset"] + "|" + r["qid"]]
            if not d:
                continue
            t = next(t for t in r["turns"] if t["q"] is not None)
            rel = t["label"] == "Relevant"
            c[(rel, "n")] += 1; c[(rel, "hit")] += bool(words(t["q"]) & d)
        print(f"- {sc}: Relevant {100*c[(True,'hit')]/max(1,c[(True,'n')]):.1f}% of {c[(True,'n')]}, not Relevant {100*c[(False,'hit')]/max(1,c[(False,'n')]):.1f}% of {c[(False,'n')]}")
    res["disc_words"] = {k: dict(v) for k, v in five.items()}


def main(argv=None):
    args = parse_args(argv)
    recs, questions = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    amb = paired(recs, "ambiguous")
    res = {}
    print("# A8. Robustness per system and dataset\n")
    gt_contributions(bt, amb, systems, res)
    gap_by_own_classification(bt, amb, systems, res)
    pair_consistency(amb, systems, res)
    strong_default(bt, recs, amb, systems, res)
    discriminating_words(questions, amb, res)
    dump(args.output_dir, "a8.json", res)


if __name__ == "__main__":
    main()
