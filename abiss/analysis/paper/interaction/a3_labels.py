"""A3. What the simulated user answers and what systems do next, on ambiguous questions (main part).

- next action after each label (per clarification turn that has a next turn);
- conversations whose first clarification is Technical or Irrelevant: do they recover a Relevant
  reply later, and how do they end (EX against the oracle and the floor on the same conversations);
- where Technical and Irrelevant labels fall (subcategory, system, round);
- Technical replies that state no preference (regular expression, descriptive only).

Run, from the root of the code: python -m analysis.paper.interaction.a3_labels --flat FLAT --questions-dir QUESTIONS_DIR --output-dir OUT
"""
import collections
import re

import numpy as np

from ..common import MODE_LABEL, MODES, bootstrap_draws, interval, parse_args, table_systems
from .common import Boot, action, dump, load, paired

LABELS = ("Relevant", "Technical", "Irrelevant")
NO_PREFERENCE = re.compile(r"no (particular |specific |real )?preference|don't (really )?(have|mind)|doesn't matter|either (is|way|one)|any .* (is|are) fine|whatever", re.I)


def next_actions(amb, systems, res):
    """What systems do after a labelled clarification, per mode and per system."""
    print("## Next action after a labelled clarification (every clarification turn that has a next turn)\n")
    print("| Mode | Label | n | ask again % | SQL % | feedback % | empty % | next clarification Relevant % (of asks) |")
    print("|---|---|---|---|---|---|---|---|")
    nxt = {}
    for m in MODES + ["all"]:
        for lab in LABELS:
            c = collections.Counter(); nl = collections.Counter()
            for r in amb:
                if m != "all" and r["mode"] != m:
                    continue
                T = r["turns"]
                for i, t in enumerate(T):
                    if t["q"] is None or t["label"] != lab or i + 1 >= len(T):
                        continue
                    a = action(T[i + 1]); c[a] += 1
                    if a == "clar":
                        nl[T[i + 1]["label"]] += 1
            n = sum(c.values())
            nxt[f"{m}|{lab}"] = {"n": n, **{str(k): 100 * v / n for k, v in c.items()}, "next_rel": 100 * nl["Relevant"] / max(1, c["clar"])}
            print(f"| {MODE_LABEL.get(m, m)} | {lab} | {n} | {100*c['clar']/n:.1f} | {100*c['sql']/n:.1f} | {100*c['fb']/n:.1f} | {100*c[None]/n:.1f} | {100*nl['Relevant']/max(1,c['clar']):.1f} |")
    res["next_action"] = nxt

    # per system: ask again after Technical / Irrelevant, and after Relevant (= 100 − AIR), all modes
    print("\nPer system, all modes pooled: share of next turns that ask again, after each label (n)\n")
    print("| System | after Relevant | after Technical | after Irrelevant |")
    print("|---|---|---|---|")
    for s in systems:
        cells = []
        for lab in LABELS:
            c = collections.Counter()
            for r in amb:
                if r["system"] != s:
                    continue
                T = r["turns"]
                for i, t in enumerate(T):
                    if t["q"] is not None and t["label"] == lab and i + 1 < len(T):
                        c[action(T[i + 1]) == "clar"] += 1
            n = sum(c.values()); cells.append(f"{100*c[True]/max(1,n):.1f} ({n})")
        print(f"| {s} | " + " | ".join(cells) + " |")


def first_label_outcomes(bt, amb, res):
    """How conversations end by the label of their first clarification."""
    print("\n## Outcome by the label of the first clarification (all modes pooled; GT in brackets)\n")
    print("| First label | n (GT n) | later Relevant % | main EX (GT) | oracle EX (GT) | floor EX (GT) | final SQL % | final feedback % |")
    print("|---|---|---|---|---|---|---|---|")
    first = {}
    for lab in LABELS:
        for scope in ("all", "ground_truth"):
            sub = [r for r in amb if r["labels"] and r["labels"][0] == lab and (scope == "all" or r["mode"] == scope)]
            n = len(sub)
            first[f"{scope}|{lab}"] = {
                "n": n, "later_rel": 100 * sum(r["reached"] for r in sub) / n if lab != "Relevant" else 100.0,
                "ex": 100 * sum(r["ex"] for r in sub) / n, "oex": 100 * sum(r["oex"] for r in sub) / n, "fex": 100 * sum(r["fex"] for r in sub) / n,
                "final_sql": 100 * sum(r["final_action"] == "sql" for r in sub) / n, "final_fb": 100 * sum(r["final_action"] == "fb" for r in sub) / n}
        a, g = first[f"all|{lab}"], first[f"ground_truth|{lab}"]
        print(f"| {lab} | {a['n']} ({g['n']}) | {a['later_rel']:.1f} ({g['later_rel']:.1f}) | {a['ex']:.1f} ({g['ex']:.1f}) | {a['oex']:.1f} ({g['oex']:.1f}) | "
              f"{a['fex']:.1f} ({g['fex']:.1f}) | {a['final_sql']:.1f} | {a['final_fb']:.1f} |")
    res["first_label"] = first

    # EX after a non-Relevant first label: those that recover vs those that do not
    print("\nFirst clarification Technical or Irrelevant, split by whether a later clarification gets a Relevant reply (all modes):\n")
    for lab in ("Technical", "Irrelevant"):
        for rec_ in (True, False):
            sub = [r for r in amb if r["labels"] and r["labels"][0] == lab and r["reached"] == rec_]
            if sub:
                print(f"- {lab}, later Relevant = {rec_}: n {len(sub)}, main EX {100*sum(r['ex'] for r in sub)/len(sub):.1f}, oracle {100*sum(r['oex'] for r in sub)/len(sub):.1f}, "
                      f"floor {100*sum(r['fex'] for r in sub)/len(sub):.1f}, other meaning {100*sum(bool(r['other']) and not r['ex'] for r in sub)/len(sub):.1f}")

    # Paired bootstrap: main EX after a first Technical / Irrelevant label against the floor on the same conversations
    print("\nPaired main − floor and oracle − main on conversations whose first clarification is not Relevant (mean over systems, all modes, 95% bootstrap):\n")
    for lab in ("Technical", "Irrelevant"):
        keep = lambda r, lab=lab: bool(r["labels"]) and r["labels"][0] == lab
        for name, f in (("main − floor", lambda r: r["ex"] - r["fex"]), ("oracle − main", lambda r: r["oex"] - r["ex"])):
            pt, bs = bt.ratio(bt.mats(amb, f, keep=keep))
            print(f"- first {lab}: {name} {np.nanmean(pt):+.1f} [{interval(np.nanmean(bs, axis=1))[0]:+.1f}, {interval(np.nanmean(bs, axis=1))[1]:+.1f}]")
    # Technical first label, then the system answered right away: compare with the floor
    for lab in ("Technical", "Irrelevant"):
        sub = [r for r in amb if r["labels"] and r["labels"][0] == lab and r["n_clar"] == 1 and r["final_action"] == "sql"]
        print(f"- first {lab}, then SQL at once: n {len(sub)}, main EX {100*sum(r['ex'] for r in sub)/len(sub):.1f}, other meaning {100*sum(bool(r['other']) and not r['ex'] for r in sub)/len(sub):.1f}, floor {100*sum(r['fex'] for r in sub)/len(sub):.1f}, oracle {100*sum(r['oex'] for r in sub)/len(sub):.1f}")


def label_placement(amb, res):
    """Where Technical and Irrelevant labels fall, and Technical replies that state no preference."""
    print("\n## Label shares of clarifications on ambiguous questions by subcategory (all modes)\n")
    print("| Subcategory | clarifications | Relevant % | Technical % | Irrelevant % | first clarification Relevant % | reach % of asking convs |")
    print("|---|---|---|---|---|---|---|")
    by_sub = {}
    for sc in sorted({r["subcat"] for r in amb}):
        sub = [r for r in amb if r["subcat"] == sc]
        labs = collections.Counter(l for r in sub for l in r["labels"]); n = sum(labs.values())
        asked = [r for r in sub if r["asked"]]
        f1 = 100 * sum(r["labels"][0] == "Relevant" for r in asked) / len(asked)
        reach = 100 * sum(r["reached"] for r in asked) / len(asked)
        by_sub[sc] = {"n": n, **{l: 100 * labs[l] / n for l in LABELS}, "first_rel": f1, "reach_asked": reach}
        print(f"| {sc} | {n} | {100*labs['Relevant']/n:.1f} | {100*labs['Technical']/n:.1f} | {100*labs['Irrelevant']/n:.1f} | {f1:.1f} | {reach:.1f} |")
    res["by_subcat"] = by_sub

    print("\n## Label of the clarification by round (all modes)\n")
    print("| Round | clarifications | Relevant % | Technical % | Irrelevant % |")
    print("|---|---|---|---|---|")
    for k in (1, 2, 3):
        labs = collections.Counter(r["labels"][k - 1] for r in amb if len(r["labels"]) >= k); n = sum(labs.values())
        print(f"| {k} | {n} | {100*labs['Relevant']/n:.1f} | {100*labs['Technical']/n:.1f} | {100*labs['Irrelevant']/n:.1f} |")
    print("\nRounds 2 and 3, split by whether an earlier clarification was already Relevant:\n")
    for k in (2, 3):
        for prior in (True, False):
            labs = collections.Counter(r["labels"][k - 1] for r in amb if len(r["labels"]) >= k and (("Relevant" in r["labels"][:k - 1]) == prior)); n = sum(labs.values())
            print(f"- round {k}, earlier Relevant = {prior}: n {n}, Relevant {100*labs['Relevant']/max(1,n):.1f}%, Technical {100*labs['Technical']/max(1,n):.1f}%, Irrelevant {100*labs['Irrelevant']/max(1,n):.1f}%")

    # replies with no preference (Technical) and their effect
    print("\n## Technical replies that state no preference\n")
    c = collections.Counter()
    for r in amb:
        T = r["turns"]
        for i, t in enumerate(T):
            if t["q"] is not None and t["label"] == "Technical":
                k = bool(NO_PREFERENCE.search(t["reply"] or ""))
                c[(k, "n")] += 1
                if i + 1 < len(T):
                    c[(k, action(T[i + 1]))] += 1
    for k in (True, False):
        n = c[(k, "n")]
        print(f"- no-preference = {k}: {n} replies; next ask again {100*c[(k,'clar')]/max(1,n):.1f}%, SQL {100*c[(k,'sql')]/max(1,n):.1f}%")


def main(argv=None):
    args = parse_args(argv)
    recs, _ = load(args.flat)
    systems = table_systems(r["system"] for r in recs)
    bt = Boot(systems, bootstrap_draws(args.flat, args.questions_dir))
    amb = paired(recs, "ambiguous")
    res = {}
    print("# A3. Labels, replies and what systems do next (ambiguous questions, main part)\n")
    next_actions(amb, systems, res)
    first_label_outcomes(bt, amb, res)
    label_placement(amb, res)
    dump(args.output_dir, "a3.json", res)


if __name__ == "__main__":
    main()
