"""Writer effects: do council systems score higher on the questions their own model wrote?

Design (difference in differences, paired over questions). For system S and question q,
rel(S, q) = score(S, q) - mean score of the non-council systems on q (S itself left out of
that mean when S is non-council). The baseline sees the same questions, so it removes
question difficulty. For writer w:
    affinity(S, w) = mean rel(S, q) over questions that w wrote
                   - mean rel(S, q) over questions that the other two wrote.
For a council system, affinity(S, S) is an own-question advantage. Appendix I's numbers come from
own_question_check.py, which defines the advantage in another way.
For a non-council system, affinity(S, w) is the same statistic with w standing in for
"own", so it shows how large such a number is without any authorship.

A second version standardizes by subcategory: the own-minus-other difference is taken
within each (dataset, subcategory) cell and averaged with the own-question counts as
weights, so a system's strength on a subcategory that its writer favoured cannot pass for
self-preference.

The 95% intervals come from the paper's bootstrap over questions (analysis.paper.common), whose
units keep the two meanings of an ambiguous pair together and whose strata are the datasets' subcategories.

Run, from the root of the code: python -m analysis.paper.crosscuts.writer_effects --flat FLAT --questions-dir QUESTIONS_DIR
"""
import numpy as np
import pandas as pd

from ..common import COUNCIL, DATASETS, HELD_OUT, MODES, bootstrap_draws, interval, parse_args, table_systems
from .common import cell_draws, fmt_ci, load, mean_draws, row_weights, standardized_mean

# The four strongest systems: the council and the held-out system
STRONG = COUNCIL + [HELD_OUT]


def rel(wide, non_council, mode, s):
    """Per question, a system's score minus the mean score of the non-council systems (itself left out)."""
    base = [b for b in non_council if b != s]
    return (wide[mode][s] - wide[mode][base].mean(axis=1)).values * 100


def rel_peer(wide, mode, s):
    """Per question, a system's score minus the mean score of the other three strongest systems."""
    peers = [p for p in STRONG if p != s]
    return (wide[mode][s] - wide[mode][peers].mean(axis=1)).values * 100


def affinity(weights, cells, values, own_mask, scope):
    """Raw and cell-standardized own-minus-other difference, with bootstrap draws."""
    a = scope & own_mask
    b = scope & ~own_mask
    raw = values[a].mean() - values[b].mean()
    raw_dist = mean_draws(weights, values, a) - mean_draws(weights, values, b)
    # standardized: per cell difference, weighted by own counts in the cell (point and draws)
    std_num = 0.0
    std_den = 0.0
    dist_num = np.zeros(weights.shape[0])
    dist_den = np.zeros(weights.shape[0])
    for c in np.unique(cells[scope]):
        cm = cells == c
        ca, cb = scope & cm & own_mask, scope & cm & ~own_mask
        if ca.sum() == 0 or cb.sum() == 0:
            continue
        d = values[ca].mean() - values[cb].mean()
        std_num += d * ca.sum()
        std_den += ca.sum()
        da, wa = cell_draws(weights, values, ca)
        db, wb = cell_draws(weights, values, cb)
        ok = (wa > 0) & (wb > 0)
        dist_num += np.where(ok, (da - db) * wa, 0)
        dist_den += np.where(ok, wa, 0)
    return raw, raw_dist, std_num / std_den, dist_num / dist_den


def sig(dist):
    lo, hi = interval(dist)
    return "+" if lo > 0 else ("−" if hi < 0 else "0")


def affinity_tables(weights, cells, wide, writer, groups, systems, non_council):
    """Affinity of each system to each writer, per mode."""
    for mode in ["all", "ground_truth", "predicted"]:
        print(f"# Affinity of each system to each writer, mode = {mode}, both datasets, all question types\n")
        print("Cell: raw own-minus-other [95% CI] / subcategory-standardized [95% CI]. Diagonal of the council = own questions.\n")
        print("| System | " + " | ".join(f"written by {w}" for w in COUNCIL) + " |")
        print("|---|---|---|---|")
        for s in systems:
            v = rel(wide, non_council, mode, s)
            row = []
            for w in COUNCIL:
                raw, rd, std, sd = affinity(weights, cells, v, writer == w, groups["all types"])
                mark = " **own**" if s == w else ""
                row.append(f"{fmt_ci(raw, rd)} / {fmt_ci(std, sd)}{mark}")
            print(f"| {s} | " + " | ".join(row) + " |")
        print()


def own_advantage(weights, cells, wide, writer, groups, ds_arr, non_council):
    """The own-question advantage of each council system by question type and dataset."""
    print("# Own-question advantage of each council system by question type and dataset (all four modes pooled)\n")
    print("| System | Scope | n own / n other | raw [CI] | standardized [CI] |")
    print("|---|---|---|---|---|")
    for s in COUNCIL:
        v = rel(wide, non_council, "all", s)
        for gname, gmask in groups.items():
            for ds in ["both"] + DATASETS:
                scope = gmask & (np.ones(len(writer), bool) if ds == "both" else ds_arr == ds)
                raw, rd, std, sd = affinity(weights, cells, v, writer == s, scope)
                print(f"| {s} | {gname}, {ds} | {(scope & (writer == s)).sum()} / {(scope & (writer != s)).sum()} | {fmt_ci(raw, rd)} | {fmt_ci(std, sd)} |")
    print()


def absolute_scores(wide, writer, non_council):
    """The absolute score on own and other questions, and the baseline's."""
    print("# Absolute score on own vs other questions (all modes pooled, all types) and the baseline's\n")
    for s in COUNCIL:
        own = writer == s
        x = wide["all"][s].values * 100
        nc = wide["all"][non_council].mean(axis=1).values * 100
        print(f"{s}: own {x[own].mean():.1f} vs other {x[~own].mean():.1f} (Δ {x[own].mean()-x[~own].mean():+.1f}); "
              f"non-council on the same questions: own {nc[own].mean():.1f} vs other {nc[~own].mean():.1f} (Δ {nc[own].mean()-nc[~own].mean():+.1f})")
    print()


def writer_difficulty(weights, cells, wide, writer, groups, ds_arr, non_council):
    """The score of each writer's questions, mean over the non-council systems."""
    print(f"# Score of the questions of each writer, mean over the {len(non_council)} non-council systems (all four modes pooled)\n")
    nc_all = wide["all"][non_council].mean(axis=1).values * 100
    print("| Scope | " + " | ".join(COUNCIL) + " | max−min, standardized by subcategory [CI] |")
    print("|---|---|---|---|---|")
    for gname, gmask in groups.items():
        for ds in ["both"] + DATASETS:
            scope = gmask & (np.ones(len(writer), bool) if ds == "both" else ds_arr == ds)
            means = {w: nc_all[scope & (writer == w)].mean() for w in COUNCIL}
            # standardized writer means: each writer's per-cell mean, averaged over cells with the scope's cell sizes
            std_means = {}
            std_dists = {}
            for w in COUNCIL:
                std_means[w], std_dists[w] = standardized_mean(weights, nc_all, writer == w, scope, cells)
            hi_w = max(std_means, key=std_means.get)
            lo_w = min(std_means, key=std_means.get)
            print(f"| {gname}, {ds} | " + " | ".join(f"{means[w]:.1f} ({std_means[w]:.1f})" for w in COUNCIL)
                  + f" | {hi_w} − {lo_w}: {fmt_ci(std_means[hi_w] - std_means[lo_w], std_dists[hi_w] - std_dists[lo_w])} |")
    print("\nCells: raw mean (subcategory-standardized mean).\n")
    return nc_all


def null_spread(weights, cells, wide, writer, groups, non_council):
    """The spread of the affinities of the non-council systems."""
    print(f"# Spread of the affinities of the {len(non_council)} non-council systems (all modes, all types): how big is a number with no authorship?\n")
    vals = []
    for s in non_council:
        v = rel(wide, non_council, "all", s)
        for w in COUNCIL:
            raw, rd, std, sd = affinity(weights, cells, v, writer == w, groups["all types"])
            vals.append((s, w, raw, std, sig(rd), sig(sd)))
    for s, w, raw, std, a, b in vals:
        print(f"{s} on {w}'s questions: raw {raw:+.2f} ({a}), standardized {std:+.2f} ({b})")
    print()


def council_paired(wide, writer, groups, ds_arr):
    """The writer's own system minus the other two council systems, paired within question."""
    # Each question is written by one council member; the other two council members are "non-own"
    # council systems. Compare the writer's own rel with the two other council members' rel on the same question.
    print("# Paired within question: the writer's own system minus the other two council systems (rel scores, all modes)\n")
    for gname, gmask in groups.items():
        for ds in ["both"] + DATASETS:
            scope = gmask & (np.ones(len(writer), bool) if ds == "both" else ds_arr == ds)
            own_score = np.zeros(len(writer))
            oth_score = np.zeros(len(writer))
            for w in COUNCIL:
                m = writer == w
                others = [c for c in COUNCIL if c != w]
                own_score[m] = wide["all"][w].values[m] * 100
                oth_score[m] = wide["all"][others].mean(axis=1).values[m] * 100
            d = own_score - oth_score
            # The raw contrast: differences in overall system strength stay in it
            print(f"{gname}, {ds}: writer's system minus other two council systems on the writer's questions {d[scope].mean():+.2f} (n={scope.sum()})")
    print("(This raw contrast mixes in overall strength differences; the affinity table above is the controlled version.)")


def robustness(weights, cells, cells_sd, wide, writer, groups, non_council):
    """The affinity with the strong-peer baseline and with cells of subcategory and measured difficulty."""
    print("\n# Robustness: affinity with the strong-peer baseline (all modes); raw [CI] / standardized by subcategory x difficulty [CI]\n")
    for gname in ["all types", "solvable (EX)", "answerable (EX)", "ambiguous (EX)", "unanswerable (FB)"]:
        print(f"## {gname}\n")
        print("| System | " + " | ".join(f"written by {w}" for w in COUNCIL) + " |")
        print("|---|---|---|---|")
        for s in STRONG:
            v = rel_peer(wide, "all", s)
            row = []
            for w in COUNCIL:
                raw, rd, _, _ = affinity(weights, cells, v, writer == w, groups[gname])
                _, _, std, sd = affinity(weights, cells_sd, v, writer == w, groups[gname])
                row.append(f"{fmt_ci(raw, rd)} / {fmt_ci(std, sd)}" + (" **own**" if s == w else ""))
            print(f"| {s} | " + " | ".join(row) + " |")
        print()

    print("# Same with the non-council baseline but cells = subcategory x difficulty (all modes)\n")
    for gname in ["all types", "solvable (EX)", "answerable (EX)"]:
        for s in COUNCIL + [HELD_OUT]:
            v = rel(wide, non_council, "all", s)
            out = []
            for w in COUNCIL:
                _, _, std, sd = affinity(weights, cells_sd, v, writer == w, groups[gname])
                out.append(f"{w}: {fmt_ci(std, sd)}" + (" (own)" if s == w else ""))
            print(f"{gname}, {s}: " + "; ".join(out))
    print()


def difficulty_mix(Q):
    """The measured difficulty of each writer's questions."""
    print("# Measured difficulty of each writer's questions (share), per type\n")
    print(pd.crosstab([Q["type"], Q["writer"]], Q["diff"], normalize="index").round(2).to_string())


def pooled_advantage(weights, cells, wide, writer, groups, non_council):
    """The pooled own-question advantage of the council."""
    print("\n# Pooled own-question advantage: mean over the three council systems of their own-minus-other affinity\n")
    baselines = [("non-council baseline", lambda mode, s: rel(wide, non_council, mode, s)),
                 ("strong-peer baseline", lambda mode, s: rel_peer(wide, mode, s))]
    for bname, relf in baselines:
        for mode in ["all", "ground_truth", "predicted"]:
            for gname in ["all types", "solvable (EX)", "answerable (EX)", "ambiguous (EX)", "unanswerable (FB)"]:
                pts, dists = [], []
                for s in COUNCIL:
                    raw, rd, _, _ = affinity(weights, cells, relf(mode, s), writer == s, groups[gname])
                    pts.append(raw)
                    dists.append(rd)
                print(f"{bname}, {mode}, {gname}: {fmt_ci(np.mean(pts), np.mean(dists, axis=0))}")
        print()


def writer_difficulty_standardized(cells_sd, nc_all, writer, groups):
    """The non-council mean score per writer on answerable questions, standardized by dataset, subcategory and measured difficulty."""
    print("# Non-council mean score per writer on answerable questions, standardized by dataset x subcategory x measured difficulty\n")
    scope = groups["answerable (EX)"]
    for w in COUNCIL:
        num = den = 0.0
        for c in np.unique(cells_sd[scope]):
            cm = scope & (cells_sd == c)
            cw = cm & (writer == w)
            if cw.sum() == 0:
                continue
            num += nc_all[cw].mean() * cm.sum()
            den += cm.sum()
        print(f"{w}: raw {nc_all[scope & (writer == w)].mean():.1f}, standardized {num/den:.1f} (covers {den:.0f} of {scope.sum()} questions)")


def main(argv=None):
    args = parse_args(argv, writes=False)
    df = load(args.flat, args.questions_dir)
    systems = table_systems(df["system"])
    non_council = [s for s in systems if s not in COUNCIL]  # the systems of the table outside the council
    Q = df.drop_duplicates(["dataset", "qid"]).set_index(["dataset", "qid"]).sort_index()
    wide = {m: df[df["mode"] == m].pivot_table(index=["dataset", "qid"], columns="system", values="score").reindex(Q.index)[systems]
            for m in MODES}
    wide["all"] = sum(wide[m] for m in MODES) / 4
    writer = Q["writer"].values
    ds_arr = Q.index.get_level_values(0).values
    weights = row_weights(bootstrap_draws(args.flat, args.questions_dir), Q.index)
    cells = pd.Series([f"{d}|{s}" for d, s in zip(ds_arr, Q["sub"].values)]).values
    cells_sd = pd.Series([f"{d}|{s}|{x}" for d, s, x in zip(ds_arr, Q["sub"].values, Q["diff"].values)]).values
    groups = {
        "all types": np.ones(len(Q), bool),
        "solvable (EX)": (Q["type"] != "unanswerable").values,
        "answerable (EX)": (Q["type"] == "answerable").values,
        "ambiguous (EX)": (Q["type"] == "ambiguous").values,
        "unanswerable (FB)": (Q["type"] == "unanswerable").values,
    }
    affinity_tables(weights, cells, wide, writer, groups, systems, non_council)
    own_advantage(weights, cells, wide, writer, groups, ds_arr, non_council)
    absolute_scores(wide, writer, non_council)
    nc_all = writer_difficulty(weights, cells, wide, writer, groups, ds_arr, non_council)
    null_spread(weights, cells, wide, writer, groups, non_council)
    council_paired(wide, writer, groups, ds_arr)
    robustness(weights, cells, cells_sd, wide, writer, groups, non_council)
    difficulty_mix(Q)
    pooled_advantage(weights, cells, wide, writer, groups, non_council)
    writer_difficulty_standardized(cells_sd, nc_all, writer, groups)


if __name__ == "__main__":
    main()
