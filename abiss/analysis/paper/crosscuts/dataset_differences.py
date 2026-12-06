"""Spider against BIRD per system and mode: each system's score on the two datasets, the difference with its
interval, and how many systems score significantly higher on Spider.

Run, from the root of the code: python -m analysis.paper.crosscuts.dataset_differences --flat FLAT --questions-dir QUESTIONS_DIR
"""
from ..common import DATASETS, MODE_LABEL, MODES, bootstrap_draws, interval, parse_args, table_systems
from .common import fmt_ci, load, mean_draws, row_weights

METRICS = {"EX ans": "answerable", "EX amb": "ambiguous", "FB": "unanswerable"}


def spider_minus_bird(weights, Q, wide, is_ds, systems):
    """Spider minus BIRD per system and mode."""
    print("# Spider minus BIRD per system (points), unpaired cluster bootstrap 95% CI\n")
    for mode in ["ground_truth", "predicted"]:
        print(f"## {MODE_LABEL[mode]}\n")
        print("| System | " + " | ".join(f"{k}: BIRD | Spider | Δ [CI]" for k in METRICS) + " |")
        print("|---" * (1 + 3 * len(METRICS)) + "|")
        cnt = {k: [0, 0, 0] for k in METRICS}  # significant +, n.s., significant −
        for s in systems + ["mean"]:
            cells = []
            for k, t in METRICS.items():
                vals = (wide[mode].mean(axis=1) if s == "mean" else wide[mode][s]).values * 100
                tm = (Q["type"] == t).values
                b = vals[is_ds["bird_dev"] & tm].mean()
                sp = vals[is_ds["spider_test"] & tm].mean()
                dist = mean_draws(weights, vals, is_ds["spider_test"] & tm) - mean_draws(weights, vals, is_ds["bird_dev"] & tm)
                lo, hi = interval(dist)
                if s != "mean":
                    cnt[k][0 if lo > 0 else (2 if hi < 0 else 1)] += 1
                cells.append(f"{b:.1f} | {sp:.1f} | {fmt_ci(sp - b, dist)}")
            print(f"| {s} | " + " | ".join(cells) + " |")
        print()
        for k, (pos, ns, neg) in cnt.items():
            print(f"{MODE_LABEL[mode]} {k}: Spider significantly higher for {pos}/{len(systems)}, no clear difference {ns}/{len(systems)}, BIRD higher {neg}/{len(systems)}")
        print()


def main(argv=None):
    args = parse_args(argv, writes=False)
    df = load(args.flat, args.questions_dir)
    systems = table_systems(df["system"])
    Q = df.drop_duplicates(["dataset", "qid"]).set_index(["dataset", "qid"]).sort_index()
    wide = {m: df[df["mode"] == m].pivot_table(index=["dataset", "qid"], columns="system", values="score").reindex(Q.index)[systems]
            for m in MODES}
    weights = row_weights(bootstrap_draws(args.flat, args.questions_dir), Q.index)
    is_ds = {ds: Q.index.get_level_values(0) == ds for ds in DATASETS}
    spider_minus_bird(weights, Q, wide, is_ds, systems)


if __name__ == "__main__":
    main()
