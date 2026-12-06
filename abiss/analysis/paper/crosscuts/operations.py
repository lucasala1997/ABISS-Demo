"""Operations per system: token-budget hits, copied answers, SQL errors and timeouts, and how the error rate relates
to EX.

A conversation has a budget hit when one of its turns ended at the 8,192-token budget
(finish = length) or had its reasoning closed (forced). "Copied" means that the copy step
wrote the action from the model's free answer (status copied). For the held-out system, the script also gives the
score that its conversations with a budget hit would have if they scored like its other conversations of the same
subcategory, by mode and question type.

Run, from the root of the code: python -m analysis.paper.crosscuts.operations --flat FLAT --questions-dir QUESTIONS_DIR
"""
import pandas as pd

from ..common import HELD_OUT, MODE_LABEL, MODES, parse_args, table_systems
from .common import load


def events(df, systems):
    """Budget hits, copied answers, SQL errors and timeouts per system."""
    print(f"# Events per system (main part, all modes; {len(df) // len(systems):,d} conversations per system)\n")
    print("| System | budget hit (conv.) | copied (conv.) | copied (turns) | SQL error | SQL timeout | no answer | EX failures that are errors or timeouts |")
    print("|---|---|---|---|---|---|---|---|")
    for s in systems:
        d = df[df["system"] == s]
        sol = d[d["solvable"]]
        fails = sol[sol["score"] == 0]
        n_turns = d["n_turns"].sum()
        no_ans = (~d["gave_sql"] & ~d["gave_fb"]).sum()
        print(f"| {s} | {d['budget_hit'].sum()} ({d['budget_hit'].mean()*100:.1f}%) | {d['copied'].sum()} ({d['copied'].mean()*100:.1f}%) | "
              f"{d['n_copied'].sum()}/{n_turns} ({d['n_copied'].sum()/n_turns*100:.1f}%) | {(d['ex_status']=='error').sum()} | {(d['ex_status']=='timeout').sum()} | "
              f"{no_ans} | {fails['ex_err'].sum()}/{len(fails)} ({fails['ex_err'].mean()*100:.1f}%) |")
    print()


def budget_counterfactual(d):
    """The held-out system's budget hits by mode and type, and its score if those conversations scored like its other conversations of the same subcategory."""
    print(f"# {HELD_OUT}: budget hits by mode and type, and the score it would have if those conversations scored like its other conversations on the same subcategory\n")
    for mode in MODES:
        for t in ["answerable", "ambiguous", "unanswerable"]:
            x = d[(d["mode"] == mode) & (d["type"] == t)]
            hit = x["budget_hit"]
            sub_mean = x[~hit].groupby(["dataset", "sub"])["score"].mean()
            cf = x.apply(lambda r: sub_mean.get((r["dataset"], r["sub"]), r["score"]) if r["budget_hit"] else r["score"], axis=1)
            print(f"{MODE_LABEL[mode]} {t}: hits {hit.sum()}/{len(x)} ({hit.mean()*100:.1f}%), score {x['score'].mean()*100:.1f}, "
                  f"counterfactual {cf.mean()*100:.1f} ({(cf.mean()-x['score'].mean())*100:+.1f})")
    # The same, with answerable and ambiguous questions together (EX, as the paper reports it).
    for mode in MODES:
        x = d[(d["mode"] == mode) & (d["type"] != "unanswerable")]
        hit = x["budget_hit"]
        sub_mean = x[~hit].groupby(["dataset", "sub"])["score"].mean()
        cf = x.apply(lambda r: sub_mean.get((r["dataset"], r["sub"]), r["score"]) if r["budget_hit"] else r["score"], axis=1)
        print(f"{MODE_LABEL[mode]} answerable and ambiguous: hits {hit.sum()}/{len(x)} ({hit.mean()*100:.1f}%), "
              f"score {x['score'].mean()*100:.1f}, counterfactual {cf.mean()*100:.1f} ({(cf.mean()-x['score'].mean())*100:+.1f})")
    print()


def errors_and_ex(df, systems):
    """Error rate, EX and copied answers per system, and their correlation over the systems."""
    rows = []
    for s in systems:
        sol = df[(df["system"] == s) & df["solvable"]]
        rows.append((s, sol["ex_err"].mean() * 100, sol["score"].mean() * 100, sol["copied"].mean() * 100))
    t = pd.DataFrame(rows, columns=["system", "err", "ex", "copied"])
    print(t.round(1).to_string(index=False))
    print(f"Pearson r over the {len(systems)} systems: error rate vs EX {t['err'].corr(t['ex']):.2f}; copied vs EX {t['copied'].corr(t['ex']):.2f}")


def main(argv=None):
    args = parse_args(argv, writes=False)
    df = load(args.flat, args.questions_dir)
    systems = table_systems(df["system"])
    df["solvable"] = df["type"] != "unanswerable"
    events(df, systems)
    budget_counterfactual(df[df["system"] == HELD_OUT])
    errors_and_ex(df, systems)


if __name__ == "__main__":
    main()
