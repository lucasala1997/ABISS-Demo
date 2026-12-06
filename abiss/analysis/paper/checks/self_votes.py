"""Do the council models vote more favourably for their own system? (Appendix I)

For each council model M and each simulated-user label vote of the main benchmark run, the script compares M's vote
when M's own model is the tested system ("own") with its votes on the other systems ("others"). The label
Relevant is the favourable one, because the system then gets the hidden knowledge. M's vote decides whether
the label is Relevant when the two other members disagree and one of them votes Relevant: the majority rule
gives Irrelevant on a 1-1-1 tie, so on any other split no vote of M makes the label Relevant. This rule needs a
council of three, and the script stops for label votes from a council of another size. The script reports how
often M votes Relevant when its vote decides. For each member it also estimates how many of its own system's
turns would get another label if M decided on its own system at its rate on the others: the deciding votes on
its own system times the difference of the two rates. For the feedback grades, a vote to accept is the
favourable one, and the script reports the share of favourable votes, own and others. The size of the council
and of the graders is the largest number of votes on one turn or grade of a tracking file. Turns that get a
fixed sentence, and turns and grades with fewer votes than that size, are left out.

Usage, from the root of the code:
    python -m analysis.paper.checks.self_votes --tracking RESULTS/main_*_council_tracking.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def member(model_name: str) -> str:
    return Path(model_name).name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tracking", nargs="+", required=True, help="Council-tracking files of the main benchmark run")
    args = parser.parse_args(argv)
    counts: dict[tuple, Counter] = defaultdict(Counter)
    for path in args.tracking:
        tracking = json.loads(Path(path).read_text())
        council = max((len(vote["label_records"]) for vote in tracking["relevancy_votes"]), default=0)
        if council not in (0, 3):
            raise ValueError(f"{path}: the label votes come from a council of {council}, and the rule for a "
                             f"deciding vote needs a council of three")
        graders = max((len(grade["votes"]) for grade in tracking["feedback_votes"]), default=0)
        for vote in tracking["relevancy_votes"]:
            if vote.get("fixed_refusal") or len(vote["label_records"]) != council:
                continue
            records = vote["label_records"]
            for i, record in enumerate(records):
                others = [other["label"] for j, other in enumerate(records) if j != i]
                key = ("label", member(record["model_name"]), "own" if record.get("is_tested_system") else "others")
                counts[key]["votes"] += 1
                if others[0] != others[1] and "Relevant" in others:
                    counts[key]["decisive"] += 1
                    counts[key]["decisive_favourable"] += record["label"] == "Relevant"
        for grade in tracking["feedback_votes"]:
            if len(grade["votes"]) != graders:
                continue
            for record in grade["votes"]:
                key = ("grade", member(record["model_name"]), "own" if record.get("is_tested_system") else "others")
                counts[key]["votes"] += 1
                counts[key]["favourable"] += bool(record["vote"])
    share = lambda a, b: 100 * a / b if b else float("nan")
    rate = lambda a, b: a / b if b else float("nan")
    members = sorted({key[1] for key in counts})
    print("Label votes that decide whether the label is Relevant, share for Relevant (own system vs others):")
    for name in members:
        own, others = counts[("label", name, "own")], counts[("label", name, "others")]
        print(f"  {name}: {share(own['decisive_favourable'], own['decisive']):.0f}% of {own['decisive']} vs "
              f"{share(others['decisive_favourable'], others['decisive']):.0f}% of {others['decisive']}")
        excess = own["decisive"] * (rate(own["decisive_favourable"], own["decisive"])
                                    - rate(others["decisive_favourable"], others["decisive"]))
        print(f"    turns of its own system that would get another label at its rate on the others: "
              f"{excess:.1f} of {own['votes']:,} ({own['decisive_favourable']} of {own['decisive']} against "
              f"{others['decisive_favourable']} of {others['decisive']})")
    print("Feedback grades to accept (own system vs others):")
    for name in members:
        own, others = counts[("grade", name, "own")], counts[("grade", name, "others")]
        print(f"  {name}: {share(own['favourable'], own['votes']):.1f}% of {own['votes']:,} vs "
              f"{share(others['favourable'], others['votes']):.1f}% of {others['votes']:,}")


if __name__ == "__main__":
    main()
