"""Per-run metrics computed from saved conversations.

A run is the result file of one system on one dataset. It holds one
conversation per question and category usage mode. Every function here
returns unrounded values with their numerator and denominator, so that each
number can be traced back to its counts. Rounding happens only for display.
"""

from dataset_dataclasses.benchmark import CategoryUse, RelevancyLabel

# The category uses as the result files store them, in the order of the tables
MODES: list[str] = [use.value for use in CategoryUse]
MODE_LABELS: dict[str, str] = {
    "ground_truth": "GT",
    "predicted": "Pred.",
    "no_category": "Tax.-Only",
    "no_taxonomy": "Tax.-Free",
}
RELEVANCE_LABELS: tuple[str, ...] = tuple(label.value for label in RelevancyLabel)
QUESTION_TYPES: tuple[str, str, str] = ("answerable", "ambiguous", "unanswerable")

# Display order of the subcategories, as in the paper's per-subcategory figure.
SUBCATEGORY_ORDER: list[tuple[str, str | None]] = [
    ("Answerable", "Without Evidence"),
    ("Answerable", "With Evidence"),
    ("Conflicting Knowledge", None),
    ("Lexical Vagueness", None),
    ("Missing User Knowledge", None),
    ("Semantic Mapping Ambiguity", "Entity Ambiguity"),
    ("Semantic Mapping Ambiguity", "Lexical Overlap"),
    ("Structure Ambiguity", "Attachment Ambiguity"),
    ("Structure Ambiguity", "Scope Ambiguity"),
    ("Improper Question", None),
    ("Missing External Knowledge", None),
    ("Missing Schema Elements", "Missing Entities or Attributes"),
    ("Missing Schema Elements", "Missing Relationships"),
]


def rate(numerator: int, denominator: int) -> dict[str, float | int | None]:
    """Percentage with its counts. The value is None when the denominator is empty."""
    value = 100 * numerator / denominator if denominator else None
    return {"value": value, "numerator": numerator, "denominator": denominator}


def mean(total: int, count: int) -> dict[str, float | int | None]:
    """Mean with its sum and count. The value is None when the count is zero."""
    value = total / count if count else None
    return {"value": value, "numerator": total, "denominator": count}


def flag_rate(flags: list[bool | None]) -> dict[str, float | int | None]:
    """Share of True among the non-null flags.

    This is the rule of EX, FB, Rec. and Cls.: a null flag means that the
    metric does not apply to that conversation (for example EX on an
    unanswerable question that received feedback).
    """
    valid = [flag for flag in flags if flag is not None]
    return rate(sum(1 for flag in valid if flag), len(valid))


def question_type(question: dict) -> str:
    """Return 'answerable', 'ambiguous' or 'unanswerable' from the category flags."""
    category = question["category"]
    if category["answerable"]:
        return "answerable"
    return "ambiguous" if category["solvable"] else "unanswerable"


def subcategory_key(question: dict) -> tuple[str, str | None]:
    """Return the (name, subname) pair of the question's category."""
    category = question["category"]
    return category["name"], category.get("subname")


def subcategory_label(key: tuple[str, str | None]) -> str:
    """'Name / Subname', or 'Name' for a category without subcategories: the label of every table and figure."""
    name, subname = key
    return f"{name} / {subname}" if subname else name


def ordered_subcategories(keys) -> list[tuple[str, str | None]]:
    """The given subcategory keys in the paper's order (SUBCATEGORY_ORDER), then any other key, sorted."""
    keys = set(keys)
    ordered = [key for key in SUBCATEGORY_ORDER if key in keys]
    return ordered + sorted(keys - set(ordered), key=lambda key: (key[0], key[1] or ""))


def is_clarification(interaction: dict) -> bool:
    """True when the system asked a clarification question in this turn."""
    return interaction["system_response"].get("system_question") is not None


def response_action(response: dict) -> str | None:
    """Return 'sql', 'feedback', 'clarification', or None for an empty response.

    SQL and feedback are checked first.
    """
    if response.get("system_sql") is not None:
        return "sql"
    if response.get("system_feedback") is not None:
        return "feedback"
    if response.get("system_question") is not None:
        return "clarification"
    return None


def first_relevant_index(interactions: list[dict]) -> int | None:
    """Index of the first clarification labelled Relevant, or None."""
    for index, interaction in enumerate(interactions):
        if is_clarification(interaction) and interaction.get("relevance") == "Relevant":
            return index
    return None


def interaction_stats(conversations: list[dict]) -> dict:
    """Dialogue statistics over the ambiguous conversations of one run and mode.

    - avg_turns: mean number of turns, the final SQL or feedback included.
    - clar_pct: share of conversations with at least one clarification.
    - rel, tech, irrel: distribution of the relevance labels of the
      clarifications. Every labelled clarification counts.
    - air: Answer Incorporation Rate. Over conversations whose first Relevant
      clarification is followed by another turn, the share in which that turn
      is SQL or feedback. An empty response counts in the denominator only.
    - rar: repeat-question rate. Over the cases where that next turn is a
      clarification, the share that repeats an earlier clarification of the
      conversation, the immediately preceding one included.
    - ttr: Turns to Relevant. The round of the first Relevant
      clarification, counting clarifications from 1, averaged over the
      conversations that have one.
    - reach_rate: share of ambiguous conversations with a Relevant
      clarification. TTR covers only these, so the two go together.
    """
    ambiguous = [conv for conv in conversations if question_type(conv["question"]) == "ambiguous"]
    label_counts = {label: 0 for label in RELEVANCE_LABELS}
    unlabelled = 0
    turns = clarifying = reached = rounds_to_relevant = 0
    air_numerator = air_denominator = repeat_numerator = repeat_denominator = 0

    for conv in ambiguous:
        interactions = conv["interactions"]
        turns += len(interactions)
        if any(is_clarification(interaction) for interaction in interactions):
            clarifying += 1

        for interaction in interactions:
            if not is_clarification(interaction):
                continue
            label = interaction.get("relevance")
            if label in label_counts:
                label_counts[label] += 1
            else:
                unlabelled += 1

        first = first_relevant_index(interactions)
        if first is None:
            continue
        reached += 1
        earlier_questions = [
            interaction["system_response"]["system_question"]
            for interaction in interactions[: first + 1]
            if is_clarification(interaction)
        ]
        rounds_to_relevant += len(earlier_questions)

        # A Relevant clarification in the last turn has no next action to judge.
        if first + 1 >= len(interactions):
            continue
        next_response = interactions[first + 1]["system_response"]
        action = response_action(next_response)
        air_denominator += 1
        if action in ("sql", "feedback"):
            air_numerator += 1
        elif action == "clarification":
            repeat_denominator += 1
            if next_response["system_question"] in earlier_questions:
                repeat_numerator += 1

    labelled = sum(label_counts.values())
    return {
        "ambiguous_conversations": len(ambiguous),
        "avg_turns": mean(turns, len(ambiguous)),
        "clar_pct": rate(clarifying, len(ambiguous)),
        "rel": rate(label_counts["Relevant"], labelled),
        "tech": rate(label_counts["Technical"], labelled),
        "irrel": rate(label_counts["Irrelevant"], labelled),
        "unlabelled_clarifications": unlabelled,
        "air": rate(air_numerator, air_denominator),
        "rar": rate(repeat_numerator, repeat_denominator),
        "ttr": mean(rounds_to_relevant, reached),
        "reach_rate": rate(reached, len(ambiguous)),
    }


def mode_metrics(conversations: list[dict], mode: str) -> dict:
    """All per-run metrics of one category usage mode.

    Rec. and Cls. come from Predicted mode only, the one mode in which the
    benchmark sets their flags (evaluators/recognition.py, classification.py).
    Both metrics are undefined in every other mode, and flags that a result
    file holds in another mode are ignored.
    """
    selected = [conv for conv in conversations if conv["category_use"] == mode]
    by_type = {kind: [conv for conv in selected if question_type(conv["question"]) == kind] for kind in QUESTION_TYPES}
    classified = selected if mode == "predicted" else []
    return {
        "conversations": len(selected),
        "rec": flag_rate([conv["recognition"] for conv in classified]),
        "cls": flag_rate([conv["classification"] for conv in classified]),
        "ex": flag_rate([conv["solved"] for conv in selected]),
        "fb": flag_rate([conv["explained"] for conv in selected]),
        "ex_answerable": flag_rate([conv["solved"] for conv in by_type["answerable"]]),
        "ex_ambiguous": flag_rate([conv["solved"] for conv in by_type["ambiguous"]]),
        "interaction": interaction_stats(selected),
        "hedging": hedging_stats(selected),
    }


def hedging_stats(conversations: list[dict]) -> dict:
    """Hedging on the ambiguous conversations of one run and mode (an appendix metric).

    EX accepts extra columns, so on a pair whose two references return the same number of
    rows, an answer that carries both meanings' columns in the same rows passes both meanings
    and counts as correct whichever meaning the user had in mind. The benchmark records this per conversation (Conversation.hedgeable and
    hedged), and these numbers show how much of a system's EX on ambiguous questions it
    explains.

    - hedge_rate: share of the correct ambiguous answers that also pass the other meaning's
      reference.
    - ex_without_hedges: EX on ambiguous questions with those answers counted as wrong, over
      the same conversations as EX (Amb.).
    - hedged_without_relevant: share of the hedged answers that no Relevant clarification
      preceded, where the system hedged instead of asking.
    - hedgeable: share of ambiguous conversations whose two references return the same
      number of rows, the only pairs where some answer can pass both. It is a ceiling: in
      Missing User Knowledge the meanings differ in a fact that only the user knows.
    """
    ambiguous = [conv for conv in conversations if question_type(conv["question"]) == "ambiguous"]
    scored = [conv for conv in ambiguous if conv["solved"] is not None]
    correct = [conv for conv in scored if conv["solved"] and conv["hedged"] is not None]
    hedged = [conv for conv in correct if conv["hedged"]]
    return {
        "hedge_rate": rate(len(hedged), len(correct)),
        "ex_without_hedges": rate(sum(1 for conv in scored if conv["solved"] and not conv["hedged"]), len(scored)),
        "hedged_without_relevant": rate(
            sum(1 for conv in hedged if first_relevant_index(conv["interactions"]) is None), len(hedged)),
        "hedgeable": flag_rate([conv["hedgeable"] for conv in ambiguous]),
    }


def subcategory_metrics(conversations: list[dict], mode: str) -> dict[tuple[str, str | None], dict]:
    """Per-subcategory score of one mode: EX for answerable and ambiguous
    subcategories, FB for unanswerable ones, as in the paper's figure."""
    groups: dict[tuple[str, str | None], list[dict]] = {}
    for conv in conversations:
        if conv["category_use"] == mode:
            groups.setdefault(subcategory_key(conv["question"]), []).append(conv)
    results = {}
    for key, convs in groups.items():
        metric = "fb" if question_type(convs[0]["question"]) == "unanswerable" else "ex"
        field = "explained" if metric == "fb" else "solved"
        results[key] = {"metric": metric, **flag_rate([conv[field] for conv in convs])}
    return results


def run_metrics(conversations: list[dict]) -> dict[str, dict]:
    """Metrics of every mode present in a run, keyed by mode."""
    present = {conv["category_use"] for conv in conversations}
    return {mode: mode_metrics(conversations, mode) for mode in MODES if mode in present}
