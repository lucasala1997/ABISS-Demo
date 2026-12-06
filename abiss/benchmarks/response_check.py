"""The benchmark's check of every system response.

Our adapter forces the copy of a tested system's answer into exactly one allowed action
(agents/prompts/system_response_prompt.py). The benchmark cannot force the format of
other implementations, so it checks every response it receives, whatever produced it. A
response without exactly one valid action is a failed turn: the conversation ends without
an answer and scores as an unusable answer. The benchmark records the result under
"one_action".
"""
from dataset_dataclasses.benchmark import SystemResponse


# The action fields of a response, in the order of the prompt's JSON template
ACTION_FIELDS: tuple[str, ...] = ("system_question", "system_sql", "system_feedback")

# Texts that a model writes into a field it does not use. They are not an action, so they
# count as empty, like blank text.
EMPTY_LIKE_TEXTS: frozenset[str] = frozenset({"none", "null"})


def is_empty_like(value: str | None) -> bool:
    """Return True for a field value that holds no action: None, blank text, or "None" or "null" in any case."""
    if value is None:
        return True
    text = value.strip()
    return text == "" or text.lower() in EMPTY_LIKE_TEXTS


def filled_action_fields(response: SystemResponse) -> list[str]:
    """Return the action fields of a response that hold an action, in template order."""
    return [name for name in ACTION_FIELDS if not is_empty_like(getattr(response, name))]


def one_action_problems(response: SystemResponse, is_final_turn: bool) -> list[str]:
    """The problems of a response: exactly one action, and a clarification question only before the final turn.

    Empty-like text counts as an empty field, so {"system_question": "None",
    "system_sql": "SELECT 1"} holds one action, the SQL. An empty list means that the
    response passes.
    """
    filled = filled_action_fields(response)
    problems: list[str] = []
    if not filled:
        problems.append("no action: every field is empty")
    elif len(filled) > 1:
        problems.append(f"{len(filled)} actions: {', '.join(filled)}")
    if is_final_turn and "system_question" in filled:
        problems.append("a clarification question on the final turn")
    return problems
