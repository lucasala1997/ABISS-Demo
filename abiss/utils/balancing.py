"""Balanced sampling of the benchmark questions.

Balancing keeps the same number of questions in every group, normally every subcategory.
The two meanings of an ambiguous question share an ambiguity_group_id and are
drawn together as one pair, so that both meanings of every evaluated ambiguous question are
present. The count per group is therefore even: a pair adds two questions.
Within a group the draw goes round the databases, so that every group has nearly the same
mix of databases and a difference between two subcategories is not a difference between
their databases. Used by do_interaction.py.
"""
from collections import defaultdict
from collections.abc import Callable, Hashable
import random

from dataset_dataclasses.question import Question, EXPECTED_GROUP_SIZE, group_id_of


# Seed of the balancing draw. It is separate from the sampling seed of the
# models, so that every launch of a dataset evaluates the same questions.
BALANCE_SEED = 42

def _draw_units(questions: list[Question], group: Hashable) -> list[list[Question]]:
    """Split one group's questions into draw units: whole pairs, or single questions.

    Raises:
        ValueError: If a pair does not have exactly two questions, or if the group mixes
            pairs and single questions, because then no even count can keep every pair whole.
    """
    pairs: dict[str, list[Question]] = defaultdict(list)
    units: list[list[Question]] = []
    for question in questions:
        pair = group_id_of(question)
        if pair is None:
            units.append([question])
            continue
        if pair not in pairs:
            units.append(pairs[pair])  # the unit fills as its questions arrive
        pairs[pair].append(question)

    incomplete = sorted(pair for pair, members in pairs.items() if len(members) != EXPECTED_GROUP_SIZE)
    if incomplete:
        raise ValueError(f"Balancing group {group}: the ambiguity groups {incomplete} do not have exactly "
                         f"{EXPECTED_GROUP_SIZE} questions, so they cannot be drawn as pairs.")
    if pairs and len(pairs) != len(units):
        raise ValueError(f"Balancing group {group} mixes {len(pairs)} pairs with {len(units) - len(pairs)} "
                         f"questions without an ambiguity group, so no even count keeps every pair whole.")
    return units


def _draw_round_the_databases(units: list[list[Question]], unit_count: int,
                              rng: random.Random) -> list[list[Question]]:
    """Draw unit_count units, one from each database in turn.

    Each database's units are shuffled, the databases are put in a shuffled order, and the
    draw takes the next unit of each database in that order, round after round, until it has
    unit_count units. A database without units left is skipped, so a small database does not
    shorten the group. Both shuffles use rng, the databases in sorted order, so the same seed
    and the same input give the same units. A unit belongs to the database of its first
    question; the two meanings of a pair share their database.
    """
    by_database: dict[str, list[list[Question]]] = defaultdict(list)
    for unit in units:
        by_database[unit[0].db_id].append(unit)
    databases = sorted(by_database)
    for database in databases:
        rng.shuffle(by_database[database])
    rng.shuffle(databases)
    queues = [by_database[database] for database in databases]
    drawn: list[list[Question]] = []
    position = [0] * len(queues)
    while len(drawn) < unit_count:
        for index, queue in enumerate(queues):
            if position[index] < len(queue) and len(drawn) < unit_count:
                drawn.append(queue[position[index]])
                position[index] += 1
    return drawn


def balance_questions(questions: list[Question],
                      key_fn: Callable[[Question], Hashable],
                      seed: int = BALANCE_SEED,
                      cap: int | None = None) -> list[Question]:
    """Downsample the questions so that every group (defined by key_fn) has the same even count.

    The smallest group sets the count, rounded down to an even
    number, and an optional cap lowers it further, for example to compare two question
    sets at the same size. Each group draws whole pairs, or single
    questions when it has no pairs, one from each database in turn
    (_draw_round_the_databases), with one seeded random generator over the groups
    in sorted order. A group at the count keeps its order.

    Args:
        questions: The questions, in the order of their files.
        key_fn: Returns the group of a question, for example its subcategory.
        seed: The seed of the draw.
        cap: Optional maximum number of questions per group. It must be even.

    Returns:
        The kept questions, group by group in sorted group order.

    Raises:
        ValueError: If the cap is not a positive even number, if a group cannot be split
            into whole pairs (see _draw_units), or if the count would be zero.
    """
    if cap is not None and (cap < EXPECTED_GROUP_SIZE or cap % EXPECTED_GROUP_SIZE != 0):
        raise ValueError(f"The balancing cap must be a positive even number, so that every pair stays whole"
                         f", got {cap}")

    by_group: dict[Hashable, list[Question]] = defaultdict(list)
    for question in questions:
        by_group[key_fn(question)].append(question)
    if not by_group:
        raise ValueError("There are no questions to balance: the selection before balancing (for example "
                         "--db_ids or the removal of references that read the clock) left none.")
    units_by_group = {group: _draw_units(members, group) for group, members in by_group.items()}

    smallest = min(len(members) for members in by_group.values())
    target_count = smallest - smallest % EXPECTED_GROUP_SIZE
    if cap is not None:
        target_count = min(target_count, cap)
    if target_count == 0:
        raise ValueError(f"The smallest balancing group has {smallest} question(s), fewer than one pair.")

    rng = random.Random(seed)
    balanced: list[Question] = []
    for group in sorted(units_by_group.keys()):
        units = units_by_group[group]
        unit_count = target_count // len(units[0])
        if len(units) > unit_count:
            units = _draw_round_the_databases(units, unit_count, rng)
        balanced.extend(question for unit in units for question in unit)
    return balanced


# -- Key functions -----------------------------------------------------------

def category_key_from_dataclass(q: Question) -> tuple[str, str | None]:
    """Extract the (name, subname) key of the question's subcategory."""
    return (q.category.get_name(), q.category.get_subname())


def group_key_from_dataclass(q: Question) -> str:
    """Extract the question type: Answerable, Ambiguous or Unanswerable."""
    if q.category.is_answerable():
        return "Answerable"
    elif q.category.is_solvable():
        return "Ambiguous"
    else:
        return "Unanswerable"
