"""Keeping the meanings of an ambiguous question together.

Every ambiguous category yields two objects per generated question, one per
meaning, with a shared ambiguity_group_id. The paper describes them as one
ambiguous question with two meanings, so after each validation stage a group that
lost a member is removed as a whole.
"""
from collections import Counter
import logging
from dataset_dataclasses.question import EXPECTED_GROUP_SIZE, Question, group_id_of
from dataset_dataclasses.council_tracking import EVENT_GROUP_PARTNER_REMOVED, StageEvent

logger = logging.getLogger(__name__)

def judgment_units(questions: list[Question]) -> list[list[int]]:
    """Group the questions into the units that a stage judges as one: the meanings of
    an ambiguous question form one unit, and every other question is a unit of its own.

    Returns:
        The indices of each unit's members, the units in the order of their first member.
    """
    units: dict[object, list[int]] = {}
    for i, question in enumerate(questions):
        group_id = group_id_of(question)
        units.setdefault(group_id if group_id is not None else ("single", i), []).append(i)
    return list(units.values())


def incomplete_group_ids(questions: list[Question]) -> set[str]:
    """Return the ambiguity groups that do not have exactly EXPECTED_GROUP_SIZE members."""
    sizes = Counter(group_id_of(q) for q in questions if group_id_of(q) is not None)
    return {group_id for group_id, size in sizes.items() if size != EXPECTED_GROUP_SIZE}


def drop_incomplete_groups(questions: list[Question],
                           questions_before: list[Question],
                           stage_name: str) -> tuple[list[Question], list[StageEvent]]:
    """Remove every member of an ambiguity group that lost a member, and record why.

    Args:
        questions: The questions kept after a stage.
        questions_before: The questions given to the stage, to tell whether the partner
            was removed by this stage or was already missing before it.
        stage_name: The stage, named in the removal records.

    Returns:
        The kept questions in their order, and one event per removed question.
    """
    incomplete = incomplete_group_ids(questions)
    if not incomplete:
        return questions, []
    kept_ids = {id(q) for q in questions}
    removed_by_stage = {group_id_of(q) for q in questions_before
                        if group_id_of(q) in incomplete and id(q) not in kept_ids}

    kept: list[Question] = []
    events: list[StageEvent] = []
    for question in questions:
        group_id = group_id_of(question)
        if group_id not in incomplete:
            kept.append(question)
            continue
        if group_id in removed_by_stage:
            detail = f"its other interpretation was removed by {stage_name}"
        else:
            detail = f"the group had a wrong number of interpretations before {stage_name}"
        events.append(StageEvent.for_question(EVENT_GROUP_PARTNER_REMOVED, question, detail=detail))
    logger.info("[%s] Removed %d questions whose ambiguity group lost a member (%d groups)",
                stage_name, len(events), len(incomplete))
    return kept, events
