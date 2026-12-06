"""How the simulated user's council runs its members: model by model, chunk by chunk, each distinct request once.

A step's stage runs one member at a time, so that two members never share the GPUs, and
each member works through the step's turns in chunks. After each chunk the user's state
records where the stage stands (UserCouncilState.stage, model_index, next_chunk_start), and
the caller saves it, so that a stopped step resumes at its next chunk (run_model_major). A
member without work in a stage is not loaded, and the member that labels last stays loaded
for the answers (HeldModel). Within one step a member answers each distinct request once,
and every turn with that request gets a copy of its record (SharedRequests).

The rules of the simulated user, which label wins and which member answers, are in
users/simulated_user.py.
"""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Callable

from models.model import Model
from models.parallel import can_overlap, map_models

if TYPE_CHECKING:
    from users.simulated_user import UserCouncilState


# Usage-log stage of each council stage's model loads: the stage of its first call
LOAD_LOG_STAGES: dict[str, str] = {
    "labelling": "user_label",
    "answering": "user_answer",
}


class HeldModel:
    """One council member kept loaded from the end of one stage into the next.

    The member that labels last is still loaded when the labels are final, and the answers
    start with it, so the step does not load it twice. Holding a member never loads it:
    it is held only while it is loaded, and it is released before another member loads,
    so that two members never share the GPUs.
    """

    def __init__(self) -> None:
        self.model: Model | None = None
        self._stack: ExitStack | None = None

    def hold(self, model: Model) -> None:
        """Keep model loaded after its stage."""
        self.release()
        stack = ExitStack()
        stack.enter_context(model.keep_alive())
        self.model, self._stack = model, stack

    def release_unless(self, model: Model) -> None:
        """Release the held member before another member loads."""
        if self.model is not None and self.model is not model:
            self.release()

    def release(self) -> None:
        if self._stack is not None:
            stack, self._stack, self.model = self._stack, None, None
            stack.close()


def request_key(prompt: str, *context: str) -> str:
    """Identify one request to a council member by its prompt and by what else decides its result.

    The key is a digest, so that a step keeps no second copy of its prompts.
    """
    return sha256("\0".join((prompt, *context)).encode("utf-8")).hexdigest()


class SharedRequests:
    """The turns of one step that send the same request to the council.

    A member answers each distinct request once in a step. The first turn of a request that
    the member has not answered yet is sent, and every other turn with that request gets a
    deep copy of the member's record, so that each turn keeps its own record. The records live
    in the step's state, and the keys follow from the conversations, so the sharing reaches
    across chunks and across a resume.
    """

    def __init__(self, keys: list[str | None]) -> None:
        """keys: per pending turn, the key of its request (request_key), or None for a turn without one."""
        self.keys = keys
        self._turns: dict[str, list[int]] = {}
        for pending_pos, key in enumerate(keys):
            if key is not None:
                self._turns.setdefault(key, []).append(pending_pos)

    def answered(self, records: list[list[dict[str, Any] | None]], pending_pos: int,
                 model_idx: int) -> dict[str, Any] | None:
        """This member's record on a turn with the same request as this turn, if one exists."""
        key = self.keys[pending_pos]
        for other in self._turns.get(key, []) if key is not None else []:
            if records[other][model_idx] is not None:
                return records[other][model_idx]
        return None

    def to_send(self, records: list[list[dict[str, Any] | None]], pending_positions: list[int],
                model_idx: int) -> list[int]:
        """The turns whose request goes to this member: per request that it has not answered, the first turn."""
        sent: set[str] = set()
        turns: list[int] = []
        for pending_pos in pending_positions:
            key = self.keys[pending_pos]
            if records[pending_pos][model_idx] is not None:
                continue
            if key is not None and (key in sent or self.answered(records, pending_pos, model_idx) is not None):
                continue
            if key is not None:
                sent.add(key)
            turns.append(pending_pos)
        return turns

    def share(self, records: list[list[dict[str, Any] | None]], pending_positions: list[int],
              model_idx: int) -> list[int]:
        """Give each of these turns without a record of this member a copy of the member's record on its request.

        Returns the turns that got a copy.
        """
        copied: list[int] = []
        for pending_pos in pending_positions:
            if records[pending_pos][model_idx] is None:
                record = self.answered(records, pending_pos, model_idx)
                if record is not None:
                    records[pending_pos][model_idx] = deepcopy(record)
                    copied.append(pending_pos)
        return copied


def run_model_major(
    models: list[Model],
    stage: str,
    state: "UserCouncilState",
    pending_count: int,
    chunk_size: int,
    run_chunk: Callable[[Model, int, list[int]], None],
    on_progress: Callable[["UserCouncilState"], None] | None,
    has_work: Callable[[int], bool] | None = None,
    order: list[int] | None = None,
    held: HeldModel | None = None,
    hold_last: bool = False,
) -> None:
    """Run one stage model by model and chunk by chunk, saving progress after each chunk.

    Args:
        has_work: Tells whether a member has anything to do in this stage. A member
            without work is not loaded, which saves minutes for a 120B model; its place
            in the saved progress moves on as for a member that has finished.
        order: The members' indices in the order in which they run, the council order
            by default. state.model_index is a position in this order.
        held: The member kept loaded from the previous stage, if any. It is released
            before another member loads, and a member that is held loads no second time.
        hold_last: Keep the last member of the order loaded after the stage, in held.
    """
    order = list(range(len(models))) if order is None else order
    if (state.model_index == 0 and state.next_chunk_start == 0 and len(order) > 1
            and can_overlap([models[model_idx] for model_idx in order])):
        # Every engine stays awake (models.parallel): the members run their chunks at once, each member its own
        # turns, and the progress is saved once, as after the last member. No member needs holding.
        if held is not None:
            held.release()

        def run_member(model_idx: int) -> None:
            if has_work is None or has_work(model_idx):
                model = models[model_idx]
                with model.log_tag(LOAD_LOG_STAGES[stage]), model.keep_alive():
                    for start in range(0, pending_count, chunk_size):
                        run_chunk(model, model_idx, list(range(start, min(start + chunk_size, pending_count))))

        map_models(run_member, order)
        state.stage = stage
        state.model_index = len(order) - 1
        state.next_chunk_start = pending_count
        if on_progress is not None:
            on_progress(state)
        return
    for position in range(state.model_index, len(order)):
        model_idx = order[position]
        model = models[model_idx]
        start_offset = state.next_chunk_start if position == state.model_index else 0
        # The load is tagged with the stage of the work that follows, so that the
        # usage log can attribute the council's load time
        if has_work is None or has_work(model_idx):
            if held is not None:
                held.release_unless(model)
            with model.log_tag(LOAD_LOG_STAGES[stage]), model.keep_alive():
                for start in range(start_offset, pending_count, chunk_size):
                    pending_positions = list(range(start, min(start + chunk_size, pending_count)))
                    run_chunk(model, model_idx, pending_positions)

                    next_start = start + len(pending_positions)
                    if next_start < pending_count:
                        state.stage = stage
                        state.model_index = position
                        state.next_chunk_start = next_start
                        if on_progress is not None:
                            on_progress(state)
                if held is not None and hold_last and position == len(order) - 1:
                    held.hold(model)

        if position + 1 < len(order):
            state.stage = stage
            state.model_index = position + 1
            state.next_chunk_start = 0
            if on_progress is not None:
                on_progress(state)


def start_stage(stage: str, state: "UserCouncilState",
                on_progress: Callable[["UserCouncilState"], None] | None) -> None:
    """Move the state to the first chunk of the first model of a stage and save it."""
    state.stage = stage
    state.model_index = 0
    state.next_chunk_start = 0
    if on_progress is not None:
        on_progress(state)
