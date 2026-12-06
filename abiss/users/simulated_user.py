"""The simulated user: its council labels each clarification question, then one member answers it.

Labelling: every council member labels the clarification question (Relevant,
Technical or Irrelevant) and, for Technical, selects the SQL nodes it relates to.
The constraint of each request offers only that request's node IDs.
The label with the most votes wins, and a tie gives Irrelevant. A turn whose winning
label is Irrelevant gets its style's fixed sentence, with no answer call. The
Technical parts are the union of the nodes that the Technical voters selected.
A Technical turn whose parts give no reference line becomes Irrelevant and gets the same
fixed sentence.
Every member counts, also the model of the tested system that asked the question: its
label is only flagged with is_tested_system (RECUSAL_RULE).
Answering: under a Relevant or Technical final label, one council member answers. A
seeded draw orders the members of each turn (users.answer_draw), and the first answers.
Every answer goes through the answer checks, and a leaking answer is sampled again.
After three leaking tries the next member of the order answers, and when
every member leaked, the try with the fewest problems is used.

Every label and answer is the copy of the member's free answer into its format,
and every call follows the council's retry rule (Model.generate_batch_with_retries).
A failed copy or an empty answer is sampled again, up to three tries, and a label
or answer without a valid try stops the run. An answer shares its three tries between
failed copies and leaks.

Model loads: each stage runs model by model, and a member is loaded only when it has
work in the stage. The answers run the council backwards, so the member that labelled
last, which stays loaded, answers first, and a step does not load it twice.

Identical requests: within one step, a member answers each distinct label prompt once and
each distinct answer prompt once, and every turn with that prompt gets a copy of that
member's record (users/council_schedule.py). Two conversations of one step can hold the
same question, history and clarification question, for example the Ground Truth and the
Predicted conversation of a system that predicted the right category.
"""

from dataclasses import asdict, dataclass, field
import logging
import os
from typing import Any, Callable, cast

from pydantic import BaseModel

from db_datasets.column_descriptions import load_column_descriptions
from db_datasets.db_dataset import DBDataset
from models.model import AnswerTries, Model
from dataset_dataclasses.benchmark import Conversation, RelevancyLabel
from dataset_dataclasses.question import is_unanswerable
from dataset_dataclasses.council_tracking import (
    AnswerTryRecord,
    UserTurnRecord,
    UserAnswerRecord,
    UserLabelRecord,
    answer_try_records,
)
from users.answer_check import SchemaNames, find_leakage, schema_names_for
from users.council_schedule import HeldModel, SharedRequests, request_key, run_model_major, start_stage
from users.answer_draw import answerer_key, answerer_order
from users.sql_ast import SQLNode, parse_sql_to_nodes, format_nodes_as_nl, kept_out_on_answerable
from users.prompts.fixed_refusals import FIXED_REFUSALS
from users.prompts.user_label_prompt import (
    UserClassifySolvable,
    UserClassifyAnswerable,
    get_user_label_prompt_solvable,
    get_user_label_prompt_answerable,
    label_result,
    node_restricted_constraint,
)
from users.prompts.user_answer_prompt import (
    UserAnswerModel,
    get_user_answer_prompt_relevant,
    get_user_answer_prompt_technical,
)
from utils.model_configs import is_own_model, model_folder_name


logger = logging.getLogger(__name__)

@dataclass
class UserCouncilState:
    """Resumable state of one simulated-user step.

    Per conversation and council member, the labelling and answering records (label_records
    and answer_records) hold the dict form of UserLabelRecord and UserAnswerRecord, or None
    when the member has not answered (yet). In the answering, only the members that a turn asks have a record: the first of its
    drawn order, and a later one only after every earlier one's answer leaked. A turn whose
    final label is Irrelevant keeps no order and no answering record, because it gets its
    style's fixed sentence. The records are kept whole, with their tries, so that the
    final tracking files keep the simulator's diagnostics.

    An answering record holds every try of its member, failed copies and leaks, and
    the records of a chunk enter the state only after all their tries. So a checkpoint never
    holds part of a member's tries, and a resume asks only the members whose record a turn
    still lacks, with the same seeds. A chunk whose call raises, because an answer has no
    valid try or a request does not fit the context, leaves nothing in the state.
    Turns that send the same request hold copies of one record of the member.

    The cursor (model_index, next_chunk_start) matters only in the labelling. The answering starts
    its part again in every round of answers, which resets the cursor, so a resume in the answering
    finds its remaining work from the records alone.
    """
    stage: str
    model_index: int
    next_chunk_start: int
    pending_count: int
    model_names: list[str]
    label_records: list[list[dict[str, Any] | None]] = field(default_factory=list)
    final_labels: list[str | None] = field(default_factory=list)
    resolved_fragments: list[list[str] | None] = field(default_factory=list)
    # The drawn order of the council members of each turn, by index (users.answer_draw).
    # Empty for an Irrelevant turn.
    answer_orders: list[list[int]] = field(default_factory=list)
    answer_records: list[list[dict[str, Any] | None]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """The state as the benchmark's checkpoint saves it."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserCouncilState":
        """The state that a checkpoint saved with to_dict."""
        return cls(**data)

    @classmethod
    def empty(cls, pending_count: int, model_names: list[str]) -> "UserCouncilState":
        """State at the start of a step: nothing answered yet."""
        model_count = len(model_names)
        return cls(
            stage="labelling",
            model_index=0,
            next_chunk_start=0,
            pending_count=pending_count,
            model_names=model_names,
            label_records=[[None] * model_count for _ in range(pending_count)],
            final_labels=[None] * pending_count,
            resolved_fragments=[None] * pending_count,
            answer_orders=[[] for _ in range(pending_count)],
            answer_records=[[None] * model_count for _ in range(pending_count)],
        )


def _check_one_answer_per_prompt(model: Model, results: list[AnswerTries], prompts: list[str]) -> None:
    """Refuse a batch whose answers do not pair with its prompts, because the records would go to the wrong turns.

    Raises:
        ValueError: If the model returned another number of answers than prompts, for
            example because it samples several answers per prompt.
    """
    if len(results) != len(prompts):
        raise ValueError(f"The simulated user expects one answer per prompt, but {model.model_name} returned "
                         f"{len(results)} answers for {len(prompts)} prompts.")


def _answer_text(response: BaseModel | None) -> str | None:
    """The text of an answering record's answer, or None when it is missing or empty."""
    if response is None:
        return None
    text = UserAnswerModel.model_validate(response).answer.strip()
    return text or None


def _try_problems(answer_try: AnswerTryRecord) -> list[str]:
    """Every problem that the answer checks found in one try."""
    return [problem for result in answer_try.checks.values() for problem in cast(list[str], result["problems"])]


class SimulatedUser:
    """The simulated user: its council labels each clarification question, then answers it.

    agent_name is the user's name in the result files, the council's folder names joined by "+".
    """

    def __init__(self, db: DBDataset, models: list[Model], agent_name: str) -> None:
        self.db = db
        self.models = models
        self.agent_name: str = agent_name
        self._schema_cache: dict[str, SchemaNames] = {}
        # The dataset's column descriptions by database, for the reference lines
        self._column_descriptions_cache: dict[str, dict[str, dict[str, str]]] = {}

    @staticmethod
    def _chunk_size(chunk_size: int | None, total: int) -> int:
        """The chunk size to use: None, zero or a negative value gives total, one chunk for the whole step."""
        if chunk_size is None or chunk_size <= 0:
            return total
        return chunk_size

    def _schema_names(self, db_id: str) -> SchemaNames:
        """Table and column names of one database for the leakage check, read once per database."""
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = schema_names_for(self.db, db_id)
        return self._schema_cache[db_id]

    def _column_descriptions(self, db_id: str) -> dict[str, dict[str, str]]:
        """The dataset's column descriptions of one database, read once per database.

        They come from the files that the schema prompt reads (db_datasets/column_descriptions.py),
        and a database without them, as in Spider, has none, so its reference lines do not change.
        """
        if db_id not in self._column_descriptions_cache:
            self._column_descriptions_cache[db_id] = load_column_descriptions(
                os.path.dirname(self.db.db_path(db_id)))
        return self._column_descriptions_cache[db_id]

    def _apply_fixed_refusals(self, conversations: list[Conversation]) -> list[UserTurnRecord]:
        """Answer every clarification on an unanswerable question with its style's fixed sentence.

        No council member is called. The turns are marked as fixed refusals in the
        tracking so that an analysis of the simulator can report them apart. The sentence
        depends only on the style, so setting it again on a resume changes nothing. A
        council turn whose winning label is Irrelevant gets the same sentence after its
        labels (see _finalize_user_answers).
        """
        tracking: list[UserTurnRecord] = []
        for idx, conv in enumerate(conversations):
            if not is_unanswerable(conv.question):
                continue
            conv.interactions[-1].relevance = RelevancyLabel.IRRELEVANT
            conv.interactions[-1].user_response = FIXED_REFUSALS[conv.question.question_style]
            tracking.append(UserTurnRecord(
                question_index=idx,
                interaction_step=len(conv.interactions) - 1,
                per_model_labels=[],
                winning_label=RelevancyLabel.IRRELEVANT.value,
                unanimous=True,
                fixed_refusal=True,
            ))
        return tracking

    def _pending_conversation_indices(self, conversations: list[Conversation]) -> list[int]:
        """Conversations that need the council: answerable or solvable, and not answered yet."""
        return [
            idx
            for idx, conv in enumerate(conversations)
            if not is_unanswerable(conv.question) and conv.interactions[-1].user_response is None
        ]

    def _build_initial_state(self, pending_count: int) -> UserCouncilState:
        return UserCouncilState.empty(pending_count, [model.model_name for model in self.models])

    def _validate_state(self, state: UserCouncilState, pending_count: int) -> None:
        # By folder name, as the run's own resume check compares them, so that a resume after the
        # model folders moved continues
        expected_models = [model.model_name for model in self.models]
        if [model_folder_name(name) for name in state.model_names] != [model_folder_name(name) for name in expected_models]:
            raise ValueError(
                f"Council state model mismatch: saved={state.model_names}, current={expected_models}"
            )
        if state.pending_count != pending_count:
            raise ValueError(
                f"Council state conversation-count mismatch: saved={state.pending_count}, current={pending_count}"
            )

    # ------------------------------------------------------------------
    # Labelling: labels and SQL nodes
    # ------------------------------------------------------------------

    @staticmethod
    def _label_prompt(conversation: Conversation, nodes: list[SQLNode]) -> str:
        """The label prompt of one turn, which shows every node of its reference SQL."""
        if conversation.question.category.is_answerable():
            return get_user_label_prompt_answerable(conversation, nodes)
        return get_user_label_prompt_solvable(conversation, nodes)

    def _prepare_label_chunk(
        self,
        conversations: list[Conversation],
        nodes: list[list[SQLNode]],
    ) -> tuple[list[str], list[type[BaseModel]], list[type[UserClassifySolvable] | type[UserClassifyAnswerable]]]:
        """Build the label prompt, constraint and label format of each conversation.

        nodes holds the SQL nodes of each conversation's reference, parsed once per step.
        Each constraint offers only the IDs of its request's SQL nodes. On an
        answerable question it leaves out the nodes that name a column, a table
        or a filter, while the prompt still shows every node of the query.
        """
        prompts: list[str] = []
        constraints: list[type[BaseModel]] = []
        label_formats: list[type[UserClassifySolvable] | type[UserClassifyAnswerable]] = []

        for conv, conv_nodes in zip(conversations, nodes, strict=True):
            prompts.append(self._label_prompt(conv, conv_nodes))
            if conv.question.category.is_answerable():
                # The Technical fragments are the union of every Technical
                # voter's nodes, so one voter that named a column node would put the gold
                # column list into the answer. The copy cannot name such a node, nor a
                # filter node.
                node_ids = tuple(node.node_id for node in conv_nodes if not kept_out_on_answerable(node))
                constraints.append(node_restricted_constraint(UserClassifyAnswerable, node_ids))
                label_formats.append(UserClassifyAnswerable)
            else:
                node_ids = tuple(node.node_id for node in conv_nodes)
                constraints.append(node_restricted_constraint(UserClassifySolvable, node_ids))
                label_formats.append(UserClassifySolvable)

        return prompts, constraints, label_formats

    def _run_label_chunk(
        self,
        model: Model,
        model_idx: int,
        conversations: list[Conversation],
        pending_positions: list[int],
        pending_indices: list[int],
        state: UserCouncilState,
        system_models: list[str | None],
        requests: SharedRequests,
        nodes: list[list[SQLNode]],
    ) -> None:
        """Ask one council member for the labels of one chunk; nodes holds each pending turn's SQL nodes.

        Each label is the copy of the member's free answer into a constraint that offers
        only the request's node IDs. A label whose copy fails is sampled again,
        and a label without a valid try after three tries stops the run, so every
        member votes. The record keeps every try, and is_tested_system
        records whether the member is the model of the conversation's system. The flag does
        not change how the label counts (RECUSAL_RULE).

        The member labels each distinct label prompt of the step once: a turn
        whose prompt it already labelled gets a copy of that record, with the flag of its
        own system. requests holds the turns of each label prompt.
        """
        records = state.label_records
        to_send = requests.to_send(records, pending_positions, model_idx)
        if to_send:
            chunk_conversations = [conversations[pending_indices[pos]] for pos in to_send]
            prompts, constraints, label_formats = self._prepare_label_chunk(chunk_conversations,
                                                                          [nodes[pos] for pos in to_send])

            with model.log_tag("user_label"):
                results = model.generate_batch_with_retries(prompts, constraints)
            _check_one_answer_per_prompt(model, results, prompts)

            for pending_pos, result, label_format in zip(to_send, results, label_formats):
                label, node_ids = label_result(label_format, result.response)
                record = UserLabelRecord(model_name=model.model_name, label=label.value, node_ids=list(node_ids),
                                         tries=answer_try_records(result),
                                         is_tested_system=is_own_model(system_models[pending_indices[pending_pos]],
                                                                       model.model_name))
                records[pending_pos][model_idx] = asdict(record)

        copied = requests.share(records, pending_positions, model_idx)
        for pending_pos in copied:
            # share has just written a record for every copied turn, so none of these is None
            records[pending_pos][model_idx]["is_tested_system"] = is_own_model(  # type: ignore[index]
                system_models[pending_indices[pending_pos]], model.model_name)
        if copied:
            logger.info("Stage 'user_label': %d turns get %s's label of an identical prompt",
                        len(copied), model.model_name)

    @staticmethod
    def _winning_label(records: list[UserLabelRecord]) -> RelevancyLabel:
        """The majority rule over the given labels: the most frequent label wins, and a shared top count gives Irrelevant."""
        votes = {
            RelevancyLabel.RELEVANT: 0,
            RelevancyLabel.TECHNICAL: 0,
            RelevancyLabel.IRRELEVANT: 0,
        }
        for record in records:
            votes[RelevancyLabel(record.label)] += 1

        sorted_labels = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_count = sorted_labels[0]
        _, second_count = sorted_labels[1]
        if top_count == second_count:
            return RelevancyLabel.IRRELEVANT
        return top_label

    def _finalize_labels(
        self,
        conversations: list[Conversation],
        pending_indices: list[int],
        state: UserCouncilState,
        nodes: list[list[SQLNode]],
    ) -> None:
        """Decide each turn's final label from every member's label, its Technical parts, and its order of answerers.

        nodes holds each pending turn's SQL nodes, parsed once per step.

        A Technical winning label whose parts give no reference line gives the final label
        Irrelevant, so the conversation, the answering and the
        tracking all see an Irrelevant turn.
        """
        for pending_pos, conv_idx in enumerate(pending_indices):
            records = [
                UserLabelRecord.from_dict(record)
                for record in state.label_records[pending_pos]
                if record is not None
            ]
            # Every member votes, because a label without a valid try stops the run,
            # and every label counts, the tested system's own included (RECUSAL_RULE).
            # The majority rule decides: a shared top count gives Irrelevant, and an Irrelevant
            # turn gets its style's fixed sentence.
            final_label = self._winning_label(records)

            resolved_fragments: list[str] = []
            if final_label == RelevancyLabel.TECHNICAL:
                # The union of every Technical voter's nodes
                selected_ids = sorted({
                    node_id
                    for record in records
                    if record.label == RelevancyLabel.TECHNICAL.value
                    for node_id in record.node_ids
                })
                # An empty selection is allowed in each label, but then the turn has no reference line
                if selected_ids:
                    question = conversations[conv_idx].question
                    # Each line that names a column with its table shows its description
                    resolved_fragments = format_nodes_as_nl(nodes[pending_pos], set(selected_ids),
                                                            self._column_descriptions(question.db_id))
                if not resolved_fragments:
                    # Without a reference line an answer has nothing to describe, so the turn becomes
                    # Irrelevant and gets its style's fixed sentence. The records keep every member's
                    # label and nodes, and the tracking sets technical_without_node.
                    logger.info("Item %d of the step's batch: the Technical label gives no reference line (%s), so the turn is "
                                "Irrelevant and gets its style's fixed sentence", conv_idx,
                                "the selected nodes give no line" if selected_ids else
                                "the Technical label selects no SQL node")
                    final_label = RelevancyLabel.IRRELEVANT

            conversations[conv_idx].interactions[-1].relevance = final_label
            state.final_labels[pending_pos] = final_label.value
            state.resolved_fragments[pending_pos] = resolved_fragments
            # The order of the turn's answerers, fixed before any answer (users.answer_draw)
            state.answer_orders[pending_pos] = (
                [] if final_label == RelevancyLabel.IRRELEVANT
                else answerer_order([model.model_name for model in self.models], answerer_key(conversations[conv_idx]))
            )

    # ------------------------------------------------------------------
    # Answering: one answer per turn
    # ------------------------------------------------------------------

    @staticmethod
    def _is_irrelevant_turn(state: UserCouncilState, pending_pos: int) -> bool:
        """Whether the turn's final label is Irrelevant, so that it gets its style's fixed sentence."""
        return state.final_labels[pending_pos] == RelevancyLabel.IRRELEVANT.value

    @staticmethod
    def _asked_member(state: UserCouncilState, pending_pos: int, answer_round: int) -> int | None:
        """The member that answers this turn in this round, or None when the turn needs nobody in it.

        Round r asks the r-th member of the turn's drawn order, and only when the answers of
        every earlier member leaked. An Irrelevant turn has no order, so it needs nobody.
        """
        order = state.answer_orders[pending_pos]
        if answer_round >= len(order):
            return None
        earlier = [state.answer_records[pending_pos][member] for member in order[:answer_round]]
        if any(record is None or record["clean"] for record in earlier):
            return None
        return order[answer_round]

    def _answers_now(self, state: UserCouncilState, pending_pos: int, answer_round: int, model_idx: int) -> bool:
        """Whether this member still has to answer this turn in this round."""
        return (self._asked_member(state, pending_pos, answer_round) == model_idx
                and state.answer_records[pending_pos][model_idx] is None)

    def _build_answer_prompts(
        self,
        conversations: list[Conversation],
        pending_positions: list[int],
        pending_indices: list[int],
        state: UserCouncilState,
    ) -> tuple[list[str], list[type[BaseModel]]]:
        prompts: list[str] = []
        for pending_pos in pending_positions:
            conv = conversations[pending_indices[pending_pos]]
            label = RelevancyLabel(state.final_labels[pending_pos])
            if label == RelevancyLabel.RELEVANT:
                prompts.append(get_user_answer_prompt_relevant(conv))
            elif label == RelevancyLabel.TECHNICAL:
                prompts.append(get_user_answer_prompt_technical(conv, state.resolved_fragments[pending_pos] or []))
            else:
                raise ValueError(f"A turn labelled {label.value} gets no answer call: an Irrelevant turn gets its "
                                 f"style's fixed sentence instead.")
        return prompts, [UserAnswerModel] * len(prompts)

    def _run_answer_chunk(
        self,
        model: Model,
        model_idx: int,
        conversations: list[Conversation],
        pending_positions: list[int],
        pending_indices: list[int],
        state: UserCouncilState,
        answer_round: int,
        requests: SharedRequests,
    ) -> None:
        """Ask one council member for its answers in one chunk, with their retries.

        The member answers only the turns of the chunk that ask it in this round
        (_asked_member) and that still lack its record. The answer prompt is the same for
        every member and never holds a member's own label or reasoning.

        Every answer follows the council's retry rule. A try whose copy failed
        or whose text is empty is a model error, and a try whose text fails the answer
        checks leaks. Either is sampled again as a fresh request with the same prompt, with
        retry index 1 and then 2, so that its seed is the base seed + the retry index.
        The three tries are shared between both causes, and a member stops at its
        first try that passes the checks. A member without any try with text after three
        tries stops the run (NoValidAnswerError). A member whose tries with text all leak
        keeps its least-leaking one (see _answer_record), and the turn asks the next member
        of its order in the next round.

        All tries of the chunk finish before its records enter the state, so a checkpoint
        never holds part of a member's tries (see UserCouncilState).

        The member answers each distinct answer request of the step once: a
        turn whose prompt and database it already answered gets a copy of that record.
        requests holds the turns of each answer request.
        """
        pending_positions = [
            pending_pos for pending_pos in pending_positions
            if self._answers_now(state, pending_pos, answer_round, model_idx)
        ]
        if not pending_positions:
            return

        to_send = requests.to_send(state.answer_records, pending_positions, model_idx)
        if to_send:
            prompts, model_classes = self._build_answer_prompts(
                conversations,
                to_send,
                pending_indices,
                state,
            )
            # The leak check: an answer may not name the schema of its own database
            schemas = [self._schema_names(conversations[pending_indices[pending_pos]].question.db_id)
                       for pending_pos in to_send]

            def passes_checks(prompt_index: int, response: BaseModel) -> bool:
                """The retry rule calls this only for a valid try, which has text."""
                return not find_leakage(cast(str, _answer_text(response)), schemas[prompt_index])

            # An empty answer is a model error, and a leaking answer is rejected
            with model.log_tag("user_answer"):
                results = model.generate_batch_with_retries(
                    prompts,
                    model_classes,
                    is_empty=lambda response: _answer_text(response) is None,
                    accept=passes_checks,
                )
            _check_one_answer_per_prompt(model, results, prompts)
            still_failing = sum(1 for result in results if not result.accepted)
            if still_failing:
                logger.info("Stage 'user_answer': %d of %d answers of %s still fail the answer checks after their "
                            "last try, so their turns ask the next member of their order", still_failing,
                            len(results), model.model_name)

            for pending_pos, schema, result in zip(to_send, schemas, results):
                state.answer_records[pending_pos][model_idx] = asdict(
                    self._answer_record(model.model_name, result, schema))

        copied = requests.share(state.answer_records, pending_positions, model_idx)
        if copied:
            logger.info("Stage 'user_answer': %d turns get %s's answer to an identical request",
                        len(copied), model.model_name)

    @staticmethod
    def _answer_record(model_name: str, result: AnswerTries, schema: SchemaNames) -> UserAnswerRecord:
        """The record of one member's answer, chosen from its tries.

        Each try keeps the result of the leak check under "leak_check": each leak is one
        problem, so the number of problems ranks leaking answers. A try without text,
        because its copy failed or the text is empty, is a model error: it is not
        checked and never chosen. The member's answer is its try that passed every check.
        Without one, it is the try with the fewest problems, and the turn asks the next
        member of its order. The retry rule gives every member at least one try with text,
        or stops the run. Among a member's tries with equally few problems, the
        earliest is kept.
        """
        # tries[r] was sampled with retry index r
        texts = [_answer_text(answer_try.answer.response) for answer_try in result.tries]
        leaks = [find_leakage(text, schema) if text is not None else None for text in texts]
        try_checks = [{"leak_check": {"passed": not problems, "problems": problems}} if problems is not None else {}
                      for problems in leaks]
        tries = answer_try_records(result, checks=try_checks)
        with_text = [retry_index for retry_index, text in enumerate(texts) if text is not None]
        chosen = min(with_text, key=lambda retry_index: len(_try_problems(tries[retry_index])))  # the earliest on a tie
        problems = _try_problems(tries[chosen])
        return UserAnswerRecord(
            model_name=model_name,
            answer=cast(str, texts[chosen]),
            violations=problems,
            clean=not problems,
            tries=tries,
        )

    # ------------------------------------------------------------------
    # Identical requests
    # ------------------------------------------------------------------

    def _label_requests(self, conversations: list[Conversation], pending_indices: list[int],
                        nodes: list[list[SQLNode]]) -> SharedRequests:
        """The turns of each label request, keyed by the label prompt.

        The prompt lists the request's SQL nodes and the kind of question, so it also fixes
        the request's constraint and label format, which the chunks build only for the
        turns that they send.
        """
        return SharedRequests([
            request_key(self._label_prompt(conversations[conv_idx], turn_nodes))
            for conv_idx, turn_nodes in zip(pending_indices, nodes, strict=True)
        ])

    def _answer_requests(
        self,
        conversations: list[Conversation],
        pending_indices: list[int],
        state: UserCouncilState,
    ) -> SharedRequests:
        """The turns of each answer request, keyed by the answer prompt and the database.

        The database is part of the key, because the answer checks read its names. An
        Irrelevant turn sends no answer request.
        """
        return SharedRequests([
            None if self._is_irrelevant_turn(state, pending_pos) else request_key(
                self._build_answer_prompts(conversations, [pending_pos], pending_indices, state)[0][0],
                conversations[conv_idx].question.db_id)
            for pending_pos, conv_idx in enumerate(pending_indices)
        ])

    # ------------------------------------------------------------------
    # Final answers and tracking
    # ------------------------------------------------------------------

    @staticmethod
    def _asked_members(state: UserCouncilState, pending_pos: int) -> list[int]:
        """The members that answered a turn, in its drawn order."""
        return [member for member in state.answer_orders[pending_pos] if state.answer_records[pending_pos][member] is not None]

    def _chosen_member(self, state: UserCouncilState, pending_pos: int) -> int:
        """The member whose answer the turn uses: the first clean answer in drawn order.

        When every member's answer leaked in all its tries, the answer with the fewest
        problems is used, the earliest in drawn order on a tie, so that no turn ends without
        an answer.
        """
        asked = self._asked_members(state, pending_pos)
        records = {member: UserAnswerRecord.from_dict(state.answer_records[pending_pos][member]) for member in asked}
        clean = [member for member in asked if records[member].clean]
        if clean:
            return clean[0]
        return min(asked, key=lambda member: len(records[member].violations))

    def _build_turn_tracking(
        self,
        conversations: list[Conversation],
        pending_pos: int,
        conv_idx: int,
        state: UserCouncilState,
        answer_model: str | None,
    ) -> UserTurnRecord:
        """Tracking record of one council turn, with the simulator's diagnostics.

        A turn whose final label is Irrelevant keeps its labels, but it has no order, no
        answer records and no answer model, because it got its style's fixed sentence.
        The record's winning_label is the final label, so a Technical turn without a reference
        line records Irrelevant and technical_without_node.
        """
        label_records = [
            UserLabelRecord.from_dict(record)
            for record in state.label_records[pending_pos]
            if record is not None
        ]
        answer_records = [
            UserAnswerRecord.from_dict(state.answer_records[pending_pos][member])
            for member in self._asked_members(state, pending_pos)
        ]
        # Every member has a label, because a label without a valid try stops the run
        model_labels = [(record.model_name, record.label) for record in label_records]
        final_label = state.final_labels[pending_pos]
        resolved_fragments = state.resolved_fragments[pending_pos] or []
        return UserTurnRecord(
            question_index=conv_idx,
            interaction_step=len(conversations[conv_idx].interactions) - 1,
            per_model_labels=model_labels,
            winning_label=final_label,
            unanimous=len({label for _, label in model_labels}) <= 1,
            label_records=label_records,
            resolved_fragments=resolved_fragments,
            # The vote gave Technical, and the turn became Irrelevant because its Technical label gave
            # no reference line. The labels and the final label are in
            # the saved state, so the flag survives a resume.
            technical_without_node=(self._winning_label(label_records) == RelevancyLabel.TECHNICAL
                                    and final_label == RelevancyLabel.IRRELEVANT.value),
            answer_order=[self.models[member].model_name for member in state.answer_orders[pending_pos]],
            answer_records=answer_records,
            # An Irrelevant turn has no answers, so none of them leaked
            all_answers_leaked=bool(answer_records) and not any(record.clean for record in answer_records),
            answer_model=answer_model,
        )

    def _finalize_user_answers(
        self,
        conversations: list[Conversation],
        pending_indices: list[int],
        state: UserCouncilState,
    ) -> list[UserTurnRecord]:
        """Set every turn's final label and user response, and build its tracking record.

        The final label comes from the state, so that a resume in the answering sets it also on
        conversations that the caller did not save after the labelling.
        """
        relevancy_tracking: list[UserTurnRecord] = []
        for pending_pos, conv_idx in enumerate(pending_indices):
            conversations[conv_idx].interactions[-1].relevance = RelevancyLabel(state.final_labels[pending_pos])
            if self._is_irrelevant_turn(state, pending_pos):
                # The style's fixed sentence, as on an unanswerable question, written by no member
                answer = FIXED_REFUSALS[conversations[conv_idx].question.question_style]
                answer_model: str | None = None
            else:
                member = self._chosen_member(state, pending_pos)
                answer = cast(str, cast(dict[str, Any], state.answer_records[pending_pos][member])["answer"])
                answer_model = self.models[member].model_name
            conversations[conv_idx].interactions[-1].user_response = answer
            relevancy_tracking.append(self._build_turn_tracking(conversations, pending_pos, conv_idx, state, answer_model))
        return relevancy_tracking

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def get_response_staged(
        self,
        conversations: list[Conversation],
        chunk_size: int | None = None,
        state: UserCouncilState | None = None,
        on_progress: Callable[[UserCouncilState], None] | None = None,
        system_models: list[str | None] | None = None,
    ) -> list[UserTurnRecord]:
        """Answer the last clarification question of every conversation, stage by stage.

        Returns the tracking record of every turn, in the order of the conversations.

        Args:
            system_models: The model of each conversation's tested system, in the order of
                conversations (Benchmark.system_models: the folder name of the system's
                model, which is the system's name unless --system_names gives another). It
                only sets the is_tested_system flag of each label (RECUSAL_RULE). The
                benchmark always passes it (Benchmark._get_user_responses). None leaves the
                flags None.

        Raises:
            ValueError: If system_models does not give one entry per conversation, before any call.
        """
        tested_models: list[str | None] = system_models if system_models is not None else [None] * len(conversations)
        if len(tested_models) != len(conversations):
            raise ValueError(f"system_models gives {len(tested_models)} models for {len(conversations)} conversations.")
        fixed_refusal_tracking = self._apply_fixed_refusals(conversations)
        pending_indices = self._pending_conversation_indices(conversations)
        if not pending_indices:
            return fixed_refusal_tracking

        council_state = state or self._build_initial_state(len(pending_indices))
        self._validate_state(council_state, len(pending_indices))
        pending_count = len(pending_indices)
        effective_chunk_size = self._chunk_size(chunk_size, pending_count)

        held = HeldModel()
        try:
            if council_state.stage == "labelling":
                # Each turn's reference parses once for the label keys, the label prompts and the reference lines
                nodes = [parse_sql_to_nodes(conversations[conv_idx].question.sql) for conv_idx in pending_indices]
                label_requests = self._label_requests(conversations, pending_indices, nodes)

                def run_label_chunk(model: Model, model_idx: int, pending_positions: list[int]) -> None:
                    self._run_label_chunk(model, model_idx, conversations, pending_positions, pending_indices,
                                          council_state, tested_models, label_requests, nodes)

                # The member that labels last stays loaded for the answers
                run_model_major(self.models, "labelling", council_state, pending_count, effective_chunk_size,
                                run_label_chunk, on_progress, held=held, hold_last=True)
                self._finalize_labels(conversations, pending_indices, council_state, nodes)
                start_stage("answering", council_state, on_progress)

            if council_state.stage == "answering":
                # The answers run the council backwards, so that the member that labelled last,
                # still loaded, answers first. Round r asks the r-th member of each turn's order,
                # only for the turns whose earlier answers all leaked, and loads only the members
                # with such a turn. The work follows from the records, so a resume repeats nothing.
                backwards = list(reversed(range(len(self.models))))
                answer_requests = self._answer_requests(conversations, pending_indices, council_state)
                for answer_round in range(len(self.models)):
                    # A turn whose request its member already answered in an earlier round takes
                    # that answer here, so that no member loads only to copy it
                    for model_idx in range(len(self.models)):
                        answer_requests.share(
                            council_state.answer_records,
                            [pending_pos for pending_pos in range(pending_count)
                             if self._answers_now(council_state, pending_pos, answer_round, model_idx)],
                            model_idx)

                    def has_work(model_idx: int) -> bool:
                        return any(self._answers_now(council_state, pending_pos, answer_round, model_idx)
                                   for pending_pos in range(pending_count))

                    def run_answer_chunk(model: Model, model_idx: int, pending_positions: list[int]) -> None:
                        self._run_answer_chunk(model, model_idx, conversations, pending_positions, pending_indices,
                                               council_state, answer_round, answer_requests)

                    if not any(has_work(model_idx) for model_idx in range(len(self.models))):
                        continue
                    if answer_round > 0:
                        handed = sum(1 for pending_pos in range(pending_count)
                                     if self._asked_member(council_state, pending_pos, answer_round) is not None)
                        logger.info("Stage 'user_answer': %d turns ask member %d of their order, because every "
                                    "earlier answer leaked", handed, answer_round + 1)
                    start_stage("answering", council_state, on_progress)
                    run_model_major(self.models, "answering", council_state, pending_count, effective_chunk_size,
                                    run_answer_chunk, on_progress, has_work=has_work, order=backwards, held=held)
                    held.release()
                council_state.stage = "done"
        finally:
            held.release()

        if council_state.stage != "done":
            raise ValueError(f"Unknown council stage: {council_state.stage}")

        relevancy_tracking = self._finalize_user_answers(conversations, pending_indices, council_state)
        return sorted(fixed_refusal_tracking + relevancy_tracking, key=lambda votes: votes.question_index)

    def get_response(self, conversations: list[Conversation],
                     system_models: list[str | None] | None = None) -> list[UserTurnRecord]:
        """Answer every conversation in one chunk; system_models as in get_response_staged."""
        return self.get_response_staged(conversations, chunk_size=len(conversations), system_models=system_models)
