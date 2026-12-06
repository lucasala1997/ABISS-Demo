"""The benchmark loop: tested systems talk with the simulated user, and the evaluators score them.

Each step asks every system for one response per unfinished conversation, checks every
response, and lets the simulated user answer the clarification questions. The
loop writes checkpoints (benchmarks/checkpoint.py), so that a stopped run can resume.
A checkpoint follows each system's classification and each system's answers of a step, and
one holds the evaluated state before the caller writes the result files, so that a resume
asks no finished system again and grades nothing again.

With ABISS_PARALLEL_BENCH=1 (models.parallel.parallel_bench, which needs ABISS_PARALLEL_MODELS=1 and
ABISS_PARALLEL_STAGES=1, so that every engine takes concurrent calls through its RequestMerger), run overlaps two
phases that the default run keeps apart, and asks every model exactly the same requests:

- Each tested system of our adapter (SystemLLM) classifies while it answers the first step of the conversations
  that show no predicted category (Ground Truth, Taxonomy-Only, Taxonomy-Free); its Predicted-mode conversations
  answer that step once its classification has ended (_classify_while_answering). The first step's call of a
  system is so split in two calls, which is faithful because a request's prompt shows only its own conversation
  and its seed is that of its try (models.model_vllm.ModelVLLM.answer_batch: base + retry_index * n +
  sample_index), never its place in the call. A plug-in system, whose answers could depend on the other
  conversations of its call, classifies first and then answers the step in one call, as by default. One
  checkpoint ("after_system_step") follows the whole phase, so a stop inside it classifies again.
- The feedback of each conversation that has ended is graded right after each step's answers, in a background
  thread, while the simulated user and the later steps run (_FeedbackAhead). Each distinct grading prompt is
  graded once, as in Feedback.evaluate_systems' single call, and evaluate_all then builds the votes from these
  grades with the same code. The grades are not checkpointed before the evaluation, so a resume grades again
  the feedback of the conversations that ended before the stop.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import json
import logging
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
from typing import Any, Callable
from agents.question_view import conversation_view, question_view
from agents.system import System
from agents.system_llm import SystemLLM
from benchmarks.checkpoint import (
    CHECKPOINT_FORMAT_VERSION, BenchmarkCheckpointState, check_resume_metadata, has_checkpoint, read_checkpoint,
    write_checkpoint,
)
from benchmarks.response_check import ACTION_FIELDS, filled_action_fields, one_action_problems
from models.model import Model
from utils.run_records import warn_on_environment_change
from users.simulated_user import UserCouncilState, SimulatedUser
from dataset_dataclasses.question import Question, QuestionUnanswerable, is_ambiguous
from dataset_dataclasses.benchmark import (
    USES_WITHOUT_CATEGORY, Conversation, Interaction, RelevancyLabel, Results, SystemResponse, category_shown,
)
from db_datasets.db_dataset import DBDataset
from categories.category import Category
from dataset_dataclasses.benchmark import CategoryUse
from evaluators.evaluator import Evaluator
from evaluators.recognition import Recognition
from evaluators.classification import Classification
from evaluators.execution_accuracy import ExecutionAccuracy
from evaluators.feedback import Feedback, feedback_is_graded
from dataset_dataclasses.council_tracking import (
    ModelVote, UserTurnRecord, QuestionVotes,
    BenchmarkTrackingReport,
)

from models.parallel import can_overlap, map_models, parallel_bench, stages_at_once


logger = logging.getLogger(__name__)

# The self-vote rule of the benchmark: no council member is excluded from any step. The
# tested system's own model labels, grades and can be drawn to answer like the others, and
# its votes are only flagged (is_tested_system). Generation keeps its writer rule
# (validators/validator.py). The value is a stored identifier: every run records it as
# run_metadata["recusal"], and a resume, the analysis and the feedback negative control refuse
# a run with another value, so it keeps the text of the paper's runs.
RECUSAL_RULE: str = "benchmark: every council member counts (6 November 2026)"

# The oracle-knowledge condition. Every oracle conversation starts with one
# completed clarification turn: the system's question is this fixed text, and the user's
# answer is the meaning's hidden knowledge, labelled Relevant. The system then answers in its
# final turn, with no simulated user. The condition measures each system's SQL once it knows
# the intended meaning, the ceiling of the interactive benchmark's clarification-conditioned EX.
ORACLE_CLARIFICATION_QUESTION: str = "Could you clarify what you mean?"


def oracle_turn(question: Question) -> Interaction:
    """The completed turn that starts an oracle conversation: the fixed question and the hidden knowledge."""
    assert isinstance(question, QuestionUnanswerable) and question.hidden_knowledge
    return Interaction(system_response=SystemResponse(system_question=ORACLE_CLARIFICATION_QUESTION),
                       user_response=question.hidden_knowledge, relevance=RelevancyLabel.RELEVANT)
def _payload_sha256(payload: Any) -> str:
    """Hash a JSON payload independently of key order and formatting."""
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class _RunState:
    """What a run holds while it runs, per system in the order of the systems; its checkpoints save it.

    conversations holds only the systems that have classified. feedback holds the
    feedback votes once the evaluation is done, and stays None before.
    """
    run_metadata: dict[str, Any]
    attempts: list[dict[str, Any]]
    conversations: list[list[Conversation]]
    relevancy: list[list[UserTurnRecord]]
    feedback: list[list[QuestionVotes]] | None = None

    def any_unfinished(self) -> bool:
        """Whether a conversation of a system that has classified still waits for an answer."""
        return any(not conversation.is_finished() for conversations in self.conversations
                   for conversation in conversations)


class _FeedbackAhead:
    """Grades the feedback of the conversations that have ended in a background thread, while the run goes on
    (ABISS_PARALLEL_BENCH, see the module docstring).

    send builds the grading prompts in the calling thread, so the worker never reads a conversation, and sends
    each distinct prompt once over the whole run: grade_prompts gives every prompt the votes of its own seeds,
    so the grades equal those of Feedback.evaluate_systems' single call. votes waits for every grade and
    raises the first grading error, at the point where the default run's evaluation would raise it.
    """

    def __init__(self, feedback: Feedback) -> None:
        self.feedback = feedback
        self._sent: set[str] = set()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="abiss-feedback")
        self._futures: list[Future[dict[str, list[ModelVote]]]] = []

    def send(self, per_system_conversations: list[list[Conversation]]) -> None:
        """Start grading the feedback of every conversation that has ended and whose prompt was never sent."""
        prompts = [self.feedback.grading_prompt(conversation) for conversations in per_system_conversations
                   for conversation in conversations
                   if conversation.is_finished() and feedback_is_graded(conversation)]
        new = [prompt for prompt in dict.fromkeys(prompts) if prompt not in self._sent]
        if new:
            self._sent.update(new)
            self._futures.append(self._pool.submit(self.feedback.grade_prompts, new))

    def votes(self) -> dict[str, list[ModelVote]]:
        """The votes of every prompt sent, by prompt, once all are graded."""
        votes: dict[str, list[ModelVote]] = {}
        for future in self._futures:
            votes.update(future.result())
        return votes

    def close(self) -> None:
        """Drop the grades not started and wait for the running one, so that no engine call outlives the run."""
        self._pool.shutdown(wait=True, cancel_futures=True)


@dataclass
class _ResumePoint:
    """Where the loop starts: the phase of the latest checkpoint and the step that the loop runs first.

    systems_done counts the systems that already answered that step (phase "during_system_step"),
    and user_council_state holds the simulated user's saved state (phase "during_user_step").
    """
    phase: str
    step: int
    systems_done: int = 0
    user_council_state: dict[str, Any] | None = None


class Benchmark:
    """The interactive benchmark: every tested system talks with the simulated user, then the evaluators score it.

    do_interaction.py builds one with the systems, the simulated user and the run's settings, and calls run() once
    with the balanced questions. run() lets every system classify the questions, plays the steps (each system
    answers its unfinished conversations, then the simulated user answers the clarification questions), saves a
    checkpoint after each part (benchmarks/checkpoint.py), and returns one result and one council-tracking report
    per system. docs/OUTPUTS.md describes both (#result-file, #run-metadata).
    """

    def __init__(self,
                 db_dataset: DBDataset,
                 systems: list[System],
                 user: SimulatedUser,
                 max_steps: int,
                 category_uses: list[CategoryUse],
                 user_chunk_size: int | None = None,
                 run_metadata: dict[str, Any] | None = None,
                 feedback_models: list[Model] | None = None,
                 attempt_info: dict[str, Any] | None = None,
                 oracle_knowledge: bool = False,
                 system_models: list[str] | None = None,
                 evaluators: list[Evaluator] | None = None) -> None:
        """
        Args:
            run_metadata: Configuration of the run. A resume must have the same values.
            feedback_models: Models that grade the systems' feedback.
                None uses the simulated-user council.
            attempt_info: Environment of this attempt (code version, libraries, hardware),
                recorded with the checkpoints and the results. A resume warns when its code,
                library versions or SQLite version differ from the previous attempt's.
            oracle_knowledge: Run the oracle-knowledge condition: every conversation starts with
                oracle_turn, and the system answers in its final turn (max_steps 1, Ground Truth
                mode, ambiguous questions only). The simulated user is never called.
            system_models: The model of each tested system, in the order of systems, by
                which the council flags its labels and grades on that system's conversations
                (is_tested_system). The system's name may differ from it (--system_names). None
                takes each system's agent_name, which is its model's folder name by default.
            evaluators: The evaluators that score every system after the run, in this order.
                None uses the paper's four: Recognition, Classification, ExecutionAccuracy (EX and the
                hedge flags) and Feedback (FB, graded by feedback_models).
        """
        self.db_dataset: DBDataset = db_dataset
        self.systems: list[System] = systems
        self.user: SimulatedUser = user
        self.max_steps: int = max_steps
        self.category_uses: list[CategoryUse] = category_uses
        self.user_chunk_size: int | None = user_chunk_size
        self.run_metadata: dict[str, Any] = run_metadata or {}
        self.attempt_info: dict[str, Any] | None = attempt_info
        self.oracle_knowledge: bool = oracle_knowledge
        if system_models is not None and len(system_models) != len(systems):
            raise ValueError(f"system_models gives {len(system_models)} models for {len(systems)} systems.")
        self.system_models: list[str] = (list(system_models) if system_models is not None
                                              else [system.agent_name for system in systems])
        if oracle_knowledge and (max_steps != 1 or category_uses != [CategoryUse.GROUND_TRUTH]):
            raise ValueError(
                "The oracle-knowledge condition gives one completed turn and then the final turn in Ground Truth "
                f"mode: it needs max_steps 1 and the category use ground_truth only, not max_steps {max_steps} "
                f"and {[use.value for use in category_uses]}.")

        if feedback_models is not None and not feedback_models:
            raise ValueError("feedback_models must name at least one model, or be None to use the user council.")
        self.feedback_models: list[Model] = feedback_models if feedback_models is not None else self.user.models

        self.evaluators: list[Evaluator] = evaluators if evaluators is not None else [
            Recognition(),
            Classification(),
            ExecutionAccuracy(self.db_dataset),
            Feedback(self.db_dataset, self.feedback_models)
        ]

    @staticmethod
    def _system_key(sys_idx: int, system: System) -> str:
        """Key of a system in the checkpoint: its position and name, so two systems with one name cannot collide."""
        return f"{sys_idx}:{system.agent_name}"

    def _classify_questions(self, system: System, questions: list[Question]) -> list[Conversation]:
        """For a single system: predict categories and initialize conversations.
        If the system does not support classification, only category uses that do not
        require a predicted category (NO_CATEGORY, NO_TAXONOMY) are kept. A question that the
        system declines to classify (a None entry, System.get_category) has no predicted
        category in any mode, and its Predicted-mode conversation starts with a failed turn,
        so it is finished before the first step."""
        predicted, classification_records = self._classification(system, questions)
        return self._start_conversations(system, questions, predicted, classification_records)

    def _classification(self, system: System, questions: list[Question]) -> tuple[
            list[Category | None] | None, list[dict[str, Any]] | None]:
        """Ask a system for the category of each question and check its answer (see _classify_questions).

        Returns:
            The predicted categories, or None for a system that does not classify, and the system's
            classification records, or None when it keeps none.
        """
        # Every system sees the gold-free views, and its records start empty on every call
        system.last_classification_records = []
        predicted: list[Category | None] | None = system.get_category([question_view(question) for question in questions])
        # How each category answer was resolved, if the system reports it
        classification_records: list[dict[str, Any]] | None = None

        if predicted is not None:
            if len(predicted) != len(questions):
                raise ValueError(
                    f"System '{system.agent_name}' returned {len(predicted)} categories for {len(questions)} questions."
                )
            taxonomy = {category.__class__ for category in system.categories}
            wrong = [category for category in predicted if category is not None
                     and (not isinstance(category, Category) or category.__class__ not in taxonomy)]
            if wrong:
                raise ValueError(f"System '{system.agent_name}': get_category must return Category objects of its "
                                 f"taxonomy (self.categories), or None for a question that it declines, not labels "
                                 f"or other values; got {wrong[:3]!r}.")
            declined = [idx for idx, category in enumerate(predicted) if category is None]
            if declined:
                logger.warning("System '%s' declined to classify %d of %d questions, so each counts as a wrong "
                               "classification and its Predicted-mode conversation ends at once as failed. "
                               "Questions: %s", system.agent_name, len(declined), len(questions),
                               [questions[idx].question_id or questions[idx].question for idx in declined])
            # An empty list or a missing attribute means that the system keeps no records
            classification_records = getattr(system, "last_classification_records", None) or None
            if classification_records is not None and len(classification_records) != len(questions):
                raise ValueError(
                    f"System '{system.agent_name}' returned {len(classification_records)} classification records "
                    f"for {len(questions)} questions."
                )
        return predicted, classification_records

    def _start_conversations(self, system: System, questions: list[Question],
                             predicted: list[Category | None] | None,
                             classification_records: list[dict[str, Any]] | None,
                             started: dict[tuple[int, CategoryUse], Conversation] | None = None,
                             ) -> list[Conversation]:
        """Start a system's conversations from its classification (see _classify_questions).

        started holds conversations already started, by (question index, category use), which are
        taken in place of new ones and get the same classification fields (_classify_while_answering).
        """
        if predicted is None:
            effective_uses = [cu for cu in self.category_uses if cu in USES_WITHOUT_CATEGORY]
            if not effective_uses:
                raise ValueError(
                    f"System '{system.agent_name}' does not support classification but none of the "
                    f"requested category uses ({[cu.value for cu in self.category_uses]}) are compatible "
                    f"with missing predictions. Include '{CategoryUse.NO_CATEGORY.value}' or "
                    f"'{CategoryUse.NO_TAXONOMY.value}' in the category uses."
                )
        else:
            effective_uses = self.category_uses

        conversations: list[Conversation] = []
        for idx, question in enumerate(questions):
            for category_use in effective_uses:
                # pop, so that a category use given twice starts a second conversation, as it does by default
                conv = started.pop((idx, category_use), None) if started is not None else None
                if conv is None:
                    conv = self._new_conversation(question, category_use)
                if predicted is not None:
                    conv.predicted_category = predicted[idx]
                if classification_records is not None:
                    conv.classification_record = deepcopy(classification_records[idx])
                if category_use == CategoryUse.PREDICTED and conv.predicted_category is None:
                    # A declined classification leaves the Predicted mode no category to show, so its
                    # conversation ends with a failed turn, as a refused response does
                    declined_turn = SystemResponse()
                    self._apply_response_check(declined_turn, is_final_turn=False)
                    conv.interactions.append(Interaction(system_response=declined_turn))
                conversations.append(conv)

        return conversations

    def _new_conversation(self, question: Question, category_use: CategoryUse) -> Conversation:
        """A conversation before any classification: no turn, or the oracle turn of the oracle condition."""
        conv = Conversation(question=question, interactions=[], category_use=category_use)
        if self.oracle_knowledge:
            conv.interactions.append(oracle_turn(question))
        return conv

    def _classify_while_answering(self, system: System, questions: list[Question], step: int) -> list[Conversation]:
        """For a single system: classify the questions and answer the step (ABISS_PARALLEL_BENCH).

        The system answers the conversations that show no predicted category while it classifies, then
        the Predicted-mode ones; the conversations, their order and every request are those of
        _classify_questions followed by _get_system_responses, which a plug-in system still runs, because
        only our adapter is known to answer each conversation independently of the others in its call.
        Each of the system's calls runs in one thread at a time, so its records never mix.
        """
        if not isinstance(system, SystemLLM):
            conversations = self._classify_questions(system, questions)
            self._get_system_responses(system, step, conversations)
            return conversations
        started = {(idx, use): self._new_conversation(question, use)
                   for idx, question in enumerate(questions)
                   for use in self.category_uses if use != CategoryUse.PREDICTED}
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="abiss-classify") as pool:
            classified = pool.submit(self._classification, system, questions)
            self._get_system_responses(system, step, list(started.values()))
            predicted, classification_records = classified.result()
        answered = {id(conv) for conv in started.values()}
        conversations = self._start_conversations(system, questions, predicted, classification_records, started)
        self._get_system_responses(system, step, [conv for conv in conversations if id(conv) not in answered])
        return conversations

    def _classify_and_answer_all(self, state: _RunState, questions: list[Question], step: int,
                                 folder: str | None) -> None:
        """Classify with every system and answer the step (ABISS_PARALLEL_BENCH), then save one checkpoint.

        The checkpoint ("after_system_step") is the one that the default run saves after the step's answers,
        so a resume goes on with the simulated user; a stop before it classifies again.
        """
        if len(self.systems) > 1 and can_overlap(self._system_models_of(self.systems)):
            state.conversations.extend(map_models(
                lambda system: self._classify_while_answering(system, questions, step), self.systems))
        else:
            for system in self.systems:
                state.conversations.append(self._classify_while_answering(system, questions, step))
        self._save(folder, state, "after_system_step", step=step)

    def _overlap_models(self) -> list[Model]:
        """Every model that the overlapped phases call, once each: the systems', the user's and the graders'."""
        models: list[Model] = [system.model for system in self.systems if isinstance(getattr(system, "model", None), Model)]
        models += list(getattr(self.user, "models", None) or [])
        models += [model for evaluator in self.evaluators if isinstance(evaluator, Feedback) for model in evaluator.models]
        return list({id(model): model for model in models}.values())

    def _feedback_ahead(self) -> _FeedbackAhead | None:
        """The background grader of ABISS_PARALLEL_BENCH, for the run's one Feedback evaluator, if it has one."""
        feedback = [evaluator for evaluator in self.evaluators if isinstance(evaluator, Feedback)]
        return _FeedbackAhead(feedback[0]) if len(feedback) == 1 else None

    def _get_system_responses(self, system: System, step: int, conversations: list[Conversation]) -> None:
        """For a single system: ask for a response in every unfinished conversation and add it as the next turn."""
        unfinished_sorted = [idx for idx, conv in enumerate(conversations) if not conv.is_finished()]
        if not unfinished_sorted:
            return

        unfinished_convs = [conversations[idx] for idx in unfinished_sorted]
        categories_to_pass = [category_shown(conv) for conv in unfinished_convs]
        system.last_response_records = []
        system_responses = system.get_system_response([conversation_view(conv) for conv in unfinished_convs],
                                                      categories_to_pass, [step] * len(unfinished_convs))
        if len(system_responses) != len(unfinished_convs):
            raise ValueError(
                f"System '{system.agent_name}' returned {len(system_responses)} responses "
                f"for {len(unfinished_convs)} conversations at step {step}."
            )
        wrong = [response for response in system_responses if not isinstance(response, SystemResponse)]
        if wrong:
            raise ValueError(f"System '{system.agent_name}': get_system_response must return SystemResponse objects; "
                             f"got {wrong[:3]!r}.")
        # The checks and the record below are written onto the response, so each gets its own copy
        system_responses = [deepcopy(response) for response in system_responses]
        # How the system obtained each response, if the system reports it
        response_records: list[dict[str, Any]] | None = getattr(system, "last_response_records", None) or None
        if response_records is not None and len(response_records) != len(system_responses):
            raise ValueError(
                f"System '{system.agent_name}' returned {len(response_records)} response records "
                f"for {len(system_responses)} responses at step {step}."
            )

        # The last turn of a conversation allows no clarification question
        is_final_turn = step >= self.max_steps
        # (conversation index, problems) of each failed turn, for the step's warning
        failed_turns: list[tuple[int, list[str]]] = []
        for position, (idx, conv, sys_resp) in enumerate(zip(unfinished_sorted, unfinished_convs, system_responses)):
            if response_records is not None:
                sys_resp.response_record = deepcopy(response_records[position])
            problems = self._apply_response_check(sys_resp, is_final_turn)
            if problems:
                failed_turns.append((idx, problems))
            # An answer ends the conversation, and so does a failed turn, which kept no action
            conv.interactions.append(Interaction(system_response=sys_resp))
            if sys_resp.system_sql is not None:
                conv.predicted_sql = sys_resp.system_sql
            elif sys_resp.system_feedback is not None:
                conv.predicted_feedback = sys_resp.system_feedback

        if failed_turns:
            logger.warning("System '%s', step %d: %d of %d responses have no single valid action and count as "
                           "failed turns. First: conversation %d, %s",
                           system.agent_name, step, len(failed_turns), len(system_responses),
                           failed_turns[0][0], "; ".join(failed_turns[0][1]))

    @staticmethod
    def _apply_response_check(response: SystemResponse, is_final_turn: bool) -> list[str]:
        """Check one response, record the result on it under "one_action", and keep only its valid action.

        A response that fails the check becomes a failed turn: all its action fields are
        cleared, so the conversation ends without an answer and scores as an unusable
        answer. A response that passes keeps its one action, and empty-like
        text in its other fields becomes None. Where a field changes, the received
        fields are kept in response.received_fields.

        Returns:
            The problems of the response, empty when it passes.
        """
        problems = one_action_problems(response, is_final_turn)
        response.check_results = {"one_action": {"passed": not problems, "problems": problems}}
        kept_fields = [] if problems else filled_action_fields(response)
        received = {name: getattr(response, name) for name in ACTION_FIELDS}
        kept = {name: (value if name in kept_fields else None) for name, value in received.items()}
        if kept != received:
            response.received_fields = received
            for name, value in kept.items():
                setattr(response, name, value)
        return problems

    def _get_user_responses(self,
                             per_system_conversations: list[list[Conversation]],
                             per_system_relevancy: list[list[UserTurnRecord]],
                             on_chunk_completed: Callable[[UserCouncilState], None] | None = None,
                             user_council_state: UserCouncilState | None = None) -> None:
        """Run the user council on still-unfinished conversations.

        on_chunk_completed gets the council state after each chunk, whose next_chunk_start is
        the first conversation of the next chunk.
        """
        all_refs: list[tuple[int, int, Conversation]] = [
            (sys_idx, conv_idx, conversation)
            for sys_idx, conversations in enumerate(per_system_conversations)
            for conv_idx, conversation in enumerate(conversations) if not conversation.is_finished()
        ]
        if not all_refs:
            return
        # The user council learns each conversation's system by its model, so that the label of a
        # member that is the system's model is flagged with is_tested_system; it counts like the others
        all_system_models: list[str | None] = [self.system_models[sys_idx] for sys_idx, _, _ in all_refs]

        all_conversations = [conv for _, _, conv in all_refs]
        relevancy = self.user.get_response_staged(
            all_conversations,
            chunk_size=self.user_chunk_size,
            state=user_council_state,
            on_progress=on_chunk_completed,
            system_models=all_system_models,
        )

        # replace() keeps every field of the records, including the simulator's diagnostics
        for vote in relevancy:
            sys_idx, conv_idx, _ = all_refs[vote.question_index]
            per_system_relevancy[sys_idx].append(replace(vote, question_index=conv_idx))

    def _build_run_metadata(self, questions: list[Question]) -> dict[str, Any]:
        metadata = dict(self.run_metadata)
        metadata["category_uses"] = [category_use.value for category_use in self.category_uses]
        # The self-vote rule of this run: no council member is excluded from any step. A
        # checkpoint or result file written under another rule has another value, so its
        # resume, its analysis and the feedback negative control refuse it.
        metadata["recusal"] = RECUSAL_RULE
        # A run of the oracle-knowledge condition: its conversations start with oracle_turn
        metadata["oracle_knowledge"] = self.oracle_knowledge
        metadata["question_count"] = len(questions)
        metadata["questions_sha256"] = _payload_sha256([question.to_dict() for question in questions])
        return metadata

    def _build_checkpoint_state(self,
                                run_metadata: dict[str, Any],
                                attempts: list[dict[str, Any]],
                                phase: str,
                                step: int | None,
                                next_user_chunk_start: int,
                                per_system_conversations: list[list[Conversation]],
                                per_system_relevancy: list[list[UserTurnRecord]],
                                user_council_state: dict[str, Any] | None = None,
                                systems_done: int | None = None,
                                per_system_feedback: list[list[QuestionVotes]] | None = None,
                                ) -> BenchmarkCheckpointState:
        """Build a checkpoint of the systems that have conversations: during the classification,
        only those that have classified. per_system_feedback is given in the phase "evaluated"."""
        systems: dict[str, dict[str, Any]] = {}
        for sys_idx, conversations in enumerate(per_system_conversations):
            system = self.systems[sys_idx]
            results = Results(
                agent_name=system.agent_name,
                user_name=self.user.agent_name,
                dataset_name=self.db_dataset.db_name,
                conversations=conversations
            )
            systems[self._system_key(sys_idx, system)] = {
                "results": results.to_dict(),
                "relevancy_votes": [asdict(vote) for vote in per_system_relevancy[sys_idx]],
            }
            if per_system_feedback is not None:
                systems[self._system_key(sys_idx, system)]["feedback_votes"] = [
                    asdict(vote) for vote in per_system_feedback[sys_idx]]
        return BenchmarkCheckpointState(
            format_version=CHECKPOINT_FORMAT_VERSION,
            run_metadata=run_metadata,
            phase=phase,
            step=step,
            next_user_chunk_start=next_user_chunk_start,
            systems=systems,
            user_council_state=user_council_state,
            attempts=attempts,
            systems_done=systems_done,
        )

    def _load_checkpoint_state(self,
                               checkpoint: BenchmarkCheckpointState) -> tuple[
                                   list[list[Conversation]],
                                   list[list[UserTurnRecord]],
                                   list[list[QuestionVotes]] | None,
                               ]:
        """Load the conversations and votes of the systems in the checkpoint.

        Returns:
            The conversations of each system in the checkpoint: during the classification only
            those of the first systems_done systems. The relevancy votes of every system, empty
            for a system that has not classified. The feedback votes of every system in the
            phase "evaluated", else None.
        """
        per_system_conversations: list[list[Conversation]] = []
        per_system_relevancy: list[list[UserTurnRecord]] = [[] for _ in self.systems]
        evaluated = checkpoint.phase == "evaluated"
        per_system_feedback: list[list[QuestionVotes]] | None = [] if evaluated else None
        loaded = len(self.systems) if checkpoint.phase != "during_classification" else checkpoint.systems_done
        assert loaded is not None, "A checkpoint during the classification counts the systems that classified."

        for sys_idx, system in enumerate(self.systems[:loaded]):
            system_key = self._system_key(sys_idx, system)
            if system_key not in checkpoint.systems:
                raise ValueError(
                    f"Checkpoint is missing data for system '{system_key}'."
                )
            system_payload = checkpoint.systems[system_key]
            results = Results.from_dict(system_payload["results"])
            per_system_conversations.append(results.conversations)
            per_system_relevancy[sys_idx] = [
                UserTurnRecord.from_dict(vote)
                for vote in system_payload["relevancy_votes"]
            ]
            if per_system_feedback is not None:
                per_system_feedback.append([QuestionVotes.from_dict(vote) for vote in system_payload["feedback_votes"]])

        return per_system_conversations, per_system_relevancy, per_system_feedback

    def _build_results(self,
                        run_metadata: dict[str, Any],
                        attempts: list[dict[str, Any]],
                        per_system_conversations: list[list[Conversation]]) -> list[Results]:
        """Build one Results per system, around the system's own list of conversations."""
        return [
            Results(
                agent_name=system.agent_name,
                user_name=self.user.agent_name,
                dataset_name=self.db_dataset.db_name,
                conversations=per_system_conversations[sys_idx],
                run_metadata={
                    **run_metadata,
                    "system_index": sys_idx,
                    "system_key": self._system_key(sys_idx, system),
                    "attempts": attempts,
                },
            )
            for sys_idx, system in enumerate(self.systems)
        ]

    def _save(self, folder: str | None, state: _RunState, phase: str, step: int | None = None,
              systems_done: int | None = None, user_council_state: dict[str, Any] | None = None,
              next_user_chunk_start: int = 0) -> None:
        """Save a checkpoint of the run in its intermediate folder; a run without a folder saves nothing."""
        if not folder:
            return
        checkpoint = self._build_checkpoint_state(
            run_metadata=state.run_metadata,
            attempts=state.attempts,
            phase=phase,
            step=step,
            next_user_chunk_start=next_user_chunk_start,
            per_system_conversations=state.conversations,
            per_system_relevancy=state.relevancy,
            user_council_state=user_council_state,
            systems_done=systems_done,
            per_system_feedback=state.feedback,
        )
        write_checkpoint(folder, checkpoint)

    def _start_or_resume(self, questions: list[Question], folder: str | None,
                         resume: bool) -> tuple[_RunState, _ResumePoint]:
        """Start a new run, or load the latest checkpoint of the run in folder.

        A resume of a folder without a checkpoint starts a new run with a warning, because the
        launchers pass --resume to every run of a continued launch, also to a run that never started.

        Raises:
            ValueError: If a new run would write into a folder that holds another run's checkpoint,
                which would mix the two runs, or if the checkpoint has other settings.
        """
        # The oracle conversations start after their completed turn, at the final step
        first_step = 1 if self.oracle_knowledge else 0
        state = _RunState(run_metadata=self._build_run_metadata(questions), attempts=[], conversations=[],
                          relevancy=[[] for _ in self.systems])
        point = _ResumePoint(phase="after_classification", step=first_step)
        if folder and not resume and has_checkpoint(folder):
            raise ValueError(
                f"The intermediate folder '{folder}' already holds a checkpoint. "
                f"Resume that run or use a new folder."
            )
        if not (resume and folder):
            return state, point
        found = read_checkpoint(folder)
        if found is None:
            logger.warning("No checkpoint to resume in '%s': the run starts from the beginning.", folder)
            return state, point
        checkpoint_path, checkpoint = found
        check_resume_metadata(checkpoint.run_metadata, state.run_metadata, checkpoint_path)
        logger.info("Resuming from checkpoint: %s", checkpoint_path)
        state.conversations, state.relevancy, state.feedback = self._load_checkpoint_state(checkpoint)
        state.attempts = list(checkpoint.attempts)
        if checkpoint.phase == "after_step":
            assert checkpoint.step is not None
            step = checkpoint.step + 1
        else:
            step = first_step if checkpoint.step is None else checkpoint.step
        systems_done = 0
        if checkpoint.phase == "during_system_step":
            assert checkpoint.systems_done is not None
            systems_done = checkpoint.systems_done
        return state, _ResumePoint(phase=checkpoint.phase, step=step, systems_done=systems_done,
                                   user_council_state=checkpoint.user_council_state)

    @staticmethod
    def _system_models_of(systems: list[System]) -> list[object]:
        """The models behind the systems, for models.parallel.can_overlap: a system without its own model (an
        external system) stands for itself, so that it never shares an engine with another."""
        return [getattr(system, "model", None) or system for system in systems]

    def _classify_all(self, state: _RunState, questions: list[Question], folder: str | None) -> None:
        """Classify the questions with each system that has not classified, and start its conversations.

        A checkpoint follows each system, so that a resume during the
        classification asks only the systems that had not classified.
        """
        remaining = self.systems[len(state.conversations):]
        if len(remaining) > 1 and can_overlap(self._system_models_of(remaining)):
            # every engine stays awake (models.parallel): the systems classify at once, and one checkpoint follows
            state.conversations.extend(map_models(lambda system: self._classify_questions(system, questions),
                                                  remaining))
            self._save(folder, state, "after_classification")
            return
        for sys_idx in range(len(state.conversations), len(self.systems)):
            state.conversations.append(self._classify_questions(self.systems[sys_idx], questions))
            everyone = len(state.conversations) == len(self.systems)
            self._save(folder, state, "after_classification" if everyone else "during_classification",
                       systems_done=None if everyone else len(state.conversations))

    def _systems_answer(self, state: _RunState, step: int, first_system: int, folder: str | None) -> None:
        """Let the systems from first_system on answer the step.

        A checkpoint follows each system's answers, so that a resume during the answers skips
        the systems that already answered this step.
        """
        remaining = list(range(first_system, len(self.systems)))
        if len(remaining) > 1 and can_overlap(self._system_models_of([self.systems[i] for i in remaining])):
            # every engine stays awake (models.parallel): the systems answer at once, and one checkpoint follows
            map_models(lambda sys_idx: self._get_system_responses(self.systems[sys_idx], step,
                                                                  state.conversations[sys_idx]), remaining)
            self._save(folder, state, "after_system_step", step=step)
            return
        for sys_idx in range(first_system, len(self.systems)):
            self._get_system_responses(self.systems[sys_idx], step, state.conversations[sys_idx])
            everyone = sys_idx + 1 == len(self.systems)
            self._save(folder, state, "after_system_step" if everyone else "during_system_step", step=step,
                       systems_done=None if everyone else sys_idx + 1)

    def _save_user_chunk(self, folder: str, state: _RunState, step: int, progress: UserCouncilState) -> None:
        """Save the checkpoint, with the simulated user's state, after one chunk of the user's answers."""
        self._save(folder, state, "during_user_step", step=step, next_user_chunk_start=progress.next_chunk_start,
                   user_council_state=progress.to_dict())

    def _user_answers(self, state: _RunState, step: int, council: UserCouncilState | None,
                      folder: str | None) -> None:
        """Let the simulated user answer the step's clarification questions, from the saved council state if any.

        With an intermediate folder, a checkpoint follows each chunk of conversations.
        """
        self._get_user_responses(
            state.conversations, state.relevancy,
            on_chunk_completed=partial(self._save_user_chunk, folder, state, step) if folder else None,
            user_council_state=council)

    def run(self, questions: list[Question],
            intermediate_results_folder: str | None = None,
            resume: bool = False) -> list[tuple[Results, BenchmarkTrackingReport]]:
        """Run the benchmark and return one evaluated result and tracking report per system.

        A run starts, or resumes from its latest checkpoint, classifies with every system that
        has not classified, runs the steps (the systems answer, then the simulated user), and
        evaluates. The intermediate folder is never deleted here, so it stays available until
        the caller has written and checked the outputs.
        """
        folder = intermediate_results_folder
        if self.oracle_knowledge:
            not_ambiguous = [question.question for question in questions if not is_ambiguous(question)]
            if not_ambiguous:
                raise ValueError(f"The oracle-knowledge condition runs only ambiguous questions, but {len(not_ambiguous)} "
                                 f"are not, for example {not_ambiguous[0]!r}.")
        state, point = self._start_or_resume(questions, folder, resume)

        if self.attempt_info is not None:
            if state.attempts:
                warn_on_environment_change(state.attempts[-1], self.attempt_info)
            state.attempts.append(dict(self.attempt_info))

        # ABISS_PARALLEL_BENCH overlaps the phases (module docstring): every model stays loaded, and the
        # engines wait the merge window, so that the overlapped calls of one engine merge
        overlap = parallel_bench()
        with ExitStack() as stack:
            ahead: _FeedbackAhead | None = None
            if overlap:
                for model in self._overlap_models():
                    stack.enter_context(model.keep_alive())
                stack.enter_context(stages_at_once())
                if state.feedback is None and point.phase != "evaluated":
                    ahead = self._feedback_ahead()
                    if ahead is not None:
                        stack.callback(ahead.close)

            if len(state.conversations) < len(self.systems):
                if (overlap and not state.conversations and not self.oracle_knowledge
                        and point.step <= self.max_steps):
                    self._classify_and_answer_all(state, questions, point.step, folder)
                    point = replace(point, phase="after_system_step")
                    if not state.any_unfinished():
                        # The loop below has nothing left to ask; the default run ends this step with its
                        # checkpoint, so this run does too
                        self._save(folder, state, "after_step", step=point.step)
                else:
                    self._classify_all(state, questions, folder)
                    point = replace(point, phase="after_classification")

            step = point.step
            # A run resumed after its evaluation has nothing left to ask
            while point.phase != "evaluated" and state.any_unfinished() and step <= self.max_steps:
                resuming = step == point.step
                # A resume after the systems' answers or during the user's answers asks no system again
                if not (resuming and point.phase in {"after_system_step", "during_user_step"}):
                    first_system = point.systems_done if resuming and point.phase == "during_system_step" else 0
                    self._systems_answer(state, step, first_system, folder)
                if ahead is not None:
                    # The feedback that ended so far is graded while the user and the next steps run
                    ahead.send(state.conversations)
                council: UserCouncilState | None = None
                if resuming and point.phase == "during_user_step" and point.user_council_state is not None:
                    council = UserCouncilState.from_dict(point.user_council_state)
                if state.any_unfinished():
                    self._user_answers(state, step, council, folder)
                self._save(folder, state, "after_step", step=step)
                step += 1

            all_results = self._build_results(state.run_metadata, state.attempts, state.conversations)
            if state.feedback is None:
                # Every evaluator scores every system, the graders in one call. The evaluated state
                # is saved before the caller writes the result files, so that a stop while it
                # writes them grades nothing again
                if ahead is not None:
                    state.feedback = self.evaluate_all(all_results, self.system_models, graded_votes=ahead.votes())
                else:
                    state.feedback = self.evaluate_all(all_results, self.system_models)
                self._save(folder, state, "evaluated")
        return [
            (results, BenchmarkTrackingReport(relevancy_votes=state.relevancy[sys_idx], feedback_votes=feedback))
            for sys_idx, (results, feedback) in enumerate(zip(all_results, state.feedback))
        ]

    def evaluate_all(self, all_results: list[Results], system_models: list[str],
                     graded_votes: dict[str, list[ModelVote]] | None = None) -> list[list[QuestionVotes]]:
        """Score every system's conversations, each evaluator once over all systems.

        The feedback graders get every system's feedback in one call, so each grader loads
        once for the run instead of once per system. A grader learns each feedback's system
        by its model, so that its grade on its own model's feedback is flagged with
        is_tested_system; the grade counts like the others (RECUSAL_RULE).

        Args:
            system_models: The model of each result's system, in the order of all_results.
                The system's name may differ from it (--system_names), so the caller passes
                the models; Benchmark.run passes system_models.
            graded_votes: The votes of the grading prompts already graded (ABISS_PARALLEL_BENCH,
                Feedback.evaluate_systems), or None to grade every feedback here.

        Returns:
            The feedback votes of each system, in the order of all_results.
        """
        per_system_feedback: list[list[QuestionVotes]] = [[] for _ in all_results]
        for evaluator in self.evaluators:
            if isinstance(evaluator, Feedback):
                if len(system_models) != len(all_results):
                    raise ValueError(f"evaluate_all got {len(system_models)} system models for "
                                     f"{len(all_results)} results.")
                systems = [(results.conversations, model) for results, model in zip(all_results, system_models)]
                if graded_votes is None:
                    per_system_feedback = evaluator.evaluate_systems(systems)
                else:
                    per_system_feedback = evaluator.evaluate_systems(systems, graded_votes=graded_votes)
            else:
                for results in all_results:
                    evaluator.evaluate(results.conversations)
        return per_system_feedback
