"""Records of the council's decisions in the generation and benchmark tracking files.

Each record keeps one council decision (a vote, a label or a simulated user's answer) and
the tries of the model answer behind it (AnswerTryRecord):
the copy, the free answer, the forced closure and the token counts of every try. They serve
council agreement and self-preference, single model versus council voting,
copy fidelity and retry counts, the human checks and the
token cost. Every from_dict reads each field that the current code writes, so a file of
another format fails to load instead of loading with guessed values.
"""

from dataclasses import dataclass, field, asdict, replace
import json
from typing import Any, Literal

from dataset_dataclasses.question import Question, group_id_of
from models.model import AnswerTries, CopyStatus, TryStatus
from utils.run_records import write_text_atomic


@dataclass
class AnswerTryRecord:
    """One try of one council answer, as the tracking files keep it.

    Every record that keeps a council answer holds its tries in order, so that a check
    can compare each copy with its free answer and count stated answers, failed copies,
    empty answers, forced closures and retry rescues, and a reader can see why a
    model answered as it did.
    """
    # 0 for the first try, r for the r-th retry, sampled with the seed of retry index r
    retry_index: int
    # How the try fared under the retry rule (see models.model.TryStatus)
    status: TryStatus
    # The validated answer as JSON, response.model_dump(mode="json"): an object, or the bare
    # value of a RootModel constraint. It is the stated answer when that already fit the
    # format (answer_path "stated"), otherwise the copy. None when the copy failed.
    copy: Any
    # What the model stated after its reasoning (see ConstrainedAnswer.free_answer). None
    # after a forced closure.
    free_answer: str | None
    # The free output ended inside its reasoning, which the adapter closed before the copy
    forced_closure: bool
    # The try's models.model.TokenCounts as a dict, or None from an adapter that does not count them
    tokens: dict[str, int | None] | None = None
    # The id of the try's line in the run's trace log, which keeps its whole free output,
    # reasoning included, and its copy text. None when the run wrote no trace log.
    trace_id: str | None = None
    # The caller's checks of this try by check name, each {"passed": ..., "problems": [...]},
    # such as the simulated user's "leak_check". Empty when the caller checks nothing or the
    # try has no text to check.
    checks: dict[str, dict[str, bool | list[str]]] = field(default_factory=dict)
    # Which path gave the answer (see models.model.CopyStatus): "stated" when the stated
    # answer already fit the format, so no copy ran, "copied" or "copy_failed".
    answer_path: CopyStatus | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "AnswerTryRecord":
        return cls(
            retry_index=d["retry_index"],
            status=d["status"],
            copy=d["copy"],
            free_answer=d["free_answer"],
            forced_closure=d["forced_closure"],
            tokens=d["tokens"],
            trace_id=d["trace_id"],
            checks=dict(d["checks"]),
            answer_path=d["answer_path"],
        )


def answer_try_records(answer: AnswerTries,
                       checks: list[dict[str, dict[str, bool | list[str]]]] | None = None) -> list[AnswerTryRecord]:
    """Return the records of one council answer's tries, in order.

    Args:
        answer: The tries of the answer, as Model.generate_batch_with_retries returns them.
        checks: The caller's check results of each try, checks[r] for answer.tries[r], or
            None when the caller checks nothing.
    """
    assert checks is None or len(checks) == len(answer.tries), "Give one check result per try."
    records: list[AnswerTryRecord] = []
    # tries[r] was sampled with retry index r
    for retry_index, answer_try in enumerate(answer.tries):
        constrained = answer_try.answer
        records.append(AnswerTryRecord(
            retry_index=retry_index,
            status=answer_try.status,
            copy=constrained.response.model_dump(mode="json") if constrained.response is not None else None,
            free_answer=constrained.free_answer,
            forced_closure=constrained.forced_closure,
            tokens=asdict(constrained.tokens) if constrained.tokens is not None else None,
            trace_id=constrained.trace_id,
            checks=checks[retry_index] if checks is not None else {},
            answer_path=constrained.status,
        ))
    return records


@dataclass
class ModelVote:
    """One model's vote on one prompt of a council stage or of the feedback grading.

    GenerationTrackingReport lists what the vote means in each stage. A vote that comes
    from the model's own judgment keeps that judgment's tries. A vote that the code computes
    from another answer keeps none, because that answer's own record holds them: the
    comparison votes of Stages 5 and 6, and the solved flags
    of Stage 7.
    """
    # The model's name as its engine loaded it, also in Stage 9
    model_name: str
    # None occurs only for a challenger of Stages 5 or 6 whose SQL was empty or did not run,
    # or whose comparison had no result: it does not count as a vote in Stage 5,
    # and it does not reach the reference in Stage 6.
    # A judge or grader always votes, because a model error is retried and then stops the run.
    vote: bool | int | None
    # Stage 9 only: the label of the competitor category of this comparison
    competitor: str | None = None
    # The tries of the judgment behind the vote, empty for a computed vote
    tries: list[AnswerTryRecord] = field(default_factory=list)
    # Stage 9 only: True when the prompt showed the question's own category as Category A,
    # False when it showed the competitor first. The order is drawn per comparison from its
    # content. vote is the counted outcome, mapped back to the own category: a first
    # answer for the competitor that its confirmation does not repeat gives vote 0. The first
    # answer as given is the copy's answer in tries, "A" or "B", and it named the own category
    # exactly when (answer == "A") == own_category_first. None in other stages.
    own_category_first: bool | None = None
    # True when this model wrote the question (its generator_model), so that the vote is
    # recorded but does not count while another council member votes. In a council
    # of one model, it counts. False for every other model, also on every
    # vote of a question whose writer is not on the council. Every council vote of
    # generation sets it: Stages 3 to 10 and the Stage 7
    # judge votes (validators.validator.mark_writer). The field belongs to every
    # ModelVote, so the benchmark's tracking files hold it too, as null.
    wrote_question: bool | None = None
    # In the feedback votes: True when this grader is the model of the tested system whose
    # feedback it grades, False for every other grader, None when the grading named no system
    # (a direct call), and in generation. The flag only records the grade, which counts like
    # every other one (RECUSAL_RULE), so that the paper can report how often the own grade
    # decided. A separate field from wrote_question, because the system wrote the feedback,
    # not the question.
    is_tested_system: bool | None = None
    # Stage 9 only: a vote for the competitor is asked
    # once more with the two categories swapped, and it counts only if it repeats. True when the
    # judge chose the competitor again, so vote is 1; False when it chose the own category the
    # second time, so vote is 0; None when no second answer was asked, because the first answer
    # named the own category, and in every other stage.
    confirmed_competitor: bool | None = None
    # The tries of that second answer, empty when none was asked
    confirmation_tries: list[AnswerTryRecord] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelVote":
        return cls(
            model_name=d["model_name"],
            vote=d["vote"],
            competitor=d["competitor"],
            tries=[AnswerTryRecord.from_dict(t) for t in d["tries"]],
            own_category_first=d["own_category_first"],
            wrote_question=d["wrote_question"],
            is_tested_system=d["is_tested_system"],
            confirmed_competitor=d["confirmed_competitor"],
            confirmation_tries=[AnswerTryRecord.from_dict(t) for t in d["confirmation_tries"]],
        )


@dataclass
class QuestionVotes:
    """The council's votes on one question: one validation stage's judgment, or the grades of one feedback.

    In a generation stage, question_index is the index of the question in the list that the
    stage checked, and aggregate_result tells whether the question passed the stage's rule.
    In the benchmark's feedback votes, question_index is the index of the conversation in
    Results.conversations (one per category use of a question), and aggregate_result tells
    whether the majority judged the feedback explained.
    """
    question_index: int
    question_text: str
    votes: list[ModelVote]
    aggregate_result: bool
    # The question's stable identifier (Question.question_id), which joins the votes
    # to the question and its generator_model
    question_id: str | None = None

    @classmethod
    def for_question(cls, index: int, question: Question, votes: list[ModelVote], passed: bool) -> "QuestionVotes":
        """The record of the council's votes on the index-th question that a stage checked."""
        return cls(question_index=index, question_text=question.question, votes=votes, aggregate_result=passed,
                   question_id=question.question_id)

    @classmethod
    def from_dict(cls, d: dict) -> "QuestionVotes":
        return cls(
            question_index=d["question_index"],
            question_text=d["question_text"],
            votes=[ModelVote.from_dict(v) for v in d["votes"]],
            aggregate_result=d["aggregate_result"],
            question_id=d["question_id"],
        )


# ---- Generation tracking ----

# Kinds of StageEvent. The removals of Stages 2, 5 and 6, of the duplicate and placeholder
# checks and of the pair rule get events with their reasons: one per removal, and in the
# placeholder check one per placeholder field. Stages 7 and 9 explain theirs through their
# votes: an accepted counted attempt, or a lost competitor.
EVENT_PLACEHOLDER = "placeholder_text"                   # a field is a copy of the output template
EVENT_DUPLICATE = "duplicate"                            # repeats a kept question (detail names it)
# Every reference that Stage 2 removes on its own gets this kind: it fails, times out, returns no
# rows or only NULL values, returns too many columns, averages or sums a column of words, leaves
# its rows open or reads the clock. The event's detail gives the reason, so count reasons, not kinds.
EVENT_REFERENCE_SQL_FAILED = "reference_sql_failed"      # a failing reference and the later Stage 2 rules
EVENT_SAME_RESULTS = "interpretations_not_distinct"      # the two reference queries cannot be told apart
EVENT_REACHED_WITHOUT_EVIDENCE = "reference_reached_without_evidence"  # Stage 5: a counted model reached the reference without the evidence
EVENT_REFERENCE_NOT_REACHED = "reference_not_reached"    # Stage 6: no counted model reached the reference with the information
EVENT_GROUP_PARTNER_REMOVED = "group_partner_removed"    # the other meaning of the question was lost


@dataclass
class StageEvent:
    """One removal reason of a pipeline step, for the tracking file."""
    event: str
    db_id: str
    question_text: str
    # The question's stable identifier (Question.question_id)
    question_id: str | None = None
    ambiguity_group_id: str | None = None
    detail: str | None = None

    @classmethod
    def for_question(cls, event: str, question: Question, detail: str | None = None) -> "StageEvent":
        """Build an event that identifies the question by its id, database, text and ambiguity group."""
        return cls(event=event, db_id=question.db_id, question_text=question.question,
                   question_id=question.question_id, ambiguity_group_id=group_id_of(question), detail=detail)

    @classmethod
    def from_dict(cls, d: dict) -> "StageEvent":
        return cls(
            event=d["event"],
            db_id=d["db_id"],
            question_text=d["question_text"],
            question_id=d["question_id"],
            ambiguity_group_id=d["ambiguity_group_id"],
            detail=d["detail"],
        )


@dataclass
class AttemptJudgment:
    """The council's votes on one model's SQL for a question labelled unanswerable (Stage 7).

    accepted is the majority of the judges' counted votes: Yes must outnumber No. The
    writer's vote is recorded with wrote_question but not counted while another council
    member votes. An accepted attempt of the writer is recorded too, but it does
    not remove the question then: the Stage 7 question_votes mark it with wrote_question.
    In a council of one model, the writer's vote and attempt count.
    """
    question_index: int
    question_id: str | None
    question_text: str
    attempt_model: str
    attempt_sql: str
    judge_votes: list[ModelVote]
    accepted: bool

    @classmethod
    def from_dict(cls, d: dict) -> "AttemptJudgment":
        """Rebuild a saved judgment."""
        return cls(
            question_index=d["question_index"],
            question_id=d["question_id"],
            question_text=d["question_text"],
            attempt_model=d["attempt_model"],
            attempt_sql=d["attempt_sql"],
            judge_votes=[ModelVote.from_dict(v) for v in d["judge_votes"]],
            accepted=d["accepted"],
        )


@dataclass
class ChallengerAttemptRecord:
    """One challenger's SQL for one question in Stages 5, 6 and 7.

    Each stage keeps one record per question and challenger, also for an attempt that gave
    no vote or that the Stage 7 judges did not see. With the SQL saved, a changed rule for
    challenger attempts can be counted again without a model run. The
    comparison with the reference is the vote of the same model in the stage's
    question_votes, which lists the challengers in the same order. An attempt ran when
    row_count is not None.
    """
    # The index of the question in the list that the stage checked, as in QuestionVotes
    question_index: int
    question_id: str | None
    # The challenger
    model_name: str
    # The SQL of the challenger's answer, or None when the answer holds an empty query
    sql: str | None
    # Why the attempt gave no usable result: no SQL (an empty query, a query without
    # result columns such as a comment, or a query that reads no table),
    # an error, the time limit, or in Stages 5 and 6 a comparison without a result.
    # None when the SQL ran with result columns and a table and, in those stages, was compared.
    problem: str | None
    # The rows that the SQL returned, or None when it did not run. In Stage 7 an attempt
    # with no rows or only NULL values counts as not solved.
    row_count: int | None
    # The tries of the challenger's answer. Questions that give the same prompt share one
    # attempt. Only Stage 6 sees ambiguous pairs, and there each meaning has its own
    # prompt, with its hidden knowledge.
    tries: list[AnswerTryRecord]

    @classmethod
    def from_dict(cls, d: dict) -> "ChallengerAttemptRecord":
        return cls(
            question_index=d["question_index"],
            question_id=d["question_id"],
            model_name=d["model_name"],
            sql=d["sql"],
            problem=d["problem"],
            row_count=d["row_count"],
            tries=[AnswerTryRecord.from_dict(t) for t in d["tries"]],
        )


@dataclass
class StageResult:
    """The result of one validation stage, as the tracking file keeps it.

    validities[i] tells whether the i-th question that the stage checked passed it, and
    question_votes holds the council's votes on those questions (empty for a stage without a
    council). events give the removal reasons, challenger_attempts the SQL of the challengers
    of Stages 5, 6 and 7, and attempt_judgments the per-judge votes of Stage 7.
    """
    stage_name: str
    validities: list[bool]
    question_votes: list[QuestionVotes] = field(default_factory=list)
    events: list[StageEvent] = field(default_factory=list)
    attempt_judgments: list[AttemptJudgment] = field(default_factory=list)
    challenger_attempts: list[ChallengerAttemptRecord] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "StageResult":
        return cls(
            stage_name=d["stage_name"],
            validities=d["validities"],
            question_votes=[QuestionVotes.from_dict(qv) for qv in d["question_votes"]],
            events=[StageEvent.from_dict(e) for e in d["events"]],
            attempt_judgments=[AttemptJudgment.from_dict(a) for a in d["attempt_judgments"]],
            challenger_attempts=[ChallengerAttemptRecord.from_dict(a) for a in d["challenger_attempts"]],
        )


def _event_positions(events: list[StageEvent], checked: list[Question]) -> list[int] | None:
    """The index in checked of each event's question, or None when an event matches no question.

    A stage writes its events in the order of its questions, so each event goes to the first
    question at or after the previous event's question whose id, database, text and ambiguity group
    are the event's. Questions that share all four, the two meanings of an ambiguous question
    without ids, are kept or removed together, so it does not matter which of them an event goes to.
    """
    positions: list[int] = []
    start = 0
    for event in events:
        found = next((j for j in range(start, len(checked))
                      if (checked[j].question_id, checked[j].db_id, checked[j].question, group_id_of(checked[j]))
                      == (event.question_id, event.db_id, event.question_text, event.ambiguity_group_id)), None)
        if found is None:
            return None
        positions.append(found)
        start = found
    return positions


def restrict_stage_result(result: StageResult, checked: list[Question], subset: list[Question]) -> StageResult | None:
    """The result that a stage gives on subset, from its result on checked, for a stage whose questions are independent.

    The generator runs the council stages at once on the same questions (ABISS_PARALLEL_STAGES), then
    takes each stage in its turn, on the questions that the earlier stages kept. subset holds those
    questions, as objects of checked, in the order in which the stage would have received them. A stage
    whose verdict and records on each question depend on that question alone (Validator.independent_questions)
    gives on subset the records of those questions, in subset's order, with question_index counted in
    subset: that is what this function returns. Every record keeps its order among the records of its
    question. Group events, which the generator adds after the stage, are not part of result.

    Returns:
        The restricted result, or None when an event matches none of the checked questions, so that
        the caller runs the stage on subset instead.
    """
    position: dict[int, int] = {id(question): k for k, question in enumerate(checked)}
    old_of_new: list[int] = [position[id(question)] for question in subset]
    new_of_old: dict[int, int] = {old: new for new, old in enumerate(old_of_new)}

    def restricted(records: list) -> list:
        kept = [(new_of_old[record.question_index], record) for record in records
                if record.question_index in new_of_old]
        kept.sort(key=lambda pair: pair[0])  # stable: a question's records keep their order
        return [replace(record, question_index=new) for new, record in kept]

    event_positions = _event_positions(result.events, checked)
    if event_positions is None:
        return None
    events = sorted(((new_of_old[old], event) for old, event in zip(event_positions, result.events)
                     if old in new_of_old), key=lambda pair: pair[0])
    return StageResult(
        stage_name=result.stage_name,
        validities=[result.validities[old] for old in old_of_new],
        question_votes=restricted(result.question_votes),
        events=[event for _, event in events],
        attempt_judgments=restricted(result.attempt_judgments),
        challenger_attempts=restricted(result.challenger_attempts),
    )


@dataclass
class GenerationAnswerRecord:
    """One answer of a generation writer, with its tries.

    Phase 1 gives one record per sample of each question request, and Phase 2 one record
    per SQL request. The tries let a check measure the writers' copy fidelity and count
    empty fields and retry rescues by model and category, and the token-cost analysis count the cost
    of the retries.
    """
    model_name: str
    # "question" for a Phase 1 answer, "sql" for a Phase 2 answer
    step: Literal["question", "sql"]
    # By Question.question_id: the questions built from this answer (Phase 1), or the
    # question whose SQL this answer completes (Phase 2)
    question_ids: list[str]
    tries: list[AnswerTryRecord]

    @classmethod
    def from_dict(cls, d: dict) -> "GenerationAnswerRecord":
        return cls(
            model_name=d["model_name"],
            step=d["step"],
            question_ids=list(d["question_ids"]),
            tries=[AnswerTryRecord.from_dict(t) for t in d["tries"]],
        )


@dataclass
class GenerationTrackingReport:
    """The generation tracking file: every stage's decisions, every writer answer and the run manifest.

    docs/OUTPUTS.md documents every field, what a vote means in each stage and how to count
    the removals of each stage. Every council vote records in wrote_question whether its model
    wrote the question, so the decision with every vote counted can be computed again from the file.
    """
    stages: list[StageResult]
    generation_answers: list[GenerationAnswerRecord] = field(default_factory=list)
    run_manifest: dict[str, Any] | None = None

    def save(self, path: str) -> None:
        """Write the tracking file atomically, with indent 2, so a crash never leaves a truncated file."""
        write_text_atomic(path, json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def from_dict(cls, d: dict) -> "GenerationTrackingReport":
        return cls(
            stages=[StageResult.from_dict(s) for s in d["stages"]],
            generation_answers=[GenerationAnswerRecord.from_dict(a) for a in d["generation_answers"]],
            run_manifest=d["run_manifest"],
        )

    @classmethod
    def load(cls, path: str) -> "GenerationTrackingReport":
        """Read a tracking file that save wrote."""
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---- Benchmark tracking ----

@dataclass
class UserLabelRecord:
    """One council member's stage-1 answer (label and SQL nodes) for one simulated-user turn.

    Kept in the tracking files so that the simulator can be audited. The
    tries keep the member's free answer next to each copy, so that the label copies can be
    checked and a human can read why a member chose its label.
    """
    model_name: str
    # Every member has a label, because a label without a valid try stops the run
    label: str
    # Node IDs as the copy gave them. The constraint offers only the IDs of the request's
    # SQL nodes, so every ID exists.
    node_ids: list[int]
    # Every try of the label in order: a failed copy is sampled again
    tries: list[AnswerTryRecord] = field(default_factory=list)
    # True when this member is the model of the tested system that asked the clarification
    # question, False for every other member, None when the call named no system (a direct
    # call). The flag only records the label, which counts like every other one, also in the
    # union of Technical nodes (RECUSAL_RULE).
    is_tested_system: bool | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "UserLabelRecord":
        return cls(
            model_name=d["model_name"],
            label=d["label"],
            node_ids=list(d["node_ids"]),
            tries=[AnswerTryRecord.from_dict(t) for t in d["tries"]],
            is_tested_system=d["is_tested_system"],
        )


@dataclass
class UserAnswerRecord:
    """One council member's answer for one simulated-user turn.

    The member is the first of the turn's drawn order, or a later one after every earlier
    member's answer leaked (UserTurnRecord.answer_order).
    """
    model_name: str
    # The member's answer, stripped of surrounding whitespace: its first try that passed
    # every check, else its try with the fewest problems, the earliest on a tie.
    # A member without a try with text stops the run.
    answer: str
    violations: list[str]  # the problems that the answer checks found in answer
    clean: bool  # a try passed every check, so the turn needs no later member
    # Every try in order: the first sample, then the retries after a failed copy, an empty
    # text or a leak, at most three in all. The text of a try is copy["answer"],
    # and its checks hold the result of each answer check, empty for a try
    # without text.
    tries: list[AnswerTryRecord] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "UserAnswerRecord":
        return cls(
            model_name=d["model_name"],
            answer=d["answer"],
            violations=list(d["violations"]),
            clean=d["clean"],
            tries=[AnswerTryRecord.from_dict(t) for t in d["tries"]],
        )


@dataclass
class UserTurnRecord:
    """The record of one simulated-user turn: the members' labels, the winning label and the answer.

    question_index is the index of the conversation in Results.conversations of its
    system, as in the feedback votes. Inside users.simulated_user it is the index in the
    batch that the simulated user received, and the benchmark maps it. Besides the votes
    the record keeps the simulator's diagnostics.

    A council turn whose winning label is Irrelevant, after a tie too, gets its style's
    fixed sentence. It keeps its labels, but answer_order and answer_records are
    empty, answer_model is None, and fixed_refusal stays False, because the council
    labelled it. winning_label is the turn's final label: a turn whose vote gave Technical
    without a reference line records Irrelevant, gets the same fixed sentence, and sets
    technical_without_node. Under a Relevant or Technical
    winning label, one member answers: the first of the turn's drawn order, or the next one
    after an answer that leaked in all its tries.
    """
    question_index: int
    interaction_step: int
    # (model_name, label) of every member, because a label without a valid try stops the
    # run. Empty for a fixed refusal.
    per_model_labels: list[tuple[str, str]]
    winning_label: str
    # True when every member voted the same label. It compares the members' votes with each
    # other, not with winning_label, so an all-Technical vote that became Irrelevant for want
    # of a reference line is unanimous too. A fixed refusal, which has no votes, is unanimous.
    unanimous: bool
    # Unanswerable question: fixed refusal sentence, no council call
    fixed_refusal: bool = False
    label_records: list[UserLabelRecord] = field(default_factory=list)
    resolved_fragments: list[str] = field(default_factory=list)
    # The vote gave Technical, but the Technical voters' nodes gave no reference line (the
    # node check failed, or no line resulted), so winning_label is Irrelevant and the turn got
    # its style's fixed sentence. per_model_labels and label_records keep the members' labels
    # and nodes.
    technical_without_node: bool = False
    # The council members in the turn's drawn order, seeded on the question and the step:
    # the first answers, a later one only after every earlier one leaked. Empty for a fixed
    # refusal and an Irrelevant turn.
    answer_order: list[str] = field(default_factory=list)
    # The answer of every member that was asked, in drawn order; empty for a fixed refusal
    # and an Irrelevant turn
    answer_records: list[UserAnswerRecord] = field(default_factory=list)
    # Every member's answer leaked in all its tries, so the answer with the fewest problems
    # was used, the earliest in drawn order on a tie
    all_answers_leaked: bool = False
    # Council member whose answer was used. None for a fixed refusal and an Irrelevant turn
    answer_model: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "UserTurnRecord":
        return cls(
            question_index=d["question_index"],
            interaction_step=d["interaction_step"],
            per_model_labels=[tuple(x) for x in d["per_model_labels"]],
            winning_label=d["winning_label"],
            unanimous=d["unanimous"],
            fixed_refusal=d["fixed_refusal"],
            label_records=[UserLabelRecord.from_dict(r) for r in d["label_records"]],
            resolved_fragments=list(d["resolved_fragments"]),
            technical_without_node=d["technical_without_node"],
            answer_order=list(d["answer_order"]),
            answer_records=[UserAnswerRecord.from_dict(r) for r in d["answer_records"]],
            all_answers_leaked=d["all_answers_leaked"],
            answer_model=d["answer_model"],
        )


@dataclass
class BenchmarkTrackingReport:
    """The council tracking file of one system's benchmark run, next to its result file.

    relevancy_votes holds every simulated-user turn, the fixed refusals included, and
    feedback_votes the graders' votes on each graded feedback. In both, question_index is
    the conversation's index in Results.conversations of the result file.
    benchmarks/run_setup.write_outputs writes it atomically.

    No council member is excluded from any step (RECUSAL_RULE): when the system is also a
    council model, that model's label and grade count like the others, and it can be drawn
    to answer. Its labels and grades are flagged with is_tested_system, so that the paper
    can report how often they decided the label or the grade.
    """
    relevancy_votes: list[UserTurnRecord]
    feedback_votes: list[QuestionVotes]

    @classmethod
    def from_dict(cls, d: dict) -> "BenchmarkTrackingReport":
        return cls(
            relevancy_votes=[UserTurnRecord.from_dict(v) for v in d["relevancy_votes"]],
            feedback_votes=[QuestionVotes.from_dict(v) for v in d["feedback_votes"]],
        )
