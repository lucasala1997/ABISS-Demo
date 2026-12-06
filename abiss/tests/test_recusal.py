"""Tests of the self-vote rule: in generation no model judges its own work, and in the benchmark
every council model counts, with its own system's labels and grades flagged.

In generation, every council model is still asked about each question, and every vote is
recorded with wrote_question, but the vote of the question's writer does not count: in the
yes/no stages, in the challenges, in the unsolvability attempts and judge votes, and in the
category-consistency comparisons. A query that passes every meaning of an ambiguous pair
still removes the pair, also when the writer wrote it, because EX checks it.

In the benchmark, no council member is excluded from any step. A council
model tested as a system labels, grades and can be drawn to answer its own system's
conversations like the others, and its labels and grades count. They are only flagged with
is_tested_system, so that the self-preference can be measured. The council models are named
by paths and the writers and systems by folder names, as in a real run, so the tests also
exercise the folder-name match.
"""
from dataclasses import asdict
import json

import pytest

from agents.system import System
from benchmarks.benchmark import RECUSAL_RULE, Benchmark
from categories import get_all_categories
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from dataset_dataclasses.benchmark import CategoryUse, RelevancyLabel, SystemResponse
from dataset_dataclasses.council_tracking import BenchmarkTrackingReport, GenerationTrackingReport, ModelVote
from dataset_dataclasses.question import Question, QuestionUnanswerable, QuestionStyle, QuestionDifficulty
from generators.prompts.sql_prompt import SQLGenerationResponse
from evaluators.feedback import Feedback
from generators.generator import Generator, model_tag
from tests.helpers.benchmark import DummyDBDataset, FakeGrader, graded_conversation
from tests.helpers.prompts import STUB_DB
from tests.helpers.generation import (
    Answer, PathNamedCouncil, ScriptedModel, question, interpretation, sql_answer, stage9_judge,
)
from tests.helpers.users import (
    SQL as USER_SQL, FakeCouncilModel, user_turn, make_user, irrelevant, relevant, says, technical,
)
from users.answer_check import EMPTY_SCHEMA
from users.answer_draw import answerer_key, answerer_order
from users.prompts.user_label_prompt import UserClassifySolvable
from users.sql_ast import format_nodes_as_nl, parse_sql_to_nodes
from users.simulated_user import SimulatedUser
from utils.model_configs import is_own_model, model_folder_name
from validators.category_conformance import CategoryConformance
from validators.category_consistency import CategoryConsistency
from validators.evidence_necessity import EvidenceNecessity
from validators.feedback_quality_check import FeedbackQualityCheck
from validators.gt_satisfaction import GTSatisfaction
from validators.prompts.category_conformance_prompt import CategoryConformanceResponse
from validators.prompts.feedback_quality_check_prompt import FeedbackQualityCheckResponse
from validators.prompts.sql_judge_prompt import GTSatisfactionResponse
from validators.prompts.style_conformance_prompt import StyleConformanceResponse
from validators.style_conformance import StyleConformance
from validators.unsolvability_verification import UnsolvabilityVerification
from validators.validator import counted_votes, mark_writer, writer_flags


# The council, named by paths, and the writer as generation records it: a folder name
GPT: str = "/models/gpt-oss-120b"
QWEN: str = "/models/Qwen3.5"
NEMOTRON: str = "/models/Nemotron"
WRITER: str = "gpt-oss-120b"

NAMES_SQL: str = "SELECT name FROM items"
# On an answerable question a Technical label can select only the aggregate, node 1
COUNT_SQL: str = "SELECT COUNT(*) FROM items"
PRICES_SQL: str = "SELECT price FROM items"
IDS_SQL: str = "SELECT id FROM items"
FAILING_SQL: str = "SELECT nope FROM items"


def written_by(questions: list[Question], writer: str | None = WRITER) -> list[Question]:
    """The questions with their writer set, as generation records it."""
    for q in questions:
        q.generator_model = writer
    return questions


def unanswerable(text: str) -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question=text, evidence=None, sql=None,
                                category=MissingSchemaEntitiesCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE,
                                hidden_knowledge="The table has no colour column.", is_solvable=False)


def votes_of(result, index: int = 0) -> list[bool | int | None]:
    return [v.vote for v in result.question_votes[index].votes]


def writers_of(votes: list[ModelVote]) -> list[bool | None]:
    return [v.wrote_question for v in votes]


class TestSharedRule:
    """The one mechanism of every stage: mark_writer records the writer, counted_votes leaves its vote out."""

    def test_writer_flags_and_counted_votes(self):
        def votes() -> list[ModelVote]:
            return [ModelVote(GPT, True), ModelVote(QWEN, True), ModelVote(NEMOTRON, False)]

        cases = [(WRITER, [True, False, False]), ("another-model", [False, False, False])]
        for writer, expected in cases:
            recorded = votes()
            mark_writer(written_by([question()], writer)[0], recorded)
            assert writers_of(recorded) == expected
            # Only the writer's vote is left out; a writer outside the council leaves every vote counted
            assert [v.model_name for v in counted_votes(recorded)] == (
                [QWEN, NEMOTRON] if writer == WRITER else [GPT, QWEN, NEMOTRON])
        # Generation records the writer of every question, so a question without one is refused
        with pytest.raises(ValueError, match="generator_model"):
            mark_writer(written_by([question()], None)[0], votes())

    def test_the_writer_is_matched_by_its_folder_name(self):
        # Generation records the writer as a folder name, and the council names its models by paths
        q = written_by([question()], model_tag(ScriptedModel("/models/gpt-oss-120b/", sql_answer(NAMES_SQL))))[0]
        assert q.generator_model == WRITER
        # A trailing slash or another parent folder still matches; a name that only contains the writer's does not
        assert writer_flags(q, ["/models/gpt-oss-120b/", "/models/Qwen3", "/models/gpt-oss-120b-v2"]) == [
            True, False, False]
        assert is_own_model("/elsewhere/gpt-oss-120b", GPT) is True
        # Two council models with the writer's folder name cannot be told apart, so neither counts
        votes = [ModelVote("/a/gpt-oss-120b", True), ModelVote("/b/gpt-oss-120b", True), ModelVote("/a/Qwen3", False)]
        mark_writer(q, votes)
        assert writers_of(votes) == [True, True, False]
        assert [v.model_name for v in counted_votes(votes)] == ["/a/Qwen3"]

    def test_the_writer_counts_when_it_is_the_only_voter(self):
        # In a council of one model the writer is the
        # only voter, so its vote counts. With another member, it is left out.
        q = written_by([question()])[0]
        alone = [ModelVote(GPT, False)]
        mark_writer(q, alone)
        assert writers_of(alone) == [True]
        assert counted_votes(alone) == alone
        with_another = [ModelVote(GPT, False), ModelVote(QWEN, True)]
        mark_writer(q, with_another)
        assert [v.model_name for v in counted_votes(with_another)] == [QWEN]
        assert counted_votes([]) == []


# Each yes/no stage, with the question type it checks and its response
YES_NO_STAGES = [
    pytest.param(CategoryConformance, lambda text: question(text),
                 lambda yes: CategoryConformanceResponse(belongs_to_category="Yes" if yes else "No"), id="stage3"),
    pytest.param(GTSatisfaction, lambda text: question(text),
                 lambda yes: GTSatisfactionResponse(answer="Yes" if yes else "No"), id="stage4"),
    pytest.param(FeedbackQualityCheck, unanswerable,
                 lambda yes: FeedbackQualityCheckResponse(is_valid="Yes" if yes else "No"), id="stage8"),
    pytest.param(StyleConformance, lambda text: question(text),
                 lambda yes: StyleConformanceResponse(style_matches="Yes" if yes else "No"), id="stage10"),
]

# (writer, Qwen, Nemotron) per question, and whether the question passes: the two counted
# votes, those of the models other than the writer, must both say Yes
VOTE_PATTERNS: list[tuple[str, tuple[bool, bool, bool], bool]] = [
    ("Case alpha: which items are there?", (True, True, False), False),
    ("Case bravo: which items are there?", (False, True, True), True),
    ("Case charlie: which items are there?", (True, True, True), True),
    ("Case delta: which items are there?", (False, True, False), False),
]


def yes_no_council(response) -> list[ScriptedModel]:
    """Three judges whose vote on each question follows VOTE_PATTERNS, found by the question's text."""
    def judge(position: int) -> Answer:
        def answer(call, text, constraint):
            [votes] = [votes for key, votes, _ in VOTE_PATTERNS if key in text]
            return response(votes[position])
        return answer
    return [ScriptedModel(GPT, judge(0)), ScriptedModel(QWEN, judge(1)), ScriptedModel(NEMOTRON, judge(2))]


class TestYesNoStages:
    """In every yes/no stage only the two models other than the writer count, and a tie rejects."""

    @pytest.mark.parametrize("stage, build, response", YES_NO_STAGES)
    def test_only_the_two_other_models_count(self, db, stage, build, response):
        models = yes_no_council(response)
        questions = written_by([build(text) for text, _, _ in VOTE_PATTERNS])
        result = stage(db, models).validate(questions)
        assert result.validities == [passes for _, _, passes in VOTE_PATTERNS]
        assert [qv.aggregate_result for qv in result.question_votes] == result.validities
        for i, (_, votes, _) in enumerate(VOTE_PATTERNS):
            # Every vote is recorded, the writer's included
            assert votes_of(result, i) == list(votes)
            assert writers_of(result.question_votes[i].votes) == [True, False, False]
        # The writer is still asked about its own questions
        assert len(models[0].calls) == 1 and len(models[0].calls[0]) == len(VOTE_PATTERNS)


class TestChallengerStages:
    """In the challenge of the evidence-necessity stage the writer writes SQL and is recorded, but
    only the other challengers count."""

    def test_evidence_necessity_ignores_the_writers_reach(self, db):
        # Only the writer reproduces the reference without the evidence. Counting every vote
        # would remove the question, but the writer's own query does not count.
        models = [ScriptedModel(GPT, sql_answer(NAMES_SQL)), ScriptedModel(QWEN, sql_answer(PRICES_SQL)),
                  ScriptedModel(NEMOTRON, sql_answer(PRICES_SQL))]
        result = EvidenceNecessity(db, models).validate(written_by([question()]))
        assert result.validities == [True]
        assert votes_of(result) == [True, False, False]
        assert writers_of(result.question_votes[0].votes) == [True, False, False]

    def test_evidence_necessity_without_a_usable_vote_of_another_challenger(self, db):
        # The writer reaches the reference and the other challengers write unusable SQL, so no
        # counted challenger reaches it, and the question stays without an event
        models = [ScriptedModel(GPT, sql_answer(NAMES_SQL)), ScriptedModel(QWEN, sql_answer(FAILING_SQL)),
                  ScriptedModel(NEMOTRON, sql_answer("SELECT name FROM nowhere"))]
        result = EvidenceNecessity(db, models).validate(written_by([question()]))
        assert result.validities == [True]
        assert votes_of(result) == [True, None, None]
        assert result.events == []


def challenger_and_judge(sql: str, accept: bool) -> Answer:
    """A model that writes sql as a challenger and judges every unsolvability attempt with a fixed verdict."""
    def answer(call, text, constraint):
        if constraint is SQLGenerationResponse:
            return SQLGenerationResponse(sql=sql)
        return GTSatisfactionResponse(answer="Yes" if accept else "No")
    return answer


class TestUnsolvability:
    """In the unsolvability stage the writer's attempt and the writer's judge votes are recorded but do not count."""

    def test_the_writers_attempt_does_not_count(self, db):
        # Only the writer answers the question, and every judge accepts its answer
        models = [ScriptedModel(GPT, challenger_and_judge(NAMES_SQL, accept=True)),
                  ScriptedModel(QWEN, challenger_and_judge("SELECT colour FROM items", accept=True)),
                  ScriptedModel(NEMOTRON, challenger_and_judge("SELECT name FROM colours", accept=True))]
        result = UnsolvabilityVerification(db, models).validate(written_by([unanswerable("What colour is each item?")]))
        assert result.validities == [True]
        # The writer's attempt is judged and recorded, and its question vote marks it
        [judgment] = result.attempt_judgments
        assert judgment.attempt_model == GPT and judgment.accepted
        assert writers_of(judgment.judge_votes) == [True, False, False]
        assert votes_of(result) == [True, False, False]
        assert writers_of(result.question_votes[0].votes) == [True, False, False]

    def test_the_writers_judge_vote_does_not_count(self, db):
        # Only Qwen answers. The writer and Qwen itself accept the attempt, Nemotron rejects it,
        # so the two counted judges tie and the attempt is not accepted. With every judge
        # counted, two of three would accept it and remove the question.
        models = [ScriptedModel(GPT, challenger_and_judge(FAILING_SQL, accept=True)),
                  ScriptedModel(QWEN, challenger_and_judge(NAMES_SQL, accept=True)),
                  ScriptedModel(NEMOTRON, challenger_and_judge(FAILING_SQL, accept=False))]
        result = UnsolvabilityVerification(db, models).validate(written_by([unanswerable("What colour is each item?")]))
        assert result.validities == [True]
        [judgment] = result.attempt_judgments
        assert judgment.attempt_model == QWEN and not judgment.accepted
        assert [v.vote for v in judgment.judge_votes] == [True, True, False]
        assert writers_of(judgment.judge_votes) == [True, False, False]


class TestCategoryConsistency:
    """In the category-consistency stage the writer's votes are recorded but not counted, and the strict
    majority applies to the rest."""

    def test_the_writers_votes_do_not_count(self, db):
        # The writer and Qwen prefer the own category, Nemotron the competitor: two to one
        # with every vote, a tie of the two counted votes without the writer's
        models = [ScriptedModel(GPT, stage9_judge(prefer_own=True)), ScriptedModel(QWEN, stage9_judge(prefer_own=True)),
                  ScriptedModel(NEMOTRON, stage9_judge(prefer_own=False))]
        pair = written_by([interpretation("SELECT name FROM items WHERE price > 5", "Above 5.", "g1"),
                           interpretation("SELECT name FROM items WHERE price > 8", "Above 8.", "g1")])
        result = CategoryConsistency(db, models, get_all_categories()).validate(pair)
        assert result.validities == [False, False]
        for qv in result.question_votes:
            assert qv.votes and len(qv.votes) % 3 == 0
            assert writers_of(qv.votes) == [True, False, False] * (len(qv.votes) // 3)


class TestRecusalReport:
    """The records keep every vote with its writer flag, so the writer rule's effect can be counted after a run."""

    def test_the_pipeline_records_the_writer_on_every_council_vote(self, db, tmp_path):
        names, prices = "## Question\n**Natural Language Question:** List the item names.\n", "## Question\n**Natural Language Question:** What does each item cost?\n"
        above_5, above_8 = "**Hidden Knowledge:** Above 5.\n", "**Hidden Knowledge:** Above 8.\n"
        reached: dict[str, str] = {names: NAMES_SQL, prices: PRICES_SQL, above_5: "SELECT name FROM items WHERE price > 5",
                                   above_8: "SELECT name FROM items WHERE price > 8"}
        gpt, qwen = PathNamedCouncil(GPT, reached), PathNamedCouncil(QWEN, reached)
        candidates: list[Question] = written_by([
            interpretation("SELECT name FROM items WHERE price > 5", "Above 5.", "g_w", text="Expensive items?"),
            interpretation("SELECT name FROM items WHERE price > 8", "Above 8.", "g_w", text="Expensive items?"),
            Question(db_id="shop", question="List the item names.", evidence=None, sql=NAMES_SQL,
                     category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                     question_difficulty=QuestionDifficulty.SIMPLE),
            # An Answerable With Evidence question, for the evidence-necessity stage, with another
            # reference, so that duplicate removal keeps it
            question("What does each item cost?", sql=PRICES_SQL),
            unanswerable("What colour is each item?"),
        ], writer=model_tag(gpt))
        generator = Generator(db=db, writer_models=[], council_models=[gpt, qwen], competitor_categories=get_all_categories(),
                              n_samples=1, seed=42, intermediate_results_folder=str(tmp_path / "run"))
        generator.start_run({"test": 1}, resume=False)
        _, report = generator.validate(candidates)

        council_stages = {stage.stage_name: stage for stage in report.stages if stage.question_votes}
        assert set(council_stages) == {"category_conformance", "gt_satisfaction", "evidence_necessity",
                                       "information_sufficiency",
                                       "unsolvability_verification", "feedback_quality_check",
                                       "category_consistency", "style_conformance"}
        for stage in council_stages.values():
            for qv in stage.question_votes:
                assert writers_of(qv.votes) == [True, False] * (len(qv.votes) // 2), stage.stage_name
        judgments = council_stages["unsolvability_verification"].attempt_judgments
        assert judgments and all(writers_of(j.judge_votes) == [True, False] for j in judgments)

        # The flags survive the tracking file, so the recusal count can be made after the run
        path = str(tmp_path / "tracking.json")
        report.save(path)
        loaded: GenerationTrackingReport = GenerationTrackingReport.load(path)
        assert loaded == report


# ---------------------------------------------------------------------------
# The benchmark: a council model tested as a system labels, grades and can answer its own
# system's conversations, and its labels and grades count. They are only flagged.
# ---------------------------------------------------------------------------

# The system as the benchmark names it: the folder name of its model (System.agent_name)
SYSTEM: str = "Qwen3.5"


def grades(*patterns: list[str]) -> list[FakeGrader]:
    """Three graders, GPT-OSS, Qwen3.5 and Nemotron, each with its scripted grades per call."""
    return [FakeGrader(GPT, [list(p[0]) for p in patterns]), FakeGrader(QWEN, [list(p[1]) for p in patterns]),
            FakeGrader(NEMOTRON, [list(p[2]) for p in patterns])]


def flags(votes) -> list[bool | None]:
    return [vote.is_tested_system for vote in votes]


class TestFeedbackGrading:
    """The feedback grades: the system's own grader grades, is flagged, and counts like the others."""

    def test_the_systems_own_grader_is_flagged_and_counted(self):
        # GPT-OSS and the system's own model accept, Nemotron rejects: two to one
        conversation = graded_conversation("q0", explained=None)
        [tracking] = Feedback(STUB_DB, grades((["Yes"], ["Yes"], ["No"]))).evaluate(  # type: ignore[arg-type]
            [conversation], system_model=SYSTEM)
        assert conversation.explained is True and tracking.aggregate_result is True
        assert [v.vote for v in tracking.votes] == [True, True, False]
        assert flags(tracking.votes) == [False, True, False]
        # Another caller that names no system leaves the flags None
        conversation = graded_conversation("q0", explained=None)
        [tracking] = Feedback(STUB_DB, grades((["Yes"], ["Yes"], ["No"]))).evaluate([conversation])  # type: ignore[arg-type]
        assert conversation.explained is True and flags(tracking.votes) == [None, None, None]


class TestUserLabels:
    """The simulated user's labels: the system's own member labels, is flagged, and counts like the others."""

    def test_the_systems_own_label_is_flagged_and_counted(self):
        # Technical by two to one, the system's own label included, and its node enters the union
        members = [FakeCouncilModel(GPT, label=technical(1), answer=says("Only the names.")),
                   FakeCouncilModel(QWEN, label=technical(2), answer=says("Sorted by date.")),
                   FakeCouncilModel(NEMOTRON, label=relevant, answer=says("Recent ones."))]
        [votes] = make_user(members).get_response([user_turn()], system_models=[SYSTEM])
        assert votes.winning_label == RelevancyLabel.TECHNICAL.value
        assert [record.label for record in votes.label_records] == ["Technical", "Technical", "Relevant"]
        assert flags(votes.label_records) == [False, True, False]
        assert votes.resolved_fragments == format_nodes_as_nl(parse_sql_to_nodes(USER_SQL), {1, 2})

    def test_the_systems_own_model_can_be_drawn_to_answer(self):
        """The draw ignores the system, so on a turn that draws Qwen3.5 first, Qwen3.5 answers its own system."""
        conversation = next(conv for conv in (user_turn(question=f"Show me recent students {i}") for i in range(200))
                            if answerer_order([GPT, QWEN, NEMOTRON], answerer_key(conv))[0] == 1)
        members = [FakeCouncilModel(name, label=relevant, answer=says(f"Answer of {name}."))
                   for name in (GPT, QWEN, NEMOTRON)]
        [votes] = make_user(members).get_response([conversation], system_models=[SYSTEM])
        assert votes.answer_model == QWEN
        assert conversation.interactions[-1].user_response == f"Answer of {QWEN}."

    def test_a_council_of_only_the_systems_own_model_labels_answers_and_grades(self):
        """No council is refused for its tested system, because no vote is set aside."""
        members = [FakeCouncilModel(QWEN, label=relevant, answer=says("The last 6 months."))]
        conversation = user_turn()
        [votes] = make_user(members).get_response([conversation], system_models=[SYSTEM])
        assert (votes.winning_label, votes.answer_model, flags(votes.label_records)) == (
            RelevancyLabel.RELEVANT.value, QWEN, [True])
        graded = graded_conversation("q0", explained=None)
        [tracking] = Feedback(STUB_DB, [FakeGrader(QWEN, [["Yes"]])]).evaluate([graded], system_model=SYSTEM)  # type: ignore[arg-type]
        assert graded.explained is True and flags(tracking.votes) == [True]


# ---------------------------------------------------------------------------
# A real run's user call: several systems' conversations in one call, with fixed refusals
# between the pending turns, and small chunks
# ---------------------------------------------------------------------------

MIXED_COUNCIL: list[str] = ["/models/gpt-oss-120b", "/m2/Qwen3.5-122B-A10B-FP8/",
                            "/models/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]
MIXED_SYSTEMS: list[str] = ["Qwen2.5-7B-Instruct", "gpt-oss-120b", "Qwen3.5-122B-A10B-FP8",
                            "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]


class _AlwaysAskSystem(System):
    """Asks at step 0 on every question, so the unanswerable ones become fixed refusals between pending turns.

    It predicts each question's gold category and at step 1 gives feedback on an unanswerable question and SQL on
    the others. It sees only the gold-free views, so it looks the gold categories up by the text of mixed_questions.
    """

    def __init__(self, agent_name: str) -> None:
        super().__init__(agent_name=agent_name, categories=get_all_categories(), max_steps=1)
        self.gold = {question.question: question.category for question in mixed_questions()}

    def get_category(self, questions):
        return [self.gold[q.question] for q in questions]

    def get_system_response(self, conversations, categories_to_use, current_steps):
        responses: list[SystemResponse] = []
        for conversation, step in zip(conversations, current_steps):
            if step == 0:
                # The question names its system, so a test can find the system of every turn
                responses.append(SystemResponse(system_question=f"Which ones do you mean? ({self.agent_name})"))
            elif not self.gold[conversation.question.question].is_solvable():
                responses.append(SystemResponse(system_feedback="The table has no colour column."))
            else:
                responses.append(SystemResponse(system_sql=NAMES_SQL))
        return responses


class _ModelGrader(FakeGrader):
    """A grader whose grade depends only on its own model: GPT-OSS and Qwen3.5 say Yes, Nemotron No."""

    def __init__(self, name: str) -> None:
        super().__init__(name, [])

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        grade = "No" if "Nemotron" in self.model_name else "Yes"
        self.scripted_grades.append([grade] * len(prompts))
        return super().answer_batch(prompts, constraints, retry_index, sample_index)


def mixed_questions() -> list[Question]:
    """Three answerable, three unanswerable and three ambiguous questions, interleaved."""
    questions: list[Question] = []
    for i in range(3):
        questions.append(Question(db_id="db_0", question=f"List the item names {i}.", evidence=None, sql=COUNT_SQL,
                                  category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                                  question_difficulty=QuestionDifficulty.SIMPLE))
        questions.append(QuestionUnanswerable(db_id="db_0", question=f"What colour is item {i}?", evidence=None,
                                              sql=None, category=MissingSchemaEntitiesCategory(),
                                              question_style=QuestionStyle.FORMAL,
                                              question_difficulty=QuestionDifficulty.SIMPLE,
                                              hidden_knowledge="The table has no colour column.", is_solvable=False))
        questions.append(interpretation(NAMES_SQL, "Above 5.", f"g{i}", text=f"Which items are expensive {i}?"))
    for q in questions:
        q.db_id = "db_0"
    return questions


def mixed_council() -> list[FakeCouncilModel]:
    """GPT-OSS and Qwen3.5 label Relevant (Technical where Relevant is not offered), Nemotron Irrelevant.

    So every turn gets Relevant or Technical by two to one, for every system: the label of a
    council system's own model counts like the others. A Technical label selects the aggregate
    of the answerable questions, because a Technical turn without a reference line is
    Irrelevant.
    """
    def positive(prompt, constraint):
        if constraint.__mro__[1] is UserClassifySolvable:
            return constraint(relevancy="Relevant", node_ids=[])
        return constraint(relevancy="Technical", node_ids=[1])
    labels = {MIXED_COUNCIL[0]: positive, MIXED_COUNCIL[1]: positive, MIXED_COUNCIL[2]: irrelevant}
    return [FakeCouncilModel(name, label=labels[name], answer=says(f"Answer of {model_folder_name(name)}."))
            for name in MIXED_COUNCIL]


def mixed_benchmark(chunk: int, names: list[str] = MIXED_SYSTEMS, models: list[str] | None = None) -> Benchmark:
    """The four systems, named by their models unless names and models say otherwise (--system_names)."""
    user = SimulatedUser(DummyDBDataset(), mixed_council(), "council")  # type: ignore[arg-type]
    # The dummy dataset has no database file, so the leak check's schema names and the reference
    # lines' column descriptions (none) are given directly
    user._schema_cache["db_0"] = EMPTY_SCHEMA
    user._column_descriptions_cache["db_0"] = {}
    benchmark = Benchmark(db_dataset=DummyDBDataset(), systems=[_AlwaysAskSystem(name) for name in names],  # type: ignore[arg-type]
                          user=user,
                          max_steps=1, category_uses=[CategoryUse.GROUND_TRUTH, CategoryUse.NO_CATEGORY],
                          run_metadata={"db_name": "dummy_db"}, user_chunk_size=chunk,
                          feedback_models=[_ModelGrader(name) for name in MIXED_COUNCIL],
                          system_models=models)
    # Only FB: the other evaluators need a database file
    benchmark.evaluators = [evaluator for evaluator in benchmark.evaluators if isinstance(evaluator, Feedback)]
    return benchmark


def check_mixed_outputs(outputs, models: dict[str, str] | None = None) -> None:
    """Every label and grade carries the flag of its own conversation's system, and survives the tracking file.

    models maps a system's name to its model when the two differ; by default each system is
    named by its model.
    """
    labelled: int = 0
    graded: int = 0
    for results, tracking in outputs:
        name: str = results.agent_name
        system: str = (models or {}).get(name, name)
        for votes in tracking.relevancy_votes:
            conversation = results.conversations[votes.question_index]
            assert f"({name})" in conversation.interactions[votes.interaction_step].system_response.system_question
            if votes.fixed_refusal:
                assert not votes.label_records
                continue
            assert flags(votes.label_records) == [model_folder_name(r.model_name) == system for r in votes.label_records]
            # Every label counts, so no system's own label turns a two-to-one into a tie
            assert votes.winning_label != RelevancyLabel.IRRELEVANT.value
            labelled += 1
        for graded_feedback in tracking.feedback_votes:
            assert flags(graded_feedback.votes) == [model_folder_name(v.model_name) == system
                                                   for v in graded_feedback.votes]
            assert graded_feedback.aggregate_result is True
            assert results.conversations[graded_feedback.question_index].explained is True
            graded += 1
        assert results.run_metadata["recusal"] == RECUSAL_RULE
        # The tracking file, written as JSON and read back, keeps every flag
        loaded = BenchmarkTrackingReport.from_dict(json.loads(json.dumps(asdict(tracking))))
        assert loaded == tracking
        true_flags: int = (sum(r.is_tested_system is True for v in loaded.relevancy_votes for r in v.label_records)
                           + sum(vote.is_tested_system is True for f in loaded.feedback_votes for vote in f.votes))
        # 2 uses x 6 solvable questions labelled and 2 uses x 3 unanswerable questions graded
        assert true_flags == (18 if system in MIXED_SYSTEMS[1:] else 0)
    # 4 systems x 2 uses x 6 solvable questions get council labels; 4 x 2 x 3 unanswerable get grades
    assert (labelled, graded) == (4 * 2 * 6, 4 * 2 * 3)


class TestMixedSystems:
    """The benchmark passes each conversation's own system to the simulated user and to the graders, in a
    user call that mixes four systems, with fixed refusals between pending turns and small chunks."""

    @pytest.mark.parametrize("chunk", [1, 2, 5, 1000])
    def test_every_label_and_grade_carries_its_own_systems_flag(self, chunk):
        """The run grades the four systems' feedback together, so each grader loads once and is called once."""
        benchmark = mixed_benchmark(chunk)
        check_mixed_outputs(benchmark.run(mixed_questions()))
        graders = [evaluator for evaluator in benchmark.evaluators if isinstance(evaluator, Feedback)][0].models
        assert [(grader.loads, len(grader.calls)) for grader in graders] == [(1, 1)] * 3

    def test_the_flags_follow_each_systems_model_not_its_name(self):
        """With --system_names, two systems on one council model both carry its flags, and a system named like a
        council model that is not its own carries none."""
        names = ["first", "second", "gpt-oss-120b", "fourth"]
        models = ["gpt-oss-120b", "gpt-oss-120b", "Qwen2.5-7B-Instruct", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]
        outputs = mixed_benchmark(1000, names=names, models=models).run(mixed_questions())
        assert [results.agent_name for results, _ in outputs] == names
        check_mixed_outputs(outputs, models=dict(zip(names, models)))

    def test_a_model_list_of_another_length_is_refused(self):
        with pytest.raises(ValueError, match="2 models for 4 systems"):
            mixed_benchmark(1000, models=MIXED_SYSTEMS[:2])

    def test_flags_survive_a_resume_in_the_label_stage(self, tmp_path):
        folder = str(tmp_path / "intermediate")
        benchmark = mixed_benchmark(3)
        qwen = benchmark.user.models[1]
        label = qwen.script["label"]
        calls: list[int] = []

        def failing(prompt, constraint):
            calls.append(1)
            if len(calls) == 5:
                raise RuntimeError("stop in the label stage")
            return label(prompt, constraint)
        qwen.script["label"] = failing
        with pytest.raises(RuntimeError, match="stop in the label stage"):
            benchmark.run(mixed_questions(), intermediate_results_folder=folder)
        check_mixed_outputs(mixed_benchmark(3).run(mixed_questions(), intermediate_results_folder=folder,
                                                   resume=True))
