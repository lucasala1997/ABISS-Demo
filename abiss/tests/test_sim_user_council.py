"""Tests for the simulated-user council.

Every member labels each clarification question (Relevant, Technical or Irrelevant, with the
SQL nodes that a Technical question concerns), and every label counts. The constraint of each
label offers only the nodes of that request. An Irrelevant winning label, or a tie, gets the
style's fixed sentence without an answer. Otherwise one member answers: the first of the
turn's drawn order, and the next one only after an answer that leaked in all its tries. A
request whose copy fails is sampled again, and a request without a valid try after three
tries stops the run. A member loads only for the stages in which it has work.
"""
from copy import deepcopy
from dataclasses import asdict
import random

import pytest
from pydantic import ValidationError

from dataset_dataclasses.benchmark import CategoryUse, RelevancyLabel
from dataset_dataclasses.council_tracking import UserTurnRecord
from dataset_dataclasses.question import QuestionStyle
from models.model import NoValidAnswerError
from tests.helpers.users import (
    SQL, FakeCouncilModel, answerable_user_turn, user_turn, make_user, answer_prompts, irrelevant, relevant, says, technical,
)
from users.answer_check import SchemaNames
from users.answer_draw import answerer_key, answerer_order
from users.prompts.fixed_refusals import FIXED_REFUSALS
from users.prompts.user_answer_prompt import UserAnswerModel
from users.sql_ast import format_nodes_as_nl, parse_sql_to_nodes
from users.simulated_user import UserCouncilState, SimulatedUser


LEAKY_SCHEMA = SchemaNames(tables=frozenset({"students"}), columns=frozenset({"enrollment_date", "name"}))

# Every clause type of the node list: plain columns, an aggregate, tables, a filter, the
# grouping, a group filter, the ordering and the limit
FULL_REFERENCE: str = (
    "SELECT s.name, COUNT(c.id) AS n FROM students AS s JOIN classes AS c ON c.sid = s.id "
    "WHERE s.year > 2000 GROUP BY s.name HAVING COUNT(c.id) > 1 ORDER BY n DESC LIMIT 5"
)


def _accepts(constraint, node_ids: list[int]) -> bool:
    try:
        constraint(relevancy="Technical", node_ids=node_ids)
    except ValidationError:
        return False
    return True


NAMES: tuple[str, ...] = ("m0", "m1", "m2")


def order_of(conv, names=NAMES) -> list[int]:
    """The drawn order of the council members that answer this turn, by their index in names."""
    return answerer_order(list(names), answerer_key(conv))


def conv_answered_first_by(member: int, names=NAMES, prefix: str = "Show me recent students", **kwargs):
    """A turn whose drawn order starts with this member: the first of several questions that draws it."""
    for i in range(200):
        conv = user_turn(question=f"{prefix} {i}", **kwargs)
        if order_of(conv, names)[0] == member:
            return conv
    raise AssertionError(f"No question draws member {member} first.")


def council(size: int = 3, answer_of=lambda i: says(f"Answer {i}"), label=relevant) -> list[FakeCouncilModel]:
    return [FakeCouncilModel(f"m{i}", label=label, answer=answer_of(i)) for i in range(size)]


class LoggedMember(FakeCouncilModel):
    """A council member that writes its loads and closes into a log shared by the council."""

    def __init__(self, name, events, **kwargs):
        super().__init__(name, **kwargs)
        self.events = events

    def _do_init(self):
        super()._do_init()
        self.events.append(("load", self.model_name))

    def _do_close(self):
        super()._do_close()
        self.events.append(("close", self.model_name))


def never_two_loaded(events) -> bool:
    """Whether every member closed before the next one loaded."""
    loaded: set[str] = set()
    for kind, name in events:
        if kind == "load":
            if loaded:
                return False
            loaded.add(name)
        else:
            loaded.discard(name)
    return not loaded


class TestAnswerer:
    def test_only_the_first_member_of_the_drawn_order_answers(self):
        """After a two-to-one split, one member answers with the Relevant prompt, and the others get no answer call."""
        members = [
            FakeCouncilModel("m0", label=relevant, answer=says("Answer m0")),
            FakeCouncilModel("m1", label=relevant, answer=says("Answer m1")),
            FakeCouncilModel("m2", label=technical(3), answer=says("Answer m2")),
        ]
        conv = user_turn()
        [votes] = make_user(members).get_response([conv])

        first = order_of(conv)[0]
        assert conv.interactions[-1].relevance == RelevancyLabel.RELEVANT
        assert conv.interactions[-1].user_response == f"Answer m{first}"
        assert [len(answer_prompts(m)) for m in members] == [1 if i == first else 0 for i in range(3)]
        assert "Recent means enrolled in the last 6 months" in answer_prompts(members[first])[0]
        assert votes.answer_order == [f"m{i}" for i in order_of(conv)]
        assert ([r.model_name for r in votes.answer_records], votes.answer_model) == ([f"m{first}"], f"m{first}")

    def test_answerable_question_gets_a_technical_answer_on_its_selectable_nodes(self):
        """An answerable question, end to end: the label goes through the request's constraint, and the
        answer prompt describes the selected ordering node, never the plain column node."""
        member = FakeCouncilModel("m1", label=technical(3), answer=says("Sorted by name, please."))
        conv = answerable_user_turn("How should I sort them?")
        relevancy = make_user([member]).get_response([conv])

        nodes = parse_sql_to_nodes(conv.question.sql)
        assert conv.interactions[-1].relevance == RelevancyLabel.TECHNICAL
        assert conv.interactions[-1].user_response == "Sorted by name, please."
        assert relevancy[0].resolved_fragments == format_nodes_as_nl(nodes, {3})
        assert (relevancy[0].winning_label, relevancy[0].technical_without_node) == ("Technical", False)
        [answer_prompt] = answer_prompts(member)
        assert format_nodes_as_nl(nodes, {3})[0] in answer_prompt
        assert format_nodes_as_nl(nodes, {1})[0] not in answer_prompt


class TestIrrelevantTurns:
    @pytest.mark.parametrize("labels", [
        (irrelevant, irrelevant, relevant),  # an Irrelevant majority
        (relevant, technical(3), irrelevant),  # a tie, which defaults to Irrelevant
    ])
    def test_irrelevant_turn_gets_the_fixed_sentence_without_an_answer(self, labels):
        """The style's fixed sentence and no answer call, and the labels stay recorded."""
        members = [FakeCouncilModel(f"m{i}", label=label, answer=says("No")) for i, label in enumerate(labels)]
        conv = user_turn(style=QuestionStyle.INTERROGATIVE)
        [votes] = make_user(members).get_response([conv])

        assert conv.interactions[-1].relevance == RelevancyLabel.IRRELEVANT
        assert conv.interactions[-1].user_response == FIXED_REFUSALS[QuestionStyle.INTERROGATIVE]
        assert [kind for m in members for _, kind, _, _, _ in m.calls] == ["label"] * 3
        assert (votes.winning_label, len(votes.per_model_labels), len(votes.label_records)) == ("Irrelevant", 3, 3)
        assert (votes.answer_order, votes.answer_records, votes.answer_model, votes.fixed_refusal,
                votes.all_answers_leaked) == ([], [], None, False, False)

    def test_irrelevant_turn_next_to_an_answered_turn_in_the_same_step(self):
        """In a step that mixes both kinds of turn, each turn gets its own response: the
        Irrelevant one its own style's fixed sentence, and only the Relevant turn is answered."""
        def label(prompt, constraint):
            return constraint(relevancy="Irrelevant" if "favourite colour" in prompt else "Relevant", node_ids=[])

        members = [FakeCouncilModel(f"m{i}", label=label, answer=says("The last 6 months")) for i in range(3)]
        answered = user_turn(style=QuestionStyle.FORMAL)
        refused = user_turn("What is your favourite colour?", style=QuestionStyle.INTERROGATIVE)
        relevancy = make_user(members).get_response([answered, refused])

        assert answered.interactions[-1].user_response == "The last 6 months"
        assert refused.interactions[-1].user_response == FIXED_REFUSALS[QuestionStyle.INTERROGATIVE]
        by_turn = {votes.question_index: votes for votes in relevancy}
        assert [len(by_turn[i].answer_records) for i in (0, 1)] == [1, 0]
        # One member answers the Relevant turn, and nobody answers the Irrelevant one
        assert sum(len(answer_prompts(m)) for m in members) == 1


class TestLabels:
    def test_label_constraint_offers_only_the_request_node_ids(self):
        """The IDs of the request's SQL nodes, or only [] for a reference without nodes."""
        m1 = FakeCouncilModel("m1", label=relevant, answer=says("Last 6 months"))
        make_user([m1]).get_response([user_turn(), user_turn("Which ones?", sql="NOT VALID SQL AT ALL !!!")])
        with_nodes, without_nodes = [constraint for _, kind, _, _, constraint in m1.calls if kind == "label"]

        assert with_nodes.model_json_schema()["properties"]["node_ids"]["items"]["enum"] == [1, 2, 3, 4]
        assert with_nodes.model_validate({"relevancy": "Technical", "node_ids": [3, 4]}).node_ids == [3, 4]
        with pytest.raises(ValidationError):
            with_nodes.model_validate({"relevancy": "Technical", "node_ids": [9]})
        assert without_nodes.model_validate({"relevancy": "Technical", "node_ids": []}).node_ids == []
        with pytest.raises(ValidationError):
            without_nodes.model_validate({"relevancy": "Technical", "node_ids": [1]})

    def test_answerable_label_cannot_name_a_column_table_or_filter_node(self):
        """On an answerable question a Technical answer must not recite the reference's columns,
        tables or filters, so the label's constraint leaves out FROM, JOIN, WHERE, HAVING and
        plain-column nodes."""
        nodes = parse_sql_to_nodes(FULL_REFERENCE)
        by_clause: dict[str, list[int]] = {}
        for node in nodes:
            by_clause.setdefault(node.clause_type, []).append(node.node_id)
        plain_select, aggregate_select = by_clause["SELECT"]
        answerable = answerable_user_turn("How should I sort them?", sql=FULL_REFERENCE,
                                      question="How many classes does each student take?")
        ambiguous = user_turn("Which years count as recent?", sql=FULL_REFERENCE)
        column_only = answerable_user_turn("Which columns?", sql="SELECT name FROM students")
        conversations = [answerable, ambiguous, column_only]
        prompts, constraints, _ = SimulatedUser(None, [], "council")._prepare_label_chunk(  # type: ignore[arg-type]
            conversations, [parse_sql_to_nodes(conv.question.sql) for conv in conversations])

        selectable = [aggregate_select] + [node_id for clause in ("GROUP_BY", "ORDER_BY", "LIMIT")
                                           for node_id in by_clause[clause]]
        hidden = [plain_select] + [node_id for clause in ("FROM", "JOIN", "WHERE", "HAVING")
                                   for node_id in by_clause[clause]]
        assert all(_accepts(constraints[0], [node_id]) for node_id in selectable)
        assert _accepts(constraints[0], selectable) and _accepts(constraints[0], [])
        assert not any(_accepts(constraints[0], [node_id]) for node_id in hidden)
        assert not _accepts(constraints[0], [by_clause["ORDER_BY"][0], plain_select])
        # The label model still reads the whole query
        assert all(f"[{node.node_id}] {node.clause_type}" in prompts[0] for node in nodes)
        # On an ambiguous question a column choice can resolve the ambiguity, so every node stays selectable
        assert _accepts(constraints[1], [node.node_id for node in nodes])
        # A reference with only column and table nodes allows only the empty list
        assert _accepts(constraints[2], []) and not _accepts(constraints[2], [1])

    def test_technical_label_without_nodes_makes_the_turn_irrelevant(self):
        """An empty Technical selection is allowed, but a Technical majority without a node gives no reference
        line, so the turn is Irrelevant: its style's fixed sentence, no answer call, and a tracking record that
        flags the relabel and keeps the members' labels."""
        members = [FakeCouncilModel("m0", label=technical(), answer=says("No preference")),
                   FakeCouncilModel("m1", label=technical(), answer=says("No preference")),
                   FakeCouncilModel("m2", label=relevant, answer=says("No preference"))]
        conv = user_turn(style=QuestionStyle.INTERROGATIVE)
        [votes] = make_user(members).get_response([conv])

        assert conv.interactions[-1].relevance == RelevancyLabel.IRRELEVANT
        assert conv.interactions[-1].user_response == FIXED_REFUSALS[QuestionStyle.INTERROGATIVE]
        assert [kind for m in members for _, kind, _, _, _ in m.calls] == ["label"] * 3
        assert (votes.winning_label, votes.technical_without_node, votes.resolved_fragments) == ("Irrelevant", True, [])
        assert votes.per_model_labels == [("m0", "Technical"), ("m1", "Technical"), ("m2", "Relevant")]
        assert [(r.label, r.node_ids) for r in votes.label_records] == [
            ("Technical", []), ("Technical", []), ("Relevant", [])]
        assert (votes.answer_order, votes.answer_records, votes.answer_model, votes.fixed_refusal) == (
            [], [], None, False)

    def test_technical_label_on_a_kept_out_filter_makes_the_turn_irrelevant(self):
        """On an answerable question the voters ask about the filter, which a Technical answer may not describe.
        The request's constraint refuses the WHERE node, so each copy selects no node, no reference
        line results, and the turn is Irrelevant as above."""
        sql = "SELECT name FROM students WHERE year > 2000 ORDER BY name LIMIT 5"
        [where_id] = [node.node_id for node in parse_sql_to_nodes(sql) if node.clause_type == "WHERE"]

        def filter_vote(prompt, constraint):
            # The engine's copy cannot name the filter node, so it keeps the empty list
            assert not _accepts(constraint, [where_id])
            return constraint(relevancy="Technical", node_ids=[])

        members = [FakeCouncilModel(f"m{i}", label=filter_vote, answer=says("Only after 2000")) for i in range(3)]
        conv = answerable_user_turn("Should I keep only the students after 2000?", sql=sql)
        [votes] = make_user(members).get_response([conv])

        assert conv.interactions[-1].relevance == RelevancyLabel.IRRELEVANT
        assert conv.interactions[-1].user_response == FIXED_REFUSALS[conv.question.question_style]
        assert not any(answer_prompts(member) for member in members)
        assert (votes.winning_label, votes.technical_without_node, votes.resolved_fragments) == ("Irrelevant", True, [])
        assert [(r.label, r.node_ids) for r in votes.label_records] == [("Technical", [])] * 3

    def test_label_whose_copy_fails_is_sampled_again_and_then_votes(self):
        """The retried label counts, so a failed copy does not turn a Technical win into a tie. The
        record keeps both tries, and the fragments are the union of the Technical voters' nodes."""
        m1 = FakeCouncilModel("m1", label=[None, technical(3)], answer=says("Newest first"))
        m2 = FakeCouncilModel("m2", label=technical(4), answer=says("Newest first"))
        m3 = FakeCouncilModel("m3", label=relevant, answer=says("Newest first"))
        relevancy = make_user([m1, m2, m3]).get_response([user_turn()])

        assert m1.retry_indices("label") == [0, 1]
        assert relevancy[0].winning_label == "Technical"
        assert relevancy[0].per_model_labels == [("m1", "Technical"), ("m2", "Technical"), ("m3", "Relevant")]
        assert relevancy[0].resolved_fragments == format_nodes_as_nl(parse_sql_to_nodes(SQL), {3, 4})
        record = relevancy[0].label_records[0]
        assert (record.label, record.node_ids) == ("Technical", [3])
        assert [(t.retry_index, t.status, t.copy, t.free_answer) for t in record.tries] == [
            (0, "copy_failed", None, "free label of m1"),
            (1, "accepted", {"relevancy": "Technical", "node_ids": [3]}, "free label of m1"),
        ]


@pytest.mark.parametrize("kind, failing, stage", [
    ("label", None, "user_label"),
    # A blank answer is a model error, as a failed copy is
    ("answer", [None, says("   "), None], "user_answer"),
])
def test_request_without_a_valid_try_stops_the_run(kind, failing, stage):
    """A label or answer without a valid try after three tries stops the run instead of losing it."""
    conv = user_turn()
    members = council()
    asked = 0 if kind == "label" else order_of(conv)[0]
    members[asked].script[kind] = failing
    with pytest.raises(NoValidAnswerError, match=stage):
        make_user(members).get_response([conv])
    assert sorted(set(members[asked].retry_indices(kind))) == [0, 1, 2]


class TestLeakRetries:
    def test_a_leaking_answerer_hands_the_turn_to_the_next_member_of_its_order(self):
        """Retries 1 and 2 reuse the same prompt. After three leaking tries the next member of the
        order answers, and the third member is never asked."""
        conv = user_turn()
        first, second, third = order_of(conv)
        members = council(answer_of=lambda i: [says("Use enrollment_date")] * 3 if i == first else says("The last 6 months"))
        [votes] = make_user(members, LEAKY_SCHEMA).get_response([conv])

        assert members[first].retry_indices("answer") == [0, 1, 2]
        assert len(set(answer_prompts(members[first]))) == 1
        assert (len(answer_prompts(members[second])), len(answer_prompts(members[third]))) == (1, 0)
        leaked, used = votes.answer_records
        assert (leaked.model_name, leaked.clean) == (f"m{first}", False)
        assert [t.checks["leak_check"]["passed"] for t in leaked.tries] == [False, False, False]
        assert (used.model_name, used.clean) == (f"m{second}", True)
        assert conv.interactions[-1].user_response == "The last 6 months"
        assert (votes.answer_model, votes.all_answers_leaked) == (f"m{second}", False)

    def test_clean_retry_ends_the_tries(self):
        m1 = FakeCouncilModel("m1", label=relevant,
                              answer=[says("Use enrollment_date"), says("The ones who joined in the last 6 months")])
        conv = user_turn()
        relevancy = make_user([m1], LEAKY_SCHEMA).get_response([conv])

        record = relevancy[0].answer_records[0]
        assert [t.retry_index for t in record.tries] == [0, 1]
        assert (record.answer, record.violations, record.clean) == (
            "The ones who joined in the last 6 months", [], True)
        assert record.tries[0].checks["leak_check"]["problems"] == ["database name enrollment_date"]
        assert conv.interactions[-1].user_response == "The ones who joined in the last 6 months"

    def test_when_every_member_leaks_the_least_leaking_answer_is_used_and_flagged(self):
        """Every member is asked in drawn order, the fewest problems win, and the turn is flagged."""
        m1 = FakeCouncilModel("m1", label=relevant, answer=[says("students.name and enrollment_date")] * 3)
        m2 = FakeCouncilModel("m2", label=relevant, answer=[
            says("students.name and enrollment_date"), says("Sort by enrollment_date"),
            says("Use students.name, sorted by enrollment_date")])
        conv = user_turn()
        [votes] = make_user([m1, m2], LEAKY_SCHEMA).get_response([conv])

        assert conv.interactions[-1].user_response == "Sort by enrollment_date"
        assert [r.model_name for r in votes.answer_records] == [("m1", "m2")[i] for i in order_of(conv, ("m1", "m2"))]
        [m2_record] = [r for r in votes.answer_records if r.model_name == "m2"]
        assert m2_record.violations == ["database name enrollment_date"]
        assert (votes.answer_model, votes.all_answers_leaked) == ("m2", True)

    def test_failed_copy_is_sampled_again_and_a_clean_retry_is_used(self):
        """A failed copy is a model error, so the member is sampled again instead of passing the turn on."""
        m1 = FakeCouncilModel("m1", label=relevant, answer=[None, says("The last 6 months")])
        conv = user_turn()
        relevancy = make_user([m1], LEAKY_SCHEMA).get_response([conv])

        record = relevancy[0].answer_records[0]
        assert [t.retry_index for t in record.tries] == [0, 1]
        assert (record.tries[0].status, record.tries[0].copy, record.tries[0].checks) == ("copy_failed", None, {})
        assert (record.answer, record.clean) == ("The last 6 months", True)
        assert conv.interactions[-1].user_response == "The last 6 months"

    @pytest.mark.parametrize("tries, statuses", [
        ([says("Use enrollment_date"), None, says("students.name and enrollment_date")],
         ["rejected", "copy_failed", "rejected"]),
        # The last try's failed copy does not stop the run, because the member has valid tries
        ([says("students.name and enrollment_date"), says("Use enrollment_date"), None],
         ["rejected", "rejected", "copy_failed"]),
    ], ids=["failed copy in between", "failed copy last"])
    def test_failed_copy_among_leaking_tries_keeps_the_least_leaking_answer(self, tries, statuses):
        """Failed copies and leaks share the three tries. A member with a valid but leaking try
        keeps its least-leaking one, the turn is flagged, and the run goes on."""
        m1 = FakeCouncilModel("m1", label=relevant, answer=tries)
        conv = user_turn()
        relevancy = make_user([m1], LEAKY_SCHEMA).get_response([conv])

        record = relevancy[0].answer_records[0]
        assert [t.status for t in record.tries] == statuses
        assert (record.answer, record.clean) == ("Use enrollment_date", False)
        assert conv.interactions[-1].user_response == "Use enrollment_date"
        assert relevancy[0].all_answers_leaked is True


def test_unanswerable_turn_gets_its_styles_fixed_sentence_without_a_council_call():
    """A clarification on an unanswerable question gets its style's fixed sentence, is tracked as a
    fixed refusal next to the council's turns, and no member is asked about it."""
    m1 = FakeCouncilModel("m1", label=relevant, answer=says("Last 6 months"))
    refused = user_turn(style=QuestionStyle.INTERROGATIVE, solvable=False)
    answered = user_turn()
    relevancy = make_user([m1]).get_response([refused, answered])

    assert refused.interactions[-1].relevance == RelevancyLabel.IRRELEVANT
    assert refused.interactions[-1].user_response == FIXED_REFUSALS[QuestionStyle.INTERROGATIVE]
    assert [(v.question_index, v.fixed_refusal) for v in relevancy] == [(0, True), (1, False)]
    assert relevancy[0].per_model_labels == [] and relevancy[0].answer_order == []
    assert [kind for _, kind, _, _, _ in m1.calls].count("label") == 1


class TestDrawKey:
    """The draw of a turn's answerers starts from its key: the database, question, hidden knowledge and step."""

    def test_the_two_meanings_of_a_pair_get_different_keys(self):
        # The two meanings of an ambiguous pair share the question text, so only the hidden
        # knowledge keeps their draws apart
        first = user_turn(hidden_knowledge="Enrolled in the last 6 months.")
        second = user_turn(hidden_knowledge="Enrolled in the last year.")
        assert answerer_key(first) != answerer_key(second)
        assert answerer_key(first) == answerer_key(user_turn(hidden_knowledge="Enrolled in the last 6 months."))

    def test_the_drawn_order_is_the_same_for_every_system(self):
        """The key leaves out the system's clarification, so every system that reaches this step of
        the question gets its answer from the same member. The step is part of the key."""
        one, other = user_turn("What counts as recent?"), user_turn("Do you mean the last 6 months?")
        assert answerer_key(one) == answerer_key(other) and order_of(one) == order_of(other)
        later = user_turn("What counts as recent?")
        later.interactions.insert(0, deepcopy(later.interactions[0]))
        assert answerer_key(later) != answerer_key(one)

    def test_question_without_hidden_knowledge_has_a_key(self):
        first = answerer_key(answerable_user_turn(question="List all students"))
        second = answerer_key(answerable_user_turn(question="Count all students"))
        assert isinstance(first, str) and first != second

    def test_the_draw_of_the_papers_council_is_pinned(self):
        """The orders that the seed gives the paper's council on fixed keys are pinned, so that a change of the seed
        or of the digest, which would give other turns other answerers, fails here."""
        council = ["/models/gpt-oss-120b", "/models/Qwen3.5-122B-A10B-FP8", "/models/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"]
        assert [answerer_order(council, f"turn {i}") for i in range(4)] == [[0, 2, 1], [2, 1, 0], [1, 2, 0], [2, 0, 1]]

    def test_the_order_is_a_permutation_that_ignores_the_global_random_state(self):
        random.seed(1)
        first = answerer_order(list(NAMES), "turn")
        random.seed(2)
        second = answerer_order(list(NAMES), "turn")
        assert first == second and sorted(first) == [0, 1, 2]
        assert len({tuple(answerer_order(list(NAMES), f"turn {i}")) for i in range(30)}) > 1

    def test_the_order_follows_the_models_not_their_place_in_the_council_list(self):
        """Listing the council in another order, or under another mount point, draws the same models in the same order."""
        names = ["/models/gpt-oss-120b", "/models/Qwen3.5", "/models/Nemotron"]
        reordered = [names[2], names[0], names[1]]
        moved = ["/other/" + name.split("/")[-1] for name in names]
        for key in (f"turn {i}" for i in range(20)):
            drawn = [names[i] for i in answerer_order(names, key)]
            assert [reordered[i] for i in answerer_order(reordered, key)] == drawn
            assert [names[i] for i in answerer_order(moved, key)] == drawn


class TestModelLoads:
    def test_each_member_loads_once_for_the_labels_and_only_with_work_for_the_answers(self):
        """Every member loads once for the labels, over all its chunks. For the answers only the
        drawn members load, and the last labeller, still loaded, never loads twice."""
        events: list[tuple[str, str]] = []
        members = [LoggedMember(f"m{i}", events, label=relevant, answer=says("Same answer")) for i in range(3)]
        conversations = [user_turn(question=f"Show me recent students {i}") for i in range(4)]
        relevancy = make_user(members).get_response_staged(conversations, chunk_size=1)

        answerers = {order_of(conv)[0] for conv in conversations}
        expected = [1 + (1 if i in answerers and i != 2 else 0) for i in range(3)]
        assert len(relevancy) == 4
        assert [m.loads for m in members] == expected and [m.closes for m in members] == expected
        assert never_two_loaded(events)

    @pytest.mark.parametrize("first, loads", [(2, [1, 1, 1]), (0, [2, 1, 1])], ids=["last labeller", "first labeller"])
    def test_the_last_labeller_answers_without_loading_again(self, first, loads):
        """When the drawn answerer labelled last, it answers while still loaded. Any other answerer
        loads after the last labeller has closed."""
        events: list[tuple[str, str]] = []
        members = [LoggedMember(f"m{i}", events, label=relevant, answer=says("Same answer")) for i in range(3)]
        make_user(members).get_response([conv_answered_first_by(first)])

        assert [m.loads for m in members] == loads
        assert never_two_loaded(events)

    def test_the_next_member_loads_only_for_turns_whose_answer_leaked(self):
        """The second round asks only the next member of the leaked turn's order, for that turn only."""
        leaky = conv_answered_first_by(0, prefix="Show me the leaky students")
        clean = conv_answered_first_by(1, prefix="Show me the clean students")
        second = order_of(leaky)[1]

        def answer_of(i):
            def answer(prompt, constraint):
                leaks = i == 0 and "leaky" in prompt
                return UserAnswerModel(answer="Use enrollment_date" if leaks else "The last 6 months")
            return answer

        events: list[tuple[str, str]] = []
        members = [LoggedMember(f"m{i}", events, label=relevant, answer=answer_of(i)) for i in range(3)]
        make_user(members, LEAKY_SCHEMA).get_response([leaky, clean])

        asked = {i: [("leaky" in p, "clean" in p) for p in answer_prompts(m)] for i, m in enumerate(members)}
        assert asked[0] == [(True, False)] * 3  # the leaking first answer, with its retries
        assert asked[1].count((False, True)) == 1  # the clean turn's first answerer
        assert asked[second].count((True, False)) == 1  # the leaky turn, in the second round
        assert sum(len(v) for v in asked.values()) == 5
        # Labels load each member once; the answers load m0 and m1 once each, and the second
        # round loads the leaky turn's next member once more
        expected = [1 + (1 if i in (0, 1) else 0) + (1 if i == second else 0) for i in range(3)]
        assert [m.loads for m in members] == expected
        assert never_two_loaded(events)


def test_a_saved_user_state_resumes_after_the_model_folders_move():
    """The run's resume check compares the council by folder name, so the user's saved state does too."""
    saved = UserCouncilState.empty(2, ["/old/models/m1", "/old/models/m2"])
    moved = SimulatedUser(None, [FakeCouncilModel("/new/models/m1"), FakeCouncilModel("/new/models/m2")], "council")
    moved._validate_state(saved, 2)
    other = SimulatedUser(None, [FakeCouncilModel("/new/models/m1"), FakeCouncilModel("/new/models/m3")], "council")
    with pytest.raises(ValueError, match="model mismatch"):
        other._validate_state(saved, 2)


def test_resume_inside_the_answer_stage_neither_repeats_nor_loses_leak_tries():
    """A member's tries live in its record, so a turn saved with its answer is not asked again."""
    first = conv_answered_first_by(0, names=("m1", "m2"), prefix="Show me the first students")
    second = conv_answered_first_by(0, names=("m1", "m2"), prefix="Show me the second students")

    def members():
        return [
            FakeCouncilModel("m1", label=relevant, answer=[says("Use enrollment_date"), says("The last 6 months")]),
            FakeCouncilModel("m2", label=relevant, answer=says("Recent enrollments")),
        ]

    saved: list[dict] = []
    fresh = make_user(members(), LEAKY_SCHEMA).get_response_staged(
        [deepcopy(first), deepcopy(second)],
        chunk_size=1,
        on_progress=lambda state: saved.append(deepcopy(state.to_dict())),
    )
    # The checkpoint after m1 answered the first turn, with its two tries, and not yet the second
    state = UserCouncilState.from_dict(next(
        data for data in saved if data["stage"] == "answering" and data["next_chunk_start"] == 1
        and any(row[0] is not None for row in data["answer_records"])))

    # The resumed conversations come without their labels: the saved state, not the caller, sets them
    resumed_conversations = [deepcopy(first), deepcopy(second)]
    resumed_members = members()
    resumed = make_user(resumed_members, LEAKY_SCHEMA).get_response_staged(
        resumed_conversations, chunk_size=1, state=state)

    assert resumed_members[0].retry_indices("answer") == [0, 1]  # the second turn only
    assert all("second" in prompt for prompt in answer_prompts(resumed_members[0]))
    assert [v.answer_records for v in resumed] == [v.answer_records for v in fresh]
    assert [c.interactions[-1].relevance for c in resumed_conversations] == [RelevancyLabel.RELEVANT] * 2


def test_tracking_round_trip():
    """The diagnostics, the drawn order and the leak tries survive saving, and an incomplete record is refused."""
    m1 = FakeCouncilModel("m1", label=technical(3), answer=[says("Use enrollment_date"), says("Newest first")],
                          traced=True)
    [votes] = make_user([m1], LEAKY_SCHEMA).get_response([user_turn()])
    assert [t.free_answer for t in votes.answer_records[0].tries] == ["free answer of m1"] * 2
    # Every try points to its line in the trace log, the label's and both answer tries'
    assert votes.label_records[0].tries[0].trace_id == "m1-call1"
    assert [t.trace_id for t in votes.answer_records[0].tries] == ["m1-call2", "m1-call3"]
    assert votes.answer_order == ["m1"]
    assert UserTurnRecord.from_dict(asdict(votes)) == votes
    # A Technical turn without a reference line keeps its flag
    [relabelled] = make_user([FakeCouncilModel("m1", label=technical(), answer=says("No"))]).get_response([user_turn()])
    assert (relabelled.winning_label, relabelled.technical_without_node) == ("Irrelevant", True)
    assert UserTurnRecord.from_dict(asdict(relabelled)) == relabelled

    # A record without one of the fields that the code writes is refused, not filled with a default
    for field_name in ("label_records", "answer_order", "technical_without_node"):
        incomplete = asdict(votes)
        del incomplete[field_name]
        with pytest.raises(KeyError):
            UserTurnRecord.from_dict(incomplete)


class TestIdenticalRequests:
    """Within one step a member answers each distinct label prompt and answer prompt once.

    The Ground Truth and the Predicted conversation of a system that predicted the right category
    hold the same question, history and clarification question. Asked twice, the two turns could
    get different labels and different replies.
    """

    @staticmethod
    def _twins():
        """The same turn in Ground Truth and in Predicted mode."""
        ground_truth = user_turn()
        predicted = deepcopy(ground_truth)
        predicted.category_use = CategoryUse.PREDICTED
        return [ground_truth, predicted]

    @staticmethod
    def _changing_council():
        """Members whose label and answer change with every request, so that a second request would show."""
        def changing(make):
            calls = []

            def respond(prompt, constraint):
                calls.append(prompt)
                return make(len(calls), constraint)
            return respond

        return [FakeCouncilModel(
            f"m{i}",
            label=changing(lambda n, constraint: constraint(relevancy="Relevant" if n == 1 else "Irrelevant",
                                                           node_ids=[])),
            answer=changing(lambda n, constraint, i=i: UserAnswerModel(answer=f"Answer {n} of m{i}")),
        ) for i in range(3)]

    @staticmethod
    def _kinds(member) -> list[str]:
        return [kind for _, kind, _, _, _ in member.calls]

    @pytest.mark.parametrize("chunk_size", [None, 1], ids=["one chunk", "two chunks"])
    def test_identical_turns_get_one_label_per_member_and_one_answer(self, chunk_size):
        """Each member labels once and the drawn member answers once, also across a chunk
        border. Both turns get the same label and reply, and each keeps its own records, with its own
        system's is_tested_system flag."""
        members = self._changing_council()
        conversations = self._twins()
        user = make_user(members)
        state = user._build_initial_state(2)
        relevancy = user.get_response_staged(conversations, chunk_size=chunk_size, state=state,
                                                system_models=["m0", "m1"])

        first = order_of(conversations[0])[0]
        assert [self._kinds(m) for m in members] == [["label", "answer"] if i == first else ["label"] for i in range(3)]
        assert [c.interactions[-1].relevance for c in conversations] == [RelevancyLabel.RELEVANT] * 2
        assert [c.interactions[-1].user_response for c in conversations] == [f"Answer 1 of m{first}"] * 2
        # Each turn has its own records: equal content, and its own system's flag
        assert [[r.is_tested_system for r in votes.label_records] for votes in relevancy] == [
            [True, False, False], [False, True, False]]
        assert [[(r.label, r.node_ids, r.tries) for r in votes.label_records] for votes in relevancy][0] == \
            [[(r.label, r.node_ids, r.tries) for r in votes.label_records] for votes in relevancy][1]
        assert relevancy[0].answer_records == relevancy[1].answer_records
        assert state.answer_orders[0] == state.answer_orders[1]

    def test_turns_with_different_clarifications_are_asked_apart(self):
        """Only identical prompts share a result, so two clarifications give two label prompts per member."""
        members = council()
        one, other = user_turn("What do you mean by recent?"), user_turn("Do you mean the last 6 months?")
        make_user(members).get_response([one, other])

        label_prompts = [[prompt for _, kind, _, prompt, _ in m.calls if kind == "label"] for m in members]
        assert [len(set(prompts)) for prompts in label_prompts] == [2, 2, 2]
        # The draw leaves out the clarification, so the same member answers both turns, once per prompt
        assert sum(len(answer_prompts(m)) for m in members) == 2

    def test_a_resume_between_identical_turns_reuses_the_saved_label(self):
        """A turn whose identical twin a member labelled before the checkpoint takes that label after the
        resume, so the member is not asked again; the saved records are the store of the shared results."""
        conversations = self._twins()
        saved: list[dict] = []
        make_user(self._changing_council()).get_response_staged(
            deepcopy(conversations), chunk_size=1,
            on_progress=lambda state: saved.append(deepcopy(state.to_dict())))
        # The checkpoint after member m0 labelled the first turn, and not yet the second
        state = UserCouncilState.from_dict(next(
            data for data in saved if (data["stage"], data["model_index"], data["next_chunk_start"]) == ("labelling", 0, 1)))

        members = self._changing_council()
        resumed = make_user(members).get_response_staged(conversations, chunk_size=1, state=state)

        first = order_of(conversations[0])[0]
        assert [self._kinds(m).count("label") for m in members] == [0, 1, 1]
        assert [self._kinds(m).count("answer") for m in members] == [1 if i == first else 0 for i in range(3)]
        assert [votes.label_records for votes in resumed][0] == [votes.label_records for votes in resumed][1]
        assert [c.interactions[-1].user_response for c in conversations] == [f"Answer 1 of m{first}"] * 2

    def test_a_member_reuses_its_answer_for_another_turn_in_a_later_round_without_loading(self):
        """The Technical answer prompt does not show the hidden knowledge, so the two meanings of a pair can
        send one answer prompt with two drawn orders. When the second turn reaches, in round 2, the member
        that answered the first turn in round 1, it takes that answer, and that member does not load again."""
        names = ("m0", "m1")
        for i in range(200):
            x = user_turn(hidden_knowledge=f"Recent means the last {i} months")
            y = user_turn(hidden_knowledge=f"Recent means the last {i} weeks")
            if order_of(x, names) == [0, 1] and order_of(y, names) == [1, 0]:
                break
        else:
            raise AssertionError("No pair of meanings draws the two members in opposite orders.")
        events: list[tuple[str, str]] = []
        members = [LoggedMember("m0", events, label=technical(3), answer=says("Newest first")),
                   LoggedMember("m1", events, label=technical(3), answer=[says("Use enrollment_date")] * 3)]
        [x_votes, y_votes] = make_user(members, LEAKY_SCHEMA).get_response([x, y])

        assert len(set(answer_prompts(members[0]) + answer_prompts(members[1]))) == 1
        assert members[0].retry_indices("answer") == [0]  # m0 answered x in round 1 only
        assert [r.model_name for r in y_votes.answer_records] == ["m1", "m0"]
        assert y_votes.answer_records[1] == x_votes.answer_records[0]
        assert y.interactions[-1].user_response == "Newest first"
        # m1 labels last and answers y in round 1 while still loaded; m0 loads for the labels and for x only
        assert [m.loads for m in members] == [2, 1]
        assert never_two_loaded(events)


# --- Runtime checks of the simulated user -----------------------------------------------------

def test_the_runtime_checks_of_the_simulated_user_hold_without_asserts():
    """The checks that python -O would remove as asserts raise a ValueError: a label request on a turn without a
    clarification question, and a model that gives another number of answers than prompts."""
    from users.prompts.user_label_prompt import get_user_label_prompt_solvable
    from users.simulated_user import _check_one_answer_per_prompt

    conversation = user_turn()
    conversation.interactions[-1].system_response.system_question = None
    with pytest.raises(ValueError, match="clarification question"):
        get_user_label_prompt_solvable(conversation, parse_sql_to_nodes(conversation.question.sql))
    with pytest.raises(ValueError, match="2 answers for 1 prompts"):
        _check_one_answer_per_prompt(FakeCouncilModel("m1"), [object(), object()], ["prompt"])  # type: ignore[list-item]
