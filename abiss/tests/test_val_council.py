"""Tests for the council stages whose models judge a question, with fake judges: the yes/no stages
(category conformance, ground-truth satisfaction, feedback quality and style conformance) and
Stage 9, category consistency, with the order in which each comparison shows the two categories.

The stages whose models write SQL are tested in tests/test_val_challengers.py, and the writer rule
of every stage in tests/test_recusal.py.
"""
import random
import re
from dataclasses import replace

import pytest
from pydantic import BaseModel

from categories import get_all_categories
from categories.category import Category
from categories.conflicting_knowledge import ConflictingKnowledgeCategory
from categories.improper_question import ImproperQuestionCategory
from dataset_dataclasses.question import Question, QuestionUnanswerable
from models.model import NoValidAnswerError
from tests.helpers.generation import Answer, ScriptedModel, interpretation, question, stage9_judge
from validators.category_conformance import CategoryConformance
from validators.category_consistency import CategoryConsistency, own_category_shown_first, question_shape
from validators.prompts.category_conformance_prompt import CategoryConformanceResponse, question_section
from validators.prompts.category_consistency_prompt import CategoryConsistencyResponse
from validators.prompts.style_conformance_prompt import StyleConformanceResponse
from validators.style_conformance import StyleConformance


def fixed(response: BaseModel | None) -> Answer:
    return lambda call, text, constraint: response


YES = StyleConformanceResponse(style_matches="Yes")
NO = StyleConformanceResponse(style_matches="No")


def competitors_of(q: Question) -> list[Category]:
    """The categories that Stage 9 compares a question with: the others of its type whose questions take its
    shape, never an answerable one. In the ABISS taxonomy only Conflicting Knowledge carries evidence, so an
    evidence-free question never meets it, also when no Conflicting Knowledge question is in the input."""
    return [c for c in get_all_categories()
            if c != q.category and not c.is_answerable() and c.is_solvable() == q.category.is_solvable()
            and isinstance(c, ConflictingKnowledgeCategory) == bool(q.evidence)]


class TestJudgmentVotes:
    """A judge's answer whose copy fails is sampled again, and a judge without a valid answer stops
    the run. Yes must outnumber No, and in Stage 9 the own category must beat every competitor."""

    def test_a_judges_vote_records_its_question_id_and_every_try(self, db):
        model = ScriptedModel("m1", lambda call, text, constraint: YES if call == 2 else None)
        q = question()
        q.question_id = "q_0123456789abcdef_0"
        result = StyleConformance(db, [model]).validate([q])
        assert model.retry_indices == [0, 1, 2]
        assert result.validities == [True]
        # The votes name their question, so that they can be joined to it
        assert result.question_votes[0].question_id == q.question_id
        [vote] = result.question_votes[0].votes
        assert vote.vote is True
        # The vote keeps every try of its judgment, the failed copies included
        assert [(t.retry_index, t.status, t.copy) for t in vote.tries] == [
            (0, "copy_failed", None), (1, "copy_failed", None), (2, "accepted", {"style_matches": "Yes"})]

    def test_judge_without_a_valid_answer_after_three_tries_stops_the_stage(self, db):
        # A model error stops the run: dropping the model's vote instead would change the counts silently
        model = ScriptedModel("m2", fixed(None))
        with pytest.raises(NoValidAnswerError) as error:
            StyleConformance(db, [ScriptedModel("m1", fixed(YES)), model]).validate([question()])
        assert (error.value.model_name, error.value.stage) == ("m2", "style_conformance")
        assert error.value.failed == {0: ["copy_failed"] * 3}
        assert model.retry_indices == [0, 1, 2]

    def test_category_consistency_needs_a_majority_against_each_competitor(self, db):
        # The judges pick by content, because each comparison draws which category it shows first
        q = interpretation("SELECT name FROM items WHERE price > 5", "Above 5.", "g1")
        main, other = stage9_judge(prefer_own=True), stage9_judge(prefer_own=False)
        majority = [ScriptedModel("m1", main), ScriptedModel("m2", main), ScriptedModel("m3", other)]
        assert CategoryConsistency(db, majority, get_all_categories()).validate([q]).validities == [True]
        tie = [ScriptedModel("m1", main), ScriptedModel("m2", other)]
        assert CategoryConsistency(db, tie, get_all_categories()).validate([q]).validities == [False]

    def test_category_consistency_records_every_comparison_after_a_loss(self, db):
        # The question loses its first comparison and stays removed, but the record keeps the
        # votes on every competitor, each named by a label that tells subcategories apart
        model = ScriptedModel("m1", stage9_judge(prefer_own=False))
        q = interpretation("SELECT name FROM items WHERE price > 5", "Above 5.", "g1")
        result = CategoryConsistency(db, [model], get_all_categories()).validate([q])
        assert result.validities == [False]
        votes = result.question_votes[0].votes
        expected = sorted(c.get_label() for c in competitors_of(q))
        assert [v.vote for v in votes] == [1] * len(expected)
        assert sorted(v.competitor for v in votes) == expected and len(set(expected)) == len(expected)
        # Each vote keeps the plain model name, apart from the competitor, and the tries of its judgment
        assert {v.model_name for v in votes} == {"m1"}
        assert all(v.tries for v in votes)


def vague(hidden: str = "Above 5.", text: str = "Which items are expensive?") -> QuestionUnanswerable:
    return interpretation("SELECT name FROM items WHERE price > 5", hidden, "g1", text=text)


def category_a_name(prompt: str) -> str:
    """The label of the category that a Stage 9 prompt shows as Category A."""
    match = re.search(r"## Category A\n\*\*Category:\*\* ([^\n]*)\n", prompt)
    assert match is not None
    return match.group(1)


class TestStage9ShownOrder:
    """Each comparison draws which category it shows first from its own content, because the
    judges may favour the option shown first, and each vote is mapped back to the own category."""

    def test_each_comparison_shows_the_order_that_its_record_names(self, db):
        q = vague()
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        result = CategoryConsistency(db, [model], get_all_categories()).validate([q])
        votes = result.question_votes[0].votes
        [prompts] = model.calls
        assert len(votes) == len(prompts) == len(competitors_of(q))
        competitors = {c.get_label(): c for c in get_all_categories()}
        for vote, prompt in zip(votes, prompts):
            assert vote.own_category_first == (category_a_name(prompt) == q.category.get_label())
            assert vote.own_category_first == own_category_shown_first([q], competitors[vote.competitor])

    def test_order_is_the_same_after_a_resume_and_ignores_the_global_random_state(self, db):
        runs: list[tuple[list[str], list[bool | None]]] = []
        for global_seed in (1, 2):
            random.seed(global_seed)
            model = ScriptedModel("m1", stage9_judge(prefer_own=True))
            result = CategoryConsistency(db, [model], get_all_categories()).validate([vague()])
            runs.append((model.calls[0], [v.own_category_first for v in result.question_votes[0].votes]))
        assert runs[0] == runs[1]

    def test_both_orders_occur(self, db):
        questions = [vague(hidden=f"Above {k}.", text=f"Which items are expensive, case {k}?") for k in range(4)]
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        result = CategoryConsistency(db, [model], get_all_categories()).validate(questions)
        orders = [v.own_category_first for qv in result.question_votes for v in qv.votes]
        assert set(orders) == {True, False}

    def test_vote_is_mapped_back_to_the_own_category(self, db):
        q = vague()
        # A judge that always picks the category shown first: its answer for the competitor never
        # repeats with the order swapped, so every vote goes to the own category
        first_shown = ScriptedModel("m1", lambda call, text, constraint: CategoryConsistencyResponse(answer="A"))
        result = CategoryConsistency(db, [first_shown], get_all_categories()).validate([q])
        votes = result.question_votes[0].votes
        assert not all(v.own_category_first for v in votes)
        assert [v.vote for v in votes] == [0] * len(votes)
        assert [v.confirmed_competitor for v in votes] == [None if v.own_category_first else False for v in votes]
        assert result.validities == [True]
        # A judge that picks the own category wherever it is shown keeps the question
        loyal = ScriptedModel("m1", stage9_judge(prefer_own=True))
        result = CategoryConsistency(db, [loyal], get_all_categories()).validate([q])
        assert all(v.vote == 0 for v in result.question_votes[0].votes)
        assert result.validities == [True]

    def test_a_competitor_vote_counts_only_if_it_repeats_with_the_order_swapped(self, db):
        # A judge that prefers the competitor in both orders still removes the question
        q = vague()
        rival = ScriptedModel("m1", stage9_judge(prefer_own=False))
        result = CategoryConsistency(db, [rival], get_all_categories()).validate([q])
        votes = result.question_votes[0].votes
        assert [v.vote for v in votes] == [1] * len(votes)
        assert all(v.confirmed_competitor is True and v.confirmation_tries for v in votes)
        assert result.validities == [False]

    def test_only_competitor_answers_are_asked_again_in_the_swapped_order(self, db):
        q = vague()
        first_shown = ScriptedModel("m1", lambda call, text, constraint: CategoryConsistencyResponse(answer="A"))
        result = CategoryConsistency(db, [first_shown], get_all_categories()).validate([q])
        first, second = first_shown.calls
        competitor_first = [i for i, prompt in enumerate(first) if category_a_name(prompt) != q.category.get_label()]
        # One second prompt per first answer for the competitor, with the categories in the opposite order
        assert len(second) == len(competitor_first) > 0
        for i, prompt in zip(competitor_first, second):
            assert category_a_name(prompt) == q.category.get_label()
            assert f"## Category B\n**Category:** {category_a_name(first[i])}\n" in prompt
        # A judge that always prefers the own category is asked once
        loyal = ScriptedModel("m1", stage9_judge(prefer_own=True))
        CategoryConsistency(db, [loyal], get_all_categories()).validate([q])
        assert len(loyal.calls) == 1


def pair() -> list[QuestionUnanswerable]:
    """The two interpretations of one ambiguous question."""
    return [interpretation("SELECT name FROM items WHERE price > 5", "Above 5.", "g1"),
            interpretation("SELECT name FROM items WHERE price > 50", "Above 50.", "g1")]


def conflicting(group: str = "g2", text: str = "Which items are popular?") -> list[QuestionUnanswerable]:
    """A Conflicting Knowledge pair: like every question of its category, it carries evidence."""
    evidence = "Evidence 1: popular means more than 5 sales.\nEvidence 2: popular means more than 50 sales."
    return [replace(interpretation(f"SELECT name FROM items WHERE price > {k}", f"Use definition {k}.", group, text=text),
                    category=ConflictingKnowledgeCategory(), evidence=evidence) for k in (5, 50)]


def shown_categories(prompt: str) -> set[str]:
    """The two category labels that a Stage 9 prompt shows."""
    return set(re.findall(r"## Category [AB]\n\*\*Category:\*\* ([^\n]*)\n", prompt))


class TestStage9Shape:
    """Stage 9 compares a question only with competitors whose questions take its shape."""

    def test_question_shape_reads_the_parts_of_the_record(self):
        unanswerable = replace(interpretation("SELECT 1", "No such data.", "g9"), category=ImproperQuestionCategory(),
                               sql=None, is_solvable=False, ambiguity_group_id=None)
        shapes = [question_shape(q) for q in (question(), pair()[0], conflicting()[0], unanswerable)]
        assert len(set(shapes)) == 4
        assert shapes[2].evidence and not shapes[1].evidence
        assert shapes[1].pair and not shapes[3].pair and not shapes[3].reference_sql

    def test_a_competitor_whose_questions_have_another_shape_is_skipped(self, db):
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        result = CategoryConsistency(db, [model], get_all_categories()).validate(pair() + conflicting())
        first_batch = model.calls[0]
        lexical_vagueness = pair()[0].category.get_label()
        conflicting_label = ConflictingKnowledgeCategory().get_label()
        # Neither pair meets the other's category, because their shapes differ
        assert all(shown_categories(prompt) != {lexical_vagueness, conflicting_label} for prompt in first_batch)
        # A competitor without questions in this input takes the shape of its own questions:
        # the Lexical Vagueness pair meets every ambiguous competitor but Conflicting Knowledge,
        # and the Conflicting Knowledge pair, whose questions alone carry evidence, meets none
        vague_prompts = [prompt for prompt in first_batch if "Which items are expensive?" in prompt]
        conflicting_prompts = [prompt for prompt in first_batch if "Which items are popular?" in prompt]
        assert len(vague_prompts) == len(competitors_of(pair()[0]))
        assert conflicting_prompts == []
        assert result.validities[:2] == [True, True]

    def test_a_category_alone_in_the_input_meets_the_competitors_of_a_full_run(self, db):
        # A run of some categories (--categories) compares as a full run does
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        CategoryConsistency(db, [model], get_all_categories()).validate(pair())
        assert len(model.calls[0]) == len(competitors_of(pair()[0]))
        assert ConflictingKnowledgeCategory().get_label() not in {label for prompt in model.calls[0]
                                                                  for label in shown_categories(prompt)}
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        result = CategoryConsistency(db, [model], get_all_categories()).validate(conflicting())
        assert model.calls == [] and result.validities == [True, True]

    def test_a_competitor_with_mixed_shapes_is_compared_with_each_shape(self, db):
        # One Lexical Vagueness pair carries evidence, so Lexical Vagueness questions take both shapes
        with_evidence = [replace(q, evidence="Evidence: expensive means above 5.", ambiguity_group_id="g3",
                                 question="Which items are costly?") for q in pair()]
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        CategoryConsistency(db, [model], get_all_categories()).validate(pair() + with_evidence + conflicting())
        first_batch = model.calls[0]
        both = {pair()[0].category.get_label(), ConflictingKnowledgeCategory().get_label()}
        meets = lambda text: sum(1 for prompt in first_batch if text in prompt and shown_categories(prompt) == both)
        # The Conflicting Knowledge pair now meets Lexical Vagueness, whose questions include its shape
        assert meets("Which items are popular?") == 1
        # Each Lexical Vagueness pair meets Conflicting Knowledge only if it takes that category's shape
        assert meets("Which items are costly?") == 1
        assert meets("Which items are expensive?") == 0

class TestPairsAreJudgedOnce:
    """Stages 3, 9 and 10 judge the two interpretations of an ambiguous question together, because
    category fit and style belong to the question text that both share."""

    def test_style_judges_a_pair_once_and_both_meanings_share_the_verdict(self, db):
        model = ScriptedModel("m1", fixed(NO))
        result = StyleConformance(db, [model]).validate(pair() + [question()])
        [prompts] = model.calls
        assert len(prompts) == 2
        assert result.validities == [False, False, False]
        assert [record.question_index for record in result.question_votes] == [0, 1, 2]
        assert result.question_votes[0].votes == result.question_votes[1].votes

    def test_category_judge_sees_both_interpretations_of_a_pair(self, db):
        model = ScriptedModel("m1", fixed(CategoryConformanceResponse(belongs_to_category="Yes")))
        result = CategoryConformance(db, [model]).validate(pair())
        [[prompt]] = model.calls
        for number, hidden, sql in [(1, "Above 5.", "price > 5"), (2, "Above 50.", "price > 50")]:
            assert f"### Interpretation {number}\n**Disambiguation Information**" in prompt
            assert hidden in prompt and f"WHERE {sql}\n" in prompt
        assert result.validities == [True, True]
        assert result.question_votes[0].votes == result.question_votes[1].votes

    def test_a_single_question_keeps_its_section(self, db):
        # The result preview gives the row count, the column names, the rows and the size of
        # the table that the query reads (validators/prompts/result_preview.py)
        q = question()
        assert question_section(db, [q]) == (
            "## Question Under Analysis\n"
            "**Natural Language Question:** Which items are there?\n"
            "**Evidence:** Items are in the items table.\n"
            "**Ground Truth SQL Query:** SELECT name FROM items\n"
            "**Query Execution Results:** 3 rows with the columns name: [('apple',), ('pear',), ('plum',)]\n"
            "**Sizes of the tables that the query reads:** items 3 rows\n\n")

    def test_category_consistency_compares_a_pair_once_per_competitor(self, db):
        model = ScriptedModel("m1", stage9_judge(prefer_own=True))
        both = pair()
        result = CategoryConsistency(db, [model], get_all_categories()).validate(both)
        [prompts] = model.calls
        assert len(prompts) == len(competitors_of(both[0]))
        assert all("### Interpretation 2\n" in prompt for prompt in prompts)
        assert result.validities == [True, True]
        assert result.question_votes[0].votes == result.question_votes[1].votes
