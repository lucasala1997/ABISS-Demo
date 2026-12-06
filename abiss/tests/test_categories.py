"""Behaviour of single categories and of the category lookup.

The evidence order of the categories that show two evidences is drawn from the question's own
content, never from the global random state, so a resumed run shows the same order as an
uninterrupted one, on every machine and in every process.
"""
import os
import random
import subprocess
import sys

import pytest

from categories import get_all_categories, get_category_by_name_and_subname
from categories.answerable_with_evidence import AnswerableWithEvidenceCategory
from categories.conflicting_knowledge import ConflictingKnowledgeCategory
from dataset_dataclasses.question import QuestionDifficulty, QuestionStyle, QuestionUnanswerable

CODE_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_lookup_matches_name_and_subname_exactly():
    # An unknown name gives no default category, and a missing subname never gives the first
    # subcategory of the name, so a wrong record cannot load silently
    categories = get_all_categories()
    for category in categories:
        assert get_category_by_name_and_subname(category.get_name(), category.get_subname()) == category
    pairs = {(category.get_name(), category.get_subname()) for category in categories}
    for name in {category.get_name() for category in categories}:
        if (name, None) not in pairs:
            assert get_category_by_name_and_subname(name, None) is None, name
    assert get_category_by_name_and_subname("No Such Category", None) is None


def _conflicting_answer(index: int) -> ConflictingKnowledgeCategory.ConflictingKnowledgeOutput:
    """A Conflicting Knowledge answer whose texts differ with the index, so each draws its own order."""
    return ConflictingKnowledgeCategory.ConflictingKnowledgeOutput(
        question=f"Rank the departments by efficiency in year {index}.",
        evidence_first=f"Efficiency is output divided by input ({index}).",
        evidence_second=f"Efficiency is cost per unit produced ({index}).",
        hidden_knowledge_first_evidence=f"Use output divided by input ({index}).",
        hidden_knowledge_second_evidence=f"Use cost per unit produced ({index}).",
    )


def _conflicting_questions(answer: ConflictingKnowledgeCategory.ConflictingKnowledgeOutput) -> list:
    return ConflictingKnowledgeCategory.get_question("company", answer, QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE)


def _is_swapped(answer: ConflictingKnowledgeCategory.ConflictingKnowledgeOutput) -> bool:
    """Whether the second evidence of the answer is shown first."""
    return _conflicting_questions(answer)[0].evidence.startswith(f"Evidence 1: {answer.evidence_second}\n")


# Prints the swap pattern of 50 answers; it builds its answers itself, so it runs in a fresh interpreter
SWAP_PATTERN_SCRIPT = """
from categories.conflicting_knowledge import ConflictingKnowledgeCategory as Category
from dataset_dataclasses.question import QuestionDifficulty, QuestionStyle
pattern = []
for i in range(50):
    answer = Category.ConflictingKnowledgeOutput(
        question=f"Which store sold most in week {i}?", evidence_first=f"Sales are units sold ({i}).",
        evidence_second=f"Sales are revenue ({i}).", hidden_knowledge_first_evidence=f"Use units sold ({i}).",
        hidden_knowledge_second_evidence=f"Use revenue ({i}).")
    first = Category.get_question("shop", answer, QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE)[0]
    pattern.append(first.evidence.startswith("Evidence 1: " + answer.evidence_second))
print(pattern)
"""


class TestConflictingKnowledgeEvidenceOrder:
    """The two evidences are shown in a drawn order, so that no meaning is always shown first, and
    each meaning keeps its own evidence."""

    def test_each_meaning_keeps_its_evidence_and_the_first_member_is_shown_first(self):
        for index in range(200):
            answer = _conflicting_answer(index)
            first, second = _conflicting_questions(answer)
            assert isinstance(first, QuestionUnanswerable) and isinstance(second, QuestionUnanswerable)
            assert first.evidence == second.evidence
            pairs = {answer.evidence_first: answer.hidden_knowledge_first_evidence,
                     answer.evidence_second: answer.hidden_knowledge_second_evidence}
            shown_first, shown_second = (line.split(": ", 1)[1] for line in first.evidence.split("\n"))
            assert {shown_first, shown_second} == set(pairs)
            assert first.evidence == f"Evidence 1: {shown_first}\nEvidence 2: {shown_second}"
            assert (first.hidden_knowledge, second.hidden_knowledge) == (pairs[shown_first], pairs[shown_second])

    def test_order_is_drawn_from_the_content(self):
        random.seed(1)
        state = random.getstate()
        before = [_is_swapped(_conflicting_answer(index)) for index in range(200)]
        assert random.getstate() == state  # the global random state is not used
        random.seed(2)
        after = [_is_swapped(_conflicting_answer(index)) for index in range(200)]
        assert before == after
        # About half of the pairs are swapped, so the draw is not constant
        assert 70 <= sum(before) <= 130

    def test_order_is_the_same_in_another_process(self):
        # A string seed goes through SHA-512, not through Python's per-process string hash
        patterns = []
        for hash_seed in ["0", "12345"]:
            env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONDONTWRITEBYTECODE": "1"}
            completed = subprocess.run([sys.executable, "-c", SWAP_PATTERN_SCRIPT], cwd=CODE_ROOT, env=env,
                                       capture_output=True, text=True, check=True)
            patterns.append(completed.stdout.strip())
        assert patterns[0] == patterns[1]
        assert "True" in patterns[0] and "False" in patterns[0]


class TestAnswerableWithEvidenceOrder:
    """The relevant and the unrelated evidence are shown in a drawn order."""

    def test_evidence_order_does_not_depend_on_the_global_random_state(self):
        answer = AnswerableWithEvidenceCategory.AnswerableWithEvidenceOutput(
            question="Which items are expensive?", evidence_relevant="Expensive means a price above 5.",
            evidence_unrelated="Cheap means a price below 3.")
        evidences = set()
        for state in range(10):
            random.seed(state)  # another state, as after other code used the global random module
            question = AnswerableWithEvidenceCategory.get_question("shop", answer, QuestionStyle.FORMAL,
                                                                   QuestionDifficulty.SIMPLE)[0]
            evidences.add(question.evidence)
        assert len(evidences) == 1

    @pytest.mark.parametrize("unrelated", [None, "", "  \n"])
    def test_empty_unrelated_evidence_counts_as_missing(self, unrelated):
        # The question then shows the relevant evidence alone, without an empty "Evidence 2"
        answer = AnswerableWithEvidenceCategory.AnswerableWithEvidenceOutput(
            question="Which items are expensive?", evidence_relevant="Expensive means a price above 5.",
            evidence_unrelated=unrelated)
        question = AnswerableWithEvidenceCategory.get_question("shop", answer, QuestionStyle.FORMAL,
                                                               QuestionDifficulty.SIMPLE)[0]
        assert question.evidence == "Expensive means a price above 5."
