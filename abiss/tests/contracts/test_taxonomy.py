"""Contract of the taxonomy, the question styles and the difficulties.

Run `pytest tests/contracts` after you add, remove or edit a category (see docs/guides/ADD_CATEGORY.md),
a question style or a difficulty. The tests read the live registries (get_all_categories(), the
QuestionStyle and QuestionDifficulty enums), so they check a changed taxonomy without any edit.
They need no GPU and no model, and each failure names the category or style and what to fix.
"""
import importlib
import inspect
import pkgutil
from collections import Counter

import pytest

import categories as categories_package
from categories import get_all_categories
from categories.category import Category
from dataset_dataclasses.question import question_from_dict
from dataset_dataclasses.question import (
    Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable, get_all_question_difficulties,
    get_all_question_styles, EXPECTED_GROUP_SIZE,
)
from generators.generator import Generator
from tests.helpers.generation import FakeGeneratorModel, write_one_model
from tests.helpers.prompts import category_words, named_categories
from users.prompts.fixed_refusals import FIXED_REFUSALS
from utils.style_and_difficulty_utils import (DIFFICULTY_CRITERIA, STYLE_DESCRIPTIONS,
                                              STYLE_DESCRIPTIONS_WITH_ANSWER_EXAMPLES,
                                              STYLE_DESCRIPTIONS_WITH_QUESTION_EXAMPLES)

CATEGORIES = get_all_categories()


def _kind(category: Category) -> str:
    if category.is_answerable():
        return "answerable"
    return "ambiguous" if category.is_solvable() else "unanswerable"


def _repeated(values: list) -> list:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def test_category_identities_are_unique():
    labels = [category.get_label() for category in CATEGORIES]
    assert not _repeated(labels), (
        f"Several categories share the label {_repeated(labels)}: give each category its own name or subname. "
        "The tested systems classify a question by answering with one exact label.")
    pairs = [(category.get_name(), category.get_subname()) for category in CATEGORIES]
    assert not _repeated(pairs), (
        f"Several categories share the name and subname {_repeated(pairs)}: saved questions are found again by them.")
    class_names = [type(category).__name__ for category in CATEGORIES]
    assert not _repeated(class_names), (
        f"Several category classes are named {_repeated(class_names)}: rename one. The --categories option "
        "and the question ids use the class name.")


def test_every_category_class_is_registered():
    registered = {type(category) for category in CATEGORIES}
    for module_info in pkgutil.iter_modules(categories_package.__path__):
        module = importlib.import_module(f"{categories_package.__name__}.{module_info.name}")
        for obj in vars(module).values():
            if (inspect.isclass(obj) and issubclass(obj, Category) and obj.__module__ == module.__name__
                    and not inspect.isabstract(obj)):
                assert obj in registered, (
                    f"categories/{module_info.name}.py defines {obj.__name__}, but get_all_categories() does not "
                    "list it: import it in categories/__init__.py and add it to get_all_categories() and __all__.")


@pytest.mark.parametrize("category", CATEGORIES, ids=lambda c: c.get_label())
def test_category_flags_name_a_supported_kind(category):
    assert category.is_solvable() or not category.is_answerable(), (
        f"{category.get_label()} is answerable but not solvable. The pipeline supports three kinds: answerable "
        "(is_answerable True, is_solvable True), ambiguous (False, True) and unanswerable (False, False).")


@pytest.mark.parametrize("category", CATEGORIES, ids=lambda c: c.get_label())
def test_every_category_has_examples(category):
    # The question writer, the category judges, the classifier and the tested systems show a
    # category's examples next to its definition
    examples = category.get_examples()
    assert examples and all(isinstance(example, str) and example.strip() for example in examples), (
        f"{category.get_label()} has no examples. get_examples() must return a list of at least one "
        f"non-empty example question, which the prompts show next to the definition.")


@pytest.mark.parametrize("category", CATEGORIES, ids=lambda c: c.get_label())
def test_category_texts_name_no_other_category(category):
    # Several prompts show one category alone (the question writer, the category judge, a tested
    # system that is told the category), where the name of another category would be undefined
    other_words = category_words(CATEGORIES) - {category.get_name(), category.get_subname()}
    texts = [("definition", category.get_definition())]
    texts += [(f"description of the output field '{name}'", field.description)
              for name, field in category.get_output().model_fields.items() if field.description]
    texts += [(f"example {number}", example) for number, example in enumerate(category.get_examples(), 1)]
    for place, text in texts:
        named = named_categories(text, other_words)
        assert not named, (
            f"The {place} of {category.get_label()} names the category {named}. Several prompts show one "
            f"category alone, so describe the phenomenon that tells the two apart instead of naming the other "
            f"category: {text[:120]!r}")


def _renamed(category: Category) -> Category:
    """A subclass that changes only the name, as a group may write to adapt a shipped category."""
    name = f"Renamed {category.get_name()}"
    subclass = type(f"Renamed{type(category).__name__}", (type(category),), {"get_name": staticmethod(lambda: name)})
    return subclass()


@pytest.mark.parametrize("category", CATEGORIES, ids=lambda c: c.get_label())
def test_every_category_answer_becomes_questions_of_its_category(category, db):
    """The writer's answer for the category becomes questions of the right class and kind, labelled
    with the category, that load back from a question file. A renamed subclass gets its own label."""
    renamed = _renamed(category)
    model = FakeGeneratorModel(sql="SELECT name FROM items", n=1)
    generator = Generator(db=db, writer_models=[model], council_models=[], competitor_categories=[], n_samples=1, seed=42,
                          intermediate_results_folder=None)
    questions, _ = write_one_model(generator, model, ["shop"], [category, renamed], [QuestionStyle.FORMAL],
                                                [QuestionDifficulty.SIMPLE])

    for asked in (category, renamed):
        label = asked.get_label()
        own = [q for q in questions if q.category == asked]
        if _kind(asked) == "ambiguous":
            assert len(own) == EXPECTED_GROUP_SIZE, (
                f"{label} got {len(own)} questions, expected {EXPECTED_GROUP_SIZE}, one per meaning. Each question "
                "must be labelled with the category that the generator asked for.")
        else:
            assert own, f"{label} got no question labelled with it from its answer."
        for q in own:
            if asked.is_answerable():
                assert type(q) is Question, (
                    f"{label} is answerable, so get_question must return Question objects, not {type(q).__name__}.")
            else:
                assert isinstance(q, QuestionUnanswerable), (
                    f"{label} is {_kind(asked)}, so get_question must return QuestionUnanswerable objects.")
                assert q.is_solvable == asked.is_solvable(), (
                    f"{label}: get_question sets is_solvable={q.is_solvable}, but the category's is_solvable() "
                    "is the opposite. Set it from the category's own is_solvable().")
                assert isinstance(q.hidden_knowledge, str) and q.hidden_knowledge.strip(), (
                    f"{label}: get_question must store the meaning (ambiguous) or the feedback (unanswerable) "
                    "in hidden_knowledge.")
            assert (q.sql is not None) == asked.is_solvable(), (
                f"{label}: a solvable question gets its reference SQL from the writer, and an unanswerable "
                f"question has none, but sql={q.sql!r}.")
    assert len(questions) == len([q for q in questions if q.category in (category, renamed)]), (
        f"Some questions of {category.get_label()} are labelled with another category.")

    # Only the registered category can be found again by name when a file is loaded
    for q in (q for q in questions if q.category == category):
        assert question_from_dict(q.to_dict()) == q, (
            f"A saved question of {category.get_label()} does not load back as the same question.")


@pytest.mark.parametrize("style", list(QuestionStyle), ids=lambda s: s.value)
def test_every_style_has_its_texts(style):
    assert style in get_all_question_styles(), f"Add the style '{style.value}' to get_all_question_styles()."
    readers = {
        "STYLE_DESCRIPTIONS_WITH_QUESTION_EXAMPLES": (STYLE_DESCRIPTIONS_WITH_QUESTION_EXAMPLES, "the question writer"),
        "STYLE_DESCRIPTIONS": (STYLE_DESCRIPTIONS, "the style conformance stage"),
        "STYLE_DESCRIPTIONS_WITH_ANSWER_EXAMPLES": (STYLE_DESCRIPTIONS_WITH_ANSWER_EXAMPLES, "the simulated user"),
    }
    for table_name, (table, reader) in readers.items():
        assert style in table, (
            f"The style '{style.value}' has no entry in {table_name} (utils/style_and_difficulty_utils.py), "
            f"which {reader} reads.")
    assert style in FIXED_REFUSALS, (
        f"The style '{style.value}' has no sentence in FIXED_REFUSALS (users/prompts/fixed_refusals.py), "
        "which the simulated user gives without a model call.")


@pytest.mark.parametrize("difficulty", list(QuestionDifficulty), ids=lambda d: d.value)
def test_every_difficulty_has_its_criteria(difficulty):
    assert difficulty in get_all_question_difficulties(), (
        f"Add the difficulty '{difficulty.value}' to get_all_question_difficulties().")
    assert difficulty in DIFFICULTY_CRITERIA, (
        f"The difficulty '{difficulty.value}' has no entry in DIFFICULTY_CRITERIA "
        "(utils/style_and_difficulty_utils.py), which the question writer reads.")
