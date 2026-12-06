"""Builders of prompts over a stub database, and a check that a text names a category, for the prompt and taxonomy tests."""
import re
from types import SimpleNamespace

from categories.category import Category
from dataset_dataclasses.question import QuestionDifficulty, QuestionStyle
from db_datasets.db_dataset import QueryExecution
from generators.prompts.generator_prompt import get_generation_prompt

# A database that gives a one-table schema and one row for every query, through both query methods
STUB_DB = SimpleNamespace(get_schema_prompt=lambda db_id, rows: "CREATE TABLE t (id INTEGER);",
                          execute_query=lambda **kwargs: [(1,)],
                          execute_query_detailed=lambda **kwargs: QueryExecution(
                              ok=True, columns=["id"], rows=[(1,)], error=None, elapsed_seconds=0.0, timed_out=False))


def writer_prompt(category: Category) -> str:
    """The question writer's prompt for one category, with the arguments that the generator passes."""
    return get_generation_prompt(db=STUB_DB, category=category, db_id="db", question_style=QuestionStyle.FORMAL,
                                 question_difficulty=QuestionDifficulty.SIMPLE)


def category_words(categories: list[Category]) -> set[str]:
    """Every name and subname of the categories."""
    return {category.get_name() for category in categories} | {
        category.get_subname() for category in categories if category.get_subname()}


def named_categories(text: str, words: set[str]) -> list[str]:
    """Return the category names and subnames that the text names, as whole words.

    A one-word name such as "Answerable" is also a plain word, so only its capitalized form
    counts. A longer name counts in any case.
    """
    named = []
    for word in sorted(words):
        flags = 0 if " " not in word else re.IGNORECASE
        if re.search(r"\b" + re.escape(word) + r"\b", text, flags):
            named.append(word)
    return named
