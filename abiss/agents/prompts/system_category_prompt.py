from db_datasets.db_dataset import DBDataset
from pydantic import BaseModel, Field, create_model
from typing import Literal
from utils.prompt_utils import (BENCHMARK_SCHEMA_ROWS, category_block, category_type_label, json_closing_line,
                                model_field_descriptions, schema_section)
from dataset_dataclasses.question import Question
from categories.category import Category


def category_label(category: Category) -> str:
    """Return the identifier a classifier answers with for this category.

    The label is "Name (Subname)", or "Name" for a category without a subname. The
    classification prompt prints each option exactly as its label, so a model that copies
    an option gives a valid answer. Labels are unique within a taxonomy.
    """
    return category.get_label()


def get_category_classification_response_model(categories: list[Category]) -> type[BaseModel]:
    """Build the classifier's output schema for this taxonomy.

    The single field must be one of the categories' labels. The copy into the format is
    decoded with this schema, so it can only give a valid label, and no answer needs a
    fallback rule.
    """
    labels = tuple(category_label(category) for category in categories)
    if not labels:
        raise ValueError("Category classification needs at least one category.")
    if len(set(labels)) != len(labels):
        raise ValueError(f"Category labels must be unique, got {labels}.")
    allowed = ", ".join(f"'{label}'" for label in labels)
    return create_model(
        "CategoryClassificationResponse",
        # Literal[tuple] expands to one Literal value per label
        category=(Literal[labels],  # type: ignore[valid-type]
                  Field(description=f"The category that best describes this question. Must be one of: {allowed}.")),
    )


def get_category_result(response: BaseModel) -> str:
    """Return the category label of a validated classification response."""
    label = getattr(response, "category")
    assert isinstance(label, str), f"Unexpected classification response: {response!r}"
    return label


def get_category_classification_prompt(db: DBDataset, question: Question, categories: list[Category],
                                       response_model: type[BaseModel]) -> str:
    """Generate a prompt for classifying a question into a category.

    response_model is the schema from get_category_classification_response_model for the
    same categories; its field description tells the model the valid labels. The benchmark
    passes the gold-free QuestionView as question, the tests also pass a full Question, and
    the prompt reads only the db_id, question and evidence that both have.

    The static sections (role, categories, task, output format) come before the database
    schema and the question, so that all requests share them in vLLM's prefix cache.
    Each category is printed as its exact label, with the type line
    that the systems' taxonomy listing shows.
    """
    prompt = "You are an expert in analyzing natural language questions for text-to-SQL systems. " \
             "Your task is to classify a question into one of several categories based on whether it can be " \
             "directly answered with a SQL query or requires clarification/additional information.\n\n"

    prompt += "## Available Categories\n"
    prompt += "Analyze the question and classify it into ONE of the following categories. " \
              "The label after **Category:** is the exact value to answer with:\n\n"
    # The common category layout with examples, as in the systems' Taxonomy-Only listing.
    # With its type line too, from the label function that the systems' prompt uses.
    for category in categories:
        prompt += category_block(category, kind=category_type_label(category)) + "\n"

    prompt += "## Classification Task\n"
    prompt += "Carefully analyze the question and determine which category it belongs to. Consider:\n"
    prompt += "- Can the question be directly answered with the given schema?\n"
    prompt += "- Is there any ambiguity or missing information?\n"
    prompt += "- If ambiguous, can it be resolved through user interaction?\n"
    prompt += "- If information is missing, is it schema-related or external knowledge?\n\n"

    prompt += "## Output Format\n"
    prompt += "Provide your classification as a JSON object with:\n"
    prompt += model_field_descriptions(response_model) + "\n\n"

    prompt += schema_section(db, question.db_id, BENCHMARK_SCHEMA_ROWS)

    prompt += "## Question to Classify\n"
    prompt += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    prompt += "\n"

    # The classifier thinks step by step too, so that classification does not depend on
    # whether a system reasons natively, as the answer step already ensures
    prompt += json_closing_line("Output Format", task="Classify the question now")

    return prompt
