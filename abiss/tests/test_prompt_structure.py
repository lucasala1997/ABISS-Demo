"""The structure that every prompt shares, for any taxonomy.

A category appears in every prompt in one layout, built from its own class (label, optional
type, definition, examples). Every prompt whose model reasons before a JSON object ends with one
closing form. The texts that all categories share name no category and no category's field.
Sentinel categories, whose texts appear nowhere else, show that an edited taxonomy reaches each
prompt by itself.
"""
import re
from dataclasses import replace
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

from agents.prompts import system_response_prompt
from agents.prompts.system_category_prompt import (get_category_classification_prompt,
                                                   get_category_classification_response_model)
from agents.prompts.system_response_prompt import SystemResponseModel, SystemResponseModelLimited
from agents.prompts.system_response_prompt import _closing_line as system_closing_line
from categories import get_all_categories
from categories.missing_external_knowledge import MissingExternalKnowledgeCategory
from categories.structure_ambiguity_scope import StructureAmbiguityScopeCategory
from dataset_dataclasses.question import QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from generators.prompts.sql_prompt import get_sql_generation_prompt
from evaluators.prompts.feedback_evaluation_prompt import get_feedback_evaluation_prompt
from generators.generator import Generator
from generators.prompts.generator_prompt import get_generation_prompt
from tests.helpers.benchmark import grading_conversation, make_question, make_unanswerable
from tests.helpers.generation import FakeGeneratorModel, write_one_model
from tests.helpers.prompts import STUB_DB, category_words, named_categories, writer_prompt
from users.prompts.user_answer_prompt import NL_CLOSING
from users.prompts.user_label_prompt import CLOSING as LABEL_CLOSING
from utils.prompt_utils import category_block
from validators.prompts.category_conformance_prompt import category_section, get_category_conformance_prompt
from validators.prompts.category_consistency_prompt import get_category_consistency_prompt
from validators.prompts.feedback_quality_check_prompt import (FEEDBACK_QUALITY_CHECK_INSTRUCTIONS,
                                                              get_feedback_quality_check_prompt)
from validators.prompts.sql_judge_prompt import (
    APPROXIMATION_RULE, ASSUMED_VALUE_RULE, get_gt_satisfaction_prompt, get_unsolvability_judge_prompt,
)
from validators.prompts.style_conformance_prompt import get_style_conformance_prompt

CATEGORIES = get_all_categories()


class SentinelAmbiguity(StructureAmbiguityScopeCategory):
    @staticmethod
    def get_name() -> str:
        return "Sentinel Name"

    @staticmethod
    def get_subname() -> str | None:
        return "Sentinel Sub"

    @staticmethod
    def get_definition() -> str:
        return "Sentinel definition text."

    @staticmethod
    def get_examples() -> list[str]:
        return ["Sentinel example one?", "Sentinel example two?"]


class SentinelUnanswerable(MissingExternalKnowledgeCategory):
    @staticmethod
    def get_name() -> str:
        return "Sentinel Gap"

    @staticmethod
    def get_definition() -> str:
        return "Sentinel gap definition."


def _ambiguous_question() -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="db", question="Which items are expensive?", evidence=None, sql="SELECT 1",
                                category=SentinelAmbiguity(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge="Above 5.",
                                is_solvable=True)


def _unanswerable_question() -> QuestionUnanswerable:
    return make_unanswerable("q1", SentinelUnanswerable(), "The conversion rate is missing.")


def _section(prompt: str, start: str, end: str) -> str:
    return prompt[prompt.index(start):prompt.index(end)]


def _last_line(text: str) -> str:
    return text.rstrip("\n").splitlines()[-1]


# --- One layout for a category, from its own class ---------------------------------------------

def test_category_block_layout():
    assert category_block(SentinelAmbiguity(), kind="Ambiguous") == (
        "**Category:** Sentinel Name (Sentinel Sub)\n**Type:** Ambiguous\n"
        "**Definition:** Sentinel definition text.\n"
        "**Examples:**\n- Sentinel example one?\n- Sentinel example two?\n")
    # Without a subname the label is the name alone, and the type and the examples are optional
    assert category_block(SentinelUnanswerable(), examples=False) == \
        "**Category:** Sentinel Gap\n**Definition:** Sentinel gap definition.\n"


def test_question_writer_shows_the_category_block(db):
    model = FakeGeneratorModel(sql="SELECT name FROM items", n=1)
    generator = Generator(db=db, writer_models=[model], council_models=[], competitor_categories=[], n_samples=1,
                          seed=42, intermediate_results_folder=None)
    write_one_model(generator, model, ["shop"], [SentinelAmbiguity()], [QuestionStyle.FORMAL],
                                 [QuestionDifficulty.SIMPLE])
    assert category_block(SentinelAmbiguity()) in model.first_prompts["question_generation"]


def test_judges_show_the_category_block():
    # The category judge and the category consistency judge share category_section
    assert category_section("Category A", SentinelAmbiguity()) == \
        "## Category A\n" + category_block(SentinelAmbiguity()) + "\n"
    prompt = get_feedback_quality_check_prompt(STUB_DB, _unanswerable_question())
    assert "## Question Category\n" + category_block(SentinelUnanswerable()) in prompt


def test_tested_systems_show_the_category_block():
    category = SentinelAmbiguity()
    assert category_block(category, kind="Ambiguous") in system_response_prompt._diagnosed_category_section(category)
    assert category_block(category, kind="Ambiguous") in system_response_prompt._taxonomy_reference_section([category])
    prompt = get_category_classification_prompt(STUB_DB, make_question("How many?"), [category],
                                                get_category_classification_response_model([category]))
    # The classifier shows the type line too
    assert category_block(category, kind="Ambiguous") in prompt


# --- One closing form for every prompt that ends with a JSON object ------------------------------

FORM = re.compile(r"^(?:[A-Z][^:\n]*: [a-z]|[A-Z])[^\n]*, then end your answer with the JSON object "
                  r"described in the (?:Output|Response) Format section(?:: [^\n]+)?\.$")
STEP_BY_STEP, BRIEF = "think step by step", "give brief reasoning"


def test_every_json_prompt_ends_with_the_common_closing_form():
    """Every prompt whose model reasons and then answers with a JSON object ends with one sentence:
    "[Task: ]<reasoning>, then end your answer with the JSON object described in the <name> section[: detail]."
    Every role thinks step by step, except the simulated user's labels, whose response format
    caps the reasoning."""
    ambiguous, unanswerable = _ambiguous_question(), _unanswerable_question()
    classifier_categories = [SentinelAmbiguity(), SentinelUnanswerable()]
    endings = {
        "category judge": (get_category_conformance_prompt(STUB_DB, [ambiguous]), STEP_BY_STEP),
        "reference SQL judge": (get_gt_satisfaction_prompt(STUB_DB, ambiguous), STEP_BY_STEP),
        "unsolvability judge": (get_unsolvability_judge_prompt(STUB_DB, replace(unanswerable, sql="SELECT 1")),
                                STEP_BY_STEP),
        "feedback quality judge": (get_feedback_quality_check_prompt(STUB_DB, unanswerable), STEP_BY_STEP),
        "category consistency judge": (get_category_consistency_prompt(
            STUB_DB, SentinelAmbiguity(), StructureAmbiguityScopeCategory(), [ambiguous]), STEP_BY_STEP),
        "style judge": (get_style_conformance_prompt(STUB_DB, ambiguous), STEP_BY_STEP),
        "question writer": (writer_prompt(SentinelAmbiguity()), STEP_BY_STEP),
        "SQL writer": (get_sql_generation_prompt(STUB_DB, "db", "How many rows are there?"), STEP_BY_STEP),
        "category classifier": (get_category_classification_prompt(
            STUB_DB, make_question("How many rows are there?"), classifier_categories,
            get_category_classification_response_model(classifier_categories)), STEP_BY_STEP),
        "tested system, final turn": (system_closing_line(True), STEP_BY_STEP),
        "tested system, other turns": (system_closing_line(False), STEP_BY_STEP),
        "feedback grader": (get_feedback_evaluation_prompt(STUB_DB, grading_conversation(SentinelUnanswerable())),
                            STEP_BY_STEP),
        "simulated user, answers": (NL_CLOSING, STEP_BY_STEP),
        "simulated user, labels": (LABEL_CLOSING, BRIEF),
    }
    for name, (prompt, reasoning) in endings.items():
        line = _last_line(prompt).strip()
        assert FORM.match(line), (name, line)
        assert f"{reasoning}, then end your answer" in line.lower(), (name, line)


# --- The shared texts name no category -----------------------------------------------------------

@pytest.mark.parametrize("category", CATEGORIES, ids=lambda c: c.get_label())
def test_writer_process_names_every_output_field(category):
    # The writer's Generation Process reads the field names from the category's output model
    process = _section(writer_prompt(category), "## Generation Process", "## Question Style Requirements")
    for name in category.get_output().model_fields:
        assert f"**{name}**" in process, name


class _NeutralOutput(BaseModel):
    question: Annotated[str, Field(description="The question.")]
    field_a: Annotated[str, Field(description="A first text.")]
    field_b: Annotated[str, Field(description="A second text.")]


KIND_NAMES = {(True, True): "answerable", (False, True): "ambiguous", (False, False): "unanswerable"}


class _SentinelCategory:
    """A category of one kind whose texts and fields belong to no category of the taxonomy."""

    def __init__(self, is_answerable: bool, is_solvable: bool):
        self.answerable, self.solvable = is_answerable, is_solvable

    def is_answerable(self): return self.answerable
    def is_solvable(self): return self.solvable
    def get_label(self): return "Sentinel"
    def get_definition(self): return "Sentinel definition."
    def get_examples(self): return None
    def get_output(self): return _NeutralOutput
KINDS = sorted({(category.is_answerable(), category.is_solvable()) for category in CATEGORIES})


@pytest.mark.parametrize("is_answerable, is_solvable", KINDS, ids=[KIND_NAMES[kind] for kind in KINDS])
def test_writer_kind_lines_name_no_category_and_no_field(is_answerable, is_solvable):
    # The guidelines and the process lines of a kind serve every category of that kind
    prompt = get_generation_prompt(db=STUB_DB, category=_SentinelCategory(is_answerable, is_solvable), db_id="db",
                                   question_style=QuestionStyle.FORMAL,
                                   question_difficulty=QuestionDifficulty.SIMPLE)
    shared = _section(prompt, "## Quality Guidelines", "## Question Style Requirements")
    kind = KIND_NAMES[(is_answerable, is_solvable)]
    assert named_categories(shared, category_words(CATEGORIES)) == [], kind
    fields = {name for category in CATEGORIES for name in category.get_output().model_fields} - {"question"}
    leaked = sorted(name for name in fields if f"**{name}**" in shared or ("_" in name and name in shared))
    assert leaked == [], kind


def test_feedback_texts_name_no_category():
    # The feedback judge's instructions, the grader and the systems' feedback field serve every category
    words = category_words(CATEGORIES + [SentinelUnanswerable()])
    texts = {
        "feedback quality instructions": FEEDBACK_QUALITY_CHECK_INSTRUCTIONS,
        "feedback grader": get_feedback_evaluation_prompt(STUB_DB, grading_conversation(SentinelUnanswerable())),
        "system feedback field": SystemResponseModel.model_fields["system_feedback"].description,
        "system feedback field, final turn": SystemResponseModelLimited.model_fields["system_feedback"].description,
    }
    for name, text in texts.items():
        assert named_categories(text, words) == [], name


def test_only_the_stage_7_judges_get_the_assumed_value_rule():
    """Stage 7 judges reject a query that depends on an assumed value, and their context says
    that rejecting a query that approximates the request is better than accepting it. Stage 4
    keeps the shared criteria and its own context, because a reference may take its values from the evidence
    or hidden knowledge."""
    stage7 = get_unsolvability_judge_prompt(STUB_DB, replace(_unanswerable_question(), sql="SELECT 1"))
    no_section = _section(stage7, "Answer **No** if:", "## Response Format")
    assert f"- {ASSUMED_VALUE_RULE}\n- The query would return incorrect or incomplete results" in no_section
    assert APPROXIMATION_RULE in _section(stage7, "## Context", "## Validation Task")
    for name, question in {"ambiguous": _ambiguous_question(), "answerable": make_question("How many rows are there?")}.items():
        stage4 = get_gt_satisfaction_prompt(STUB_DB, question)
        assert ASSUMED_VALUE_RULE not in stage4 and APPROXIMATION_RULE not in stage4, name


# --- The generation's prompts stay those that generated the released dataset --------------------

# The SHA-256 of each prompt that generated the released dataset, built for the inputs below. These
# prompts must not change, also through the shared constants of utils/prompt_utils.py.
GENERATION_PROMPT_SHA256 = {
    "SQL writer": "b6c5e4d7bc791a86a6d28fb4ada521abfb2629e3750db62a9931f4fa8f31197a",
    "SQL challenger": "09e64ba0337b4b1bf4d6902139e4ae5094f58d1e9786d0e3c7d4e0f41c7f940b",
    "Stage 7 judge": "937c91dae31cf0a9a855033724509387470eda35fd12b63b43f962a585b53069",
    "question writer": "7a0b89ab35042a05e1cd4042ee863a349e6b04c45775bbed3c7c35359bdff8dc",
    "Stage 3 judge": "283c544644efa515936b811548063073efc4d737e3e37c4ea3015358c8732687",
    "Stage 4 judge": "db7f10b53d2160bf64ae1a95df5875c4090b5826592fb76d8bcb33920042858d",
    "Stage 8 judge": "a1d0bf2e106965d566713d6f0ea89abe5f5d2a3d066871686be64388b472759a",
    "Stage 9 judge": "893f19f2aaab49c1bd97a50ed77a9b9dc498699eb4dfcbc670968c9b72b720a6",
    "Stage 10 judge": "451fbc230d176a451671183380fa559ad91ad8a905302733a1dd311b771f1bf9",
}


def _fixed_generation_prompts() -> dict[str, str]:
    """Every prompt of the generation, on fixed inputs: the question writer, the SQL prompt (as the writer
    and as a challenger) and the judges of Stages 3, 4, 7, 8, 9 and 10."""
    from types import SimpleNamespace

    from categories.answerable import AnswerableWithoutEvidenceCategory
    from dataset_dataclasses.question import Question

    from db_datasets.db_dataset import QueryExecution

    def execute(db_id, sql, max_execution_time=None):
        # The result preview asks for each table's size, then for the candidate's rows
        if sql.startswith("SELECT COUNT(*)"):
            return QueryExecution(ok=True, columns=["COUNT(*)"], rows=[(3,)], error=None, elapsed_seconds=0.0,
                                  timed_out=False)
        return QueryExecution(ok=True, columns=["name", "sat_avg"], rows=[("Lincoln High", 1210.5)], error=None,
                              elapsed_seconds=0.0, timed_out=False)

    db = SimpleNamespace(get_schema_prompt=lambda db_id, rows: "CREATE TABLE schools (id INTEGER PRIMARY KEY, "
                                                               "name TEXT, sat_avg REAL);",
                         execute_query_detailed=execute)
    question = QuestionUnanswerable(
        db_id="schools_db", question="Which schools beat the national SAT average?",
        evidence="SAT average refers to sat_avg.", sql="SELECT name, sat_avg FROM schools WHERE sat_avg > 1050",
        category=MissingExternalKnowledgeCategory(), question_style=QuestionStyle.FORMAL,
        question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge="The national SAT average is not in the database.",
        is_solvable=False)
    answerable = Question(
        db_id="schools_db", question="Which schools have an SAT average above 1100?", evidence=None,
        sql="SELECT name FROM schools WHERE sat_avg > 1100", category=AnswerableWithoutEvidenceCategory(),
        question_style=QuestionStyle.FORMAL, question_difficulty=QuestionDifficulty.SIMPLE)
    return {
        "SQL writer": get_sql_generation_prompt(db, "schools_db", "Which schools have an SAT average above 1100?",
                                                evidence="SAT average refers to sat_avg.",
                                                hidden_knowledge="Above means strictly greater than."),
        "SQL challenger": get_sql_generation_prompt(db, "schools_db", "Which schools have an SAT average above 1100?"),
        "Stage 7 judge": get_unsolvability_judge_prompt(db, question),
        "question writer": get_generation_prompt(db=db, category=StructureAmbiguityScopeCategory(), db_id="schools_db",
                                                 question_style=QuestionStyle.COLLOQUIAL,
                                                 question_difficulty=QuestionDifficulty.MODERATE),
        "Stage 3 judge": get_category_conformance_prompt(db, [answerable]),
        "Stage 4 judge": get_gt_satisfaction_prompt(db, answerable),
        "Stage 8 judge": get_feedback_quality_check_prompt(db, question),
        "Stage 9 judge": get_category_consistency_prompt(db, MissingExternalKnowledgeCategory(),
                                                         StructureAmbiguityScopeCategory(), [question]),
        "Stage 10 judge": get_style_conformance_prompt(db, answerable),
    }


def test_the_generation_prompts_equal_those_of_the_released_dataset():
    """Every prompt of the generation is byte-identical to the prompt that generated the released dataset."""
    import hashlib

    prompts = _fixed_generation_prompts()
    assert {name: hashlib.sha256(prompt.encode("utf-8")).hexdigest() for name, prompt in prompts.items()} == \
        GENERATION_PROMPT_SHA256


# --- The benchmark's prompts stay those of the paper's benchmark ---------------------------------

# The SHA-256 of each prompt of the paper's benchmark, built for the inputs below. These prompts must
# not change. The schema stub names its row count, so the five example
# rows that the systems and the graders see are part of each hash.
BENCHMARK_PROMPT_SHA256 = {
    "system classification": "6f42e7bcf13d939636d9ea9df13c36c7e620c5bd69e472353c5c6eb6fff20990",
    "system response, ground truth, first turn": "9fd9d896050bee0775a27ae0e208efd6bde47fe5f6d4827e48c9207f09ff1749",
    "system response, ground truth, middle turn": "f2e0e7bab4662d91c33517c0e37af4d3c0068408ba86d97a200e94a531ee9fe3",
    "system response, ground truth, final turn": "2e0fec669b1c2c8a73546361930e590935f760b7650dad34019db235a4a4b353",
    "system response, predicted, first turn": "35b2f6d25bd9aebe6b2fa627edcc99021c8bf81c69e19ff319f919903fae7bf9",
    "system response, predicted, final turn": "63f3ebd771b863e5fe97a20ccea5a830df8bf0e31dcdf323dddceefe694b545c",
    "system response, taxonomy-only, first turn": "6687cd274f43e43c2a50ba12b2d131e2e08b728d7f4aef737cc19b89b36feb80",
    "system response, taxonomy-only, final turn": "fc4dcf7ac328b66c9f1790534b10cc604666d96b8a69a93da42fcfbdf8851dbd",
    "system response, taxonomy-free, first turn": "b428881ef914fd0544abe1f98d2a454242deba7af437359be38bf4143ccf239d",
    "system response, taxonomy-free, final turn": "2c0941ea582c66377587c169992601aeacf1af5362a1c53cc5b218b1d642ea0e",
    "feedback grader": "ed9e2e5791728ab90a38eddb4f5c7be0d77ec29b5facfdea1c72b78e2907587f",
    "user label, answerable": "5eeff74ca8b942f93a6ea6ed206cb2b57fc3bb018abe6be991cb20d0120cb8e6",
    "user label, ambiguous": "3b6c71465329d3c6f07fb9a180bd4851c15256e04d3c84f8329fcb583445db24",
    "user answer, relevant": "cd62afe71256c9943954406b56bc9027ba3ef093e6b59ba1bf8e2b94a0fc3113",
    "user answer, technical": "d08943509c1b5cdcab214a96fe71cf63a3aef6fa234d6186179c09d2b3c4cf4d",
}


def _fixed_benchmark_prompts() -> dict[str, str]:
    """The tested systems', the simulated user's and the feedback graders' prompts, on fixed inputs."""
    from types import SimpleNamespace

    from categories import AnswerableWithEvidenceCategory, LexicalVaguenessCategory
    from dataset_dataclasses.benchmark import CategoryUse, Conversation, Interaction, SystemResponse
    from dataset_dataclasses.question import Question
    from users.prompts.user_answer_prompt import get_user_answer_prompt_relevant, get_user_answer_prompt_technical
    from users.prompts.user_label_prompt import (get_user_label_prompt_answerable,
                                                    get_user_label_prompt_solvable)
    from users.sql_ast import SQLNode

    db = SimpleNamespace(get_schema_prompt=lambda db_id, rows: (
        f"CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL); -- {db_id}, {rows} example rows"))
    categories = get_all_categories()
    style, difficulty = QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE
    answerable = Question(db_id="shop", question="How many items cost more than 100 euros?",
                          evidence="Prices are in euros.", sql="SELECT COUNT(*) FROM items WHERE price > 100",
                          category=AnswerableWithEvidenceCategory(), question_style=style,
                          question_difficulty=difficulty)
    ambiguous = QuestionUnanswerable(db_id="shop", question="Which items are expensive?", evidence="Prices are in euros.",
                                     sql="SELECT name FROM items WHERE price > 100", category=LexicalVaguenessCategory(),
                                     question_style=style, question_difficulty=difficulty,
                                     hidden_knowledge="Expensive means a price above 100 euros.", is_solvable=True)
    unanswerable = QuestionUnanswerable(db_id="shop", question="What is the total price in dollars?", evidence=None,
                                        sql=None, category=MissingExternalKnowledgeCategory(), question_style=style,
                                        question_difficulty=difficulty,
                                        hidden_knowledge="The exchange rate to dollars is not in the database.",
                                        is_solvable=False)
    asked = Interaction(system_response=SystemResponse(system_question="Do you mean a price above 100 euros?"))
    answered = Interaction(system_response=SystemResponse(system_question="Do you mean a price above 100 euros?"),
                           user_response="Yes, above 100 euros.")
    nodes = [SQLNode(node_id=0, clause_type="SELECT", sql_fragment="name"),
             SQLNode(node_id=1, clause_type="FROM", sql_fragment="items"),
             SQLNode(node_id=2, clause_type="WHERE", sql_fragment="price > 100")]
    prompts = {"system classification": get_category_classification_prompt(
        db, ambiguous, categories, get_category_classification_response_model(categories))}  # type: ignore[arg-type]
    uses = {"ground truth": (CategoryUse.GROUND_TRUTH, ambiguous.category),
            "predicted": (CategoryUse.PREDICTED, StructureAmbiguityScopeCategory()),
            "taxonomy-only": (CategoryUse.NO_CATEGORY, None), "taxonomy-free": (CategoryUse.NO_TAXONOMY, None)}
    for mode, (use, category) in uses.items():
        for turn, step, interactions in (("first turn", 0, []), ("final turn", 3, [answered])):
            conversation = Conversation(question=ambiguous, category_use=use, interactions=interactions)
            prompts[f"system response, {mode}, {turn}"] = system_response_prompt.get_system_response_prompt(
                db, conversation, category, step, 3, categories=categories)[0]  # type: ignore[arg-type]
    # A turn after an answered question that still allows another question
    conversation = Conversation(question=ambiguous, category_use=CategoryUse.GROUND_TRUTH, interactions=[answered])
    prompts["system response, ground truth, middle turn"] = system_response_prompt.get_system_response_prompt(
        db, conversation, ambiguous.category, 1, 3, categories=categories)[0]  # type: ignore[arg-type]
    prompts["feedback grader"] = get_feedback_evaluation_prompt(db, Conversation(  # type: ignore[arg-type]
        question=unanswerable, category_use=CategoryUse.GROUND_TRUTH, interactions=[],
        predicted_feedback="The database has no exchange rate."))
    on_answerable = Conversation(question=answerable, category_use=CategoryUse.GROUND_TRUTH, interactions=[asked])
    on_ambiguous = Conversation(question=ambiguous, category_use=CategoryUse.GROUND_TRUTH, interactions=[asked])
    prompts["user label, answerable"] = get_user_label_prompt_answerable(on_answerable, nodes)
    prompts["user label, ambiguous"] = get_user_label_prompt_solvable(on_ambiguous, nodes)
    prompts["user answer, relevant"] = get_user_answer_prompt_relevant(on_ambiguous)
    prompts["user answer, technical"] = get_user_answer_prompt_technical(
        on_ambiguous, ["Use: price from items", "Keep the rows whose price is above 100"])
    return prompts


def test_the_benchmark_prompts_equal_those_of_the_papers_benchmark():
    """The prompts of the tested systems in the four category uses, of the simulated user and of the feedback graders
    are byte-identical to the prompts of the paper's benchmark."""
    import hashlib

    prompts = _fixed_benchmark_prompts()
    hashes = {name: hashlib.sha256(prompt.encode("utf-8")).hexdigest() for name, prompt in prompts.items()}
    changed = sorted(name for name in hashes.keys() | BENCHMARK_PROMPT_SHA256.keys()
                     if hashes.get(name) != BENCHMARK_PROMPT_SHA256.get(name))
    assert not changed, (f"These benchmark prompts differ from the paper's: {changed}. Print "
                         f"_fixed_benchmark_prompts()[name] to see one.")
