"""The prompts of the SQL judges: Stage 4 judges whether each reference answers its question,
and Stage 7 judges the challengers' attempts on a question labelled unanswerable. Both share
the rules, the task and the answer format below."""
from db_datasets.db_dataset import CHALLENGER_TIME_LIMIT_SECONDS, DBDataset
from utils.prompt_utils import SCHEMA_ROWS, schema_section
from utils.prompt_utils import APPROXIMATION_SENTENCE, model_field_descriptions
from dataset_dataclasses.question import Question, hidden_knowledge_of
from validators.prompts import JUDGE_CLOSING_LINE
from validators.prompts.result_preview import result_preview
from pydantic import BaseModel
from typing import Annotated
from pydantic import Field
from typing import Literal


class GTSatisfactionResponse(BaseModel):
    answer: Annotated[Literal["Yes", "No"], Field(description="Final verdict: 'Yes' if the SQL query correctly answers the question, "
    "or 'No' if it fails to capture the intended meaning or contains errors. Put only 'Yes' or 'No'.")]

def get_gt_satisfaction_result(response: BaseModel) -> bool:
    answer = GTSatisfactionResponse.model_validate(response).answer.strip().lower()
    return "yes" in answer


def _bullets(items: list[str]) -> str:
    return "".join(f"- {item}\n" for item in items)


# Stage 7 only: an attempt that fills information the database lacks with an assumption is no
# answer. Otherwise a judge could accept an assumed "College Ready" threshold, or the database's
# own SAT average used as the national one, and so remove a sound Missing External Knowledge
# question. Stage 4 does not get the line, because a reference may take its values from the
# evidence or the hidden knowledge.
ASSUMED_VALUE_RULE: str = (
    "The query depends on a value or definition that is not in the database, the question or its evidence, "
    "such as an answer written into the query as a constant, an assumed threshold or definition, or a "
    "statistic computed from the database in place of an outside one"
)

# Stage 7 only: a judge may accept an attempt that approximates the request as the best query
# that the schema allows, also when a No criterion names such queries. The sentence tells the
# judges that rejecting such a query is better. It is conditional and general, so it says
# nothing about the question at hand. Stage 4 does not get it, because a reference may take a
# threshold or definition from the evidence or the hidden knowledge (the reason that keeps
# ASSUMED_VALUE_RULE out of Stage 4 as well).
# The first sentence is shared with the tested systems' question-type guide.
APPROXIMATION_RULE: str = (
    APPROXIMATION_SENTENCE + " Rejecting such a query is better than accepting an answer that does not match "
    "what the user asked for, even when it is the best query that the schema allows."
)


def _validation_task(has_hidden_knowledge: bool, extra_no: tuple[str, ...] = ()) -> str:
    """The criteria for a Yes and for a No; three more apply when hidden knowledge is given.

    extra_no holds No criteria that only one stage adds, before the general last one.
    """
    yes = [
        "The SQL correctly uses tables and columns from the schema",
        "The query logic (joins, WHERE clauses, aggregations, etc.) matches the "
        + ("disambiguated intent" if has_hidden_knowledge else "question's intent"),
        "The results align with what the question asks for",
        # References are the smallest answer, so a judge must not read a reference
        # without unrequested label columns as incomplete (see the No line below)
        "The query returns the values that the question asks for. A query that leaves out identifier or label "
        "columns that the question does not request is complete.",
    ]
    no = [
        "The SQL uses incorrect or non-existent schema elements",
        "The query logic doesn't match the question's requirements",
    ]
    if has_hidden_knowledge:
        yes.append("The hidden knowledge is properly reflected in the SQL structure")
        no.append("The hidden knowledge is ignored or incorrectly applied")
        no.append("The query includes unnecessary columns, JOINs, or table references that belong to an alternative "
                  "interpretation of the ambiguity rather than the one specified by the hidden knowledge")
    no.extend(extra_no)
    no.append("The query would return incorrect or incomplete results")
    return ("## Validation Task\n"
            "Answer **Yes** if:\n" + _bullets(yes) + "\n"
            "Answer **No** if:\n" + _bullets(no) + "\n")


def _response_format(has_hidden_knowledge: bool) -> str:
    """The reasoning guide and the JSON template."""
    if has_hidden_knowledge:
        guide = ("Before answering, consider whether the SQL query correctly implements the disambiguated intent: "
                 "(1) whether the query uses the correct tables and columns from the "
                 "schema, (2) whether the joins, filters, and aggregations match the question's requirements given "
                 "the hidden knowledge, (3) whether the query results align with what the question is asking for, "
                 "and (4) whether the query includes any unnecessary elements (columns, JOINs, or tables) that belong "
                 "to an alternative interpretation rather than the one specified by the hidden knowledge.")
    else:
        guide = ("Before answering, consider whether the SQL query correctly implements the question's intent: "
                 "(1) whether the query uses the correct tables and columns from the "
                 "schema, (2) whether the joins, filters, and aggregations match the question's requirements, and "
                 "(3) whether the query results align with what the question is asking for.")
    return ("## Response Format\n" + guide + "\n\n"
            "Then provide your evaluation as a JSON object with:\n"
            + model_field_descriptions(GTSatisfactionResponse) + "\n\n")


def _schema(db: DBDataset, question: Question, schema_rows: int) -> str:
    return schema_section(db, question.db_id, schema_rows)


def _question_information(db: DBDataset, question: Question, sql_label: str, hidden_knowledge: str | None,
                          max_execution_time: float | None = None) -> str:
    """The question, its evidence and hidden knowledge, the SQL query and the preview of its result (result_preview).

    max_execution_time is the time limit of the query; None uses the dataset's limit.
    """
    assert question.sql is not None, "The SQL query is None."
    prompt = "## Question Information\n"
    prompt += f"**Natural Language Question:** {question.question}\n"
    if question.evidence:
        prompt += f"**Evidence:** {question.evidence}\n"
    if hidden_knowledge:
        prompt += f"**Hidden Knowledge (Disambiguating Information):** {hidden_knowledge}\n"
    prompt += f"**{sql_label}:** {question.sql}\n"
    preview = result_preview(db, question.db_id, question.sql, max_execution_time=max_execution_time)
    if preview is not None:
        prompt += preview + "\n"
    else:
        prompt += "**Query Execution Results:** Query execution returned no results.\n\n"
    return prompt


def get_gt_satisfaction_prompt(db: DBDataset, question: Question, schema_rows: int = SCHEMA_ROWS) -> str:
    """Stage 4: does the reference SQL answer its question, read with the hidden knowledge of an ambiguous question?

    The sections run from the text that every request of the batch shares to the request's
    own content, for prefix caching: role and context, validation task and response format,
    database schema, the question with its SQL, and the closing line.
    """
    hidden_knowledge = hidden_knowledge_of(question)
    has_hidden_knowledge = bool(hidden_knowledge)

    prompt = "You are an expert SQL validator for text-to-SQL benchmarks. " \
             "Your task is to verify whether a ground truth SQL query correctly answers a natural language question"
    if has_hidden_knowledge:
        prompt += " after disambiguation through hidden knowledge.\n\n"
        prompt += "## Context\n"
        prompt += "The original question was ambiguous or underspecified. The user has provided hidden knowledge " \
                  "that clarifies their intent. Your job is to evaluate whether the provided SQL query correctly " \
                  "implements this disambiguated intent and reflects the intended meaning of the question.\n\n"
    else:
        prompt += ".\n\n"
        prompt += "## Context\n"
        prompt += "This is a straightforward question that can be answered directly using the database schema. " \
                  "Your job is to evaluate whether the provided SQL query correctly answers the question.\n\n"

    prompt += _validation_task(has_hidden_knowledge)
    prompt += _response_format(has_hidden_knowledge)
    prompt += _schema(db, question, schema_rows)
    prompt += _question_information(db, question, "Ground Truth SQL Query", hidden_knowledge)
    prompt += JUDGE_CLOSING_LINE
    return prompt


def get_unsolvability_judge_prompt(db: DBDataset, question: Question, schema_rows: int = SCHEMA_ROWS) -> str:
    """Stage 7: does a council model's SQL answer a question that was generated as unanswerable?

    The judges receive the question as the user asks it, without the unanswerability
    explanation; this builder never shows hidden knowledge, whatever the question holds.
    The SQL is labelled as a candidate, not as the ground truth, and the context states only
    the judge's job, without a remark on whether the question is answerable. The
    criteria and the response format are those of Stage 4 for a question without hidden
    knowledge, with one more No criterion: a query that depends on an assumed value is no
    answer (ASSUMED_VALUE_RULE). The context adds that rejecting a query that approximates
    the request is better than accepting it (APPROXIMATION_RULE). Both are
    general, so they say nothing about this question.
    """
    prompt = "You are an expert SQL validator for text-to-SQL benchmarks. " \
             "Your task is to verify whether a candidate SQL query correctly answers a natural language question.\n\n"
    prompt += "## Context\n"
    prompt += ("Your job is to evaluate whether the candidate SQL query answers the question as it is asked. "
               + APPROXIMATION_RULE + "\n\n")
    prompt += _validation_task(has_hidden_knowledge=False, extra_no=(ASSUMED_VALUE_RULE,))
    prompt += _response_format(has_hidden_knowledge=False)
    prompt += _schema(db, question, schema_rows)
    # The candidate is a challenger's SQL, so it runs with the challengers' limit
    prompt += _question_information(db, question, "Candidate SQL Query", hidden_knowledge=None,
                                    max_execution_time=CHALLENGER_TIME_LIMIT_SECONDS)
    prompt += JUDGE_CLOSING_LINE
    return prompt
