from dataclasses import dataclass
from typing import Any
from dataset_dataclasses.question import Question, question_from_dict
from utils.dataclass_utils import generic_to_dict
from categories.category import Category
from categories import get_category_by_name_and_subname
from enum import Enum


class RelevancyLabel(str, Enum):
    RELEVANT = "Relevant"
    TECHNICAL = "Technical"
    IRRELEVANT = "Irrelevant"

class CategoryUse(Enum):
    GROUND_TRUTH = "ground_truth"
    PREDICTED = "predicted"
    NO_CATEGORY = "no_category"
    NO_TAXONOMY = "no_taxonomy"


# The category uses that show the system no single category: Taxonomy-Only shows the whole
# taxonomy and Taxonomy-Free shows nothing. They need no predicted category.
USES_WITHOUT_CATEGORY: frozenset[CategoryUse] = frozenset({CategoryUse.NO_CATEGORY, CategoryUse.NO_TAXONOMY})


@dataclass
class SystemResponse:
    system_question: str | None = None
    system_sql: str | None = None
    system_feedback: str | None = None
    # How the system obtained this response, as the system reports it. Our adapter gives
    # agents.system_llm.get_answer_record: the copy's status, the forced closure, the free
    # answer, the token counts and the id of the answer's line in the run's
    # trace log, which keeps its reasoning and its copy text. The copy itself is this
    # response. None for systems that do not report it, and for the failed turn that ends the
    # Predicted mode of a question whose classification the system declined.
    response_record: dict[str, Any] | None = None
    # The benchmark's check of this response, {"passed": ..., "problems": [...]} under its
    # name, "one_action" (benchmarks/response_check.py).
    check_results: dict[str, dict[str, Any]] | None = None
    # The action fields as the system gave them, kept only where the benchmark changed
    # them: a failed turn has all three cleared, and empty-like text becomes None.
    received_fields: dict[str, str | None] | None = None

    def __str__(self) -> str:
        if self.system_question is not None:
            return self.system_question
        if self.system_sql is not None:
            return self.system_sql
        if self.system_feedback is not None:
            return self.system_feedback
        return ""

    def to_dict(self) -> dict:
        return generic_to_dict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SystemResponse":
        return cls(
            system_question=d["system_question"],
            system_sql=d["system_sql"],
            system_feedback=d["system_feedback"],
            response_record=d["response_record"],
            check_results=d["check_results"],
            received_fields=d["received_fields"],
        )

@dataclass
class Interaction:
    system_response: SystemResponse
    user_response: str | None = None
    relevance: RelevancyLabel | None = None

    def to_dict(self) -> dict:
        return generic_to_dict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Interaction":
        system_response = SystemResponse.from_dict(d["system_response"])
        return cls(
            system_response=system_response,
            user_response=d["user_response"],
            relevance=RelevancyLabel(d["relevance"]) if d["relevance"] is not None else None,
        )

@dataclass
class Conversation:
    """One question asked to one tested system in one category use, with its turns and its scores.

    The benchmark fills interactions and the predicted fields while the system and the simulated user talk. After
    the last turn, the evaluators set the metric fields: recognition and classification (Predicted mode only),
    solved (EX) and explained (FB), each None where its metric does not apply. docs/OUTPUTS.md#metrics defines when
    each is true, false or None.
    """
    question: Question
    category_use: CategoryUse
    interactions: list[Interaction]

    predicted_category: Category | None = None
    predicted_sql: str | None = None
    predicted_feedback: str | None = None

    recognition: bool | None = None
    classification: bool | None = None
    solved: bool | None = None
    explained: bool | None = None
    # Hedging on an ambiguous question (an appendix metric). hedgeable: the references of the
    # two meanings return the same number of rows, so one answer could pass both under EX's
    # relaxed comparison. hedged: the answer is correct for its meaning and also passes the
    # other meaning's reference. EX keeps such an answer as correct. Both are None for a
    # question that is not ambiguous and when the other meaning is not in the run, and hedged
    # is None for an answer that is not correct.
    hedgeable: bool | None = None
    hedged: bool | None = None
    # Whether the answer's SQL passes the other meaning's reference under EX:
    # set for every SQL answer to one meaning of an ambiguous question whose other meaning is
    # in the run, correct or not, so that a wrong answer that took the other reading can be
    # told apart from a wrong query. A comparison without a result counts as not passing.
    # hedged equals it for a correct answer. None without SQL, for a question that is not
    # ambiguous and when the other meaning is not in the run.
    matches_other_meaning: bool | None = None
    # Why EX gave its verdict: "match", "mismatch", "error" (the predicted SQL
    # fails to run and did not time out), "timeout" (it ran out of time on both executions)
    # or "no_result" (no result for another reason, such as the column search's work
    # limit). See db_datasets.db_dataset.ComparisonStatus. solved is True exactly for
    # "match". None when EX compared nothing: no predicted SQL, or no reference SQL.
    ex_status: str | None = None
    # The elapsed seconds of the predicted query's execution that counted for ex_status, the
    # second one after a timeout. None with a None ex_status.
    ex_seconds: float | None = None

    # How the system obtained its category answer, as the system reports it. Our adapter
    # gives agents.system_llm.get_answer_record, as for response_record. The
    # copied label is predicted_category. A question that the system declined to classify,
    # such as a refused one, has no predicted category, and this record shows why. Any other
    # failed copy stops the run. None for systems that do not classify or report it.
    classification_record: dict[str, Any] | None = None

    def is_finished(self) -> bool:
        """Whether the conversation has ended: with SQL, with feedback, or with a failed turn that kept no action."""
        if self.predicted_sql is not None or self.predicted_feedback is not None:
            return True
        if not self.interactions:
            return False
        last = self.interactions[-1].system_response
        return last.system_question is None and last.system_sql is None and last.system_feedback is None

    def to_dict(self) -> dict:
        return generic_to_dict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        q = question_from_dict(d["question"])
        interactions = [Interaction.from_dict(i) for i in d["interactions"]]
        pred_cat_dict = d["predicted_category"]
        predicted_category = (
            get_category_by_name_and_subname(pred_cat_dict["name"], pred_cat_dict.get("subname"))
            if pred_cat_dict else None
        )
        return cls(
            question=q,
            category_use=CategoryUse(d["category_use"]),
            interactions=interactions,
            predicted_category=predicted_category,
            predicted_sql=d["predicted_sql"],
            predicted_feedback=d["predicted_feedback"],
            recognition=d["recognition"],
            classification=d["classification"],
            explained=d["explained"],
            solved=d["solved"],
            hedgeable=d["hedgeable"],
            hedged=d["hedged"],
            matches_other_meaning=d["matches_other_meaning"],
            ex_status=d["ex_status"],
            ex_seconds=d["ex_seconds"],
            classification_record=d["classification_record"],
        )

def category_shown(conversation: Conversation) -> Category | None:
    """The category that a conversation's use shows the system.

    Ground Truth shows the question's category, Predicted the system's own prediction, and
    the uses of USES_WITHOUT_CATEGORY none.
    """
    if conversation.category_use in USES_WITHOUT_CATEGORY:
        return None
    if conversation.category_use == CategoryUse.PREDICTED:
        return conversation.predicted_category
    return conversation.question.category


@dataclass
class Results:
    agent_name: str
    user_name: str
    dataset_name: str
    conversations: list[Conversation]
    # Configuration and environment of the run that produced this file.
    # None in checkpoints.
    run_metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return generic_to_dict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Results":
        conversations = [Conversation.from_dict(c) for c in d["conversations"]]
        return cls(
            dataset_name=d["dataset_name"],
            user_name=d["user_name"],
            agent_name=d["agent_name"],
            conversations=conversations,
            run_metadata=d["run_metadata"],
        )
