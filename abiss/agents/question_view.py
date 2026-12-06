"""What a tested system may see of a question and its conversation: the gold-free view.

The benchmark's Question and Conversation objects hold the answers: the reference SQL, the
category, the hidden knowledge, the ambiguity group, the question id (whose shared prefix
marks the two meanings of an ambiguous question), the difficulty measured from the SQL, the
council's relevance label of each clarification and the scores. Every tested system, the
built-in SystemLLM and a plug-in system (--system_class, see agents/plugin.py) alike, gets
these views instead, which hold only what a system may know:

- the question: its database, its text and its evidence;
- the conversation: the question, the category use of the conversation, and the completed
  turns, each with the system's own action and the simulated user's reply.

The category that a mode gives the system, the gold category in Ground Truth mode or the
system's own prediction in Predicted mode, still arrives as get_system_response's
categories_to_use, and the taxonomy as the system's categories, exactly as for the built-in
SystemLLM. The views are fresh copies, so a system cannot change the benchmark's state
through them. SystemLLM's prompt builders are annotated with Question and Conversation, but
they read only fields that the views also have, so they build the same prompts from a view
as from the full objects, which tests/test_plugin_systems.py checks.
"""
from dataclasses import dataclass

from dataset_dataclasses.benchmark import CategoryUse, Conversation, SystemResponse
from dataset_dataclasses.question import Question


@dataclass(frozen=True)
class QuestionView:
    """A question as a tested system sees it: the database it is asked on, its text and its evidence."""
    db_id: str
    question: str
    evidence: str | None


@dataclass(frozen=True)
class TurnView:
    """One completed turn: the system's action (a SystemResponse with only its action fields) and the user's reply."""
    system_response: SystemResponse
    user_response: str | None


@dataclass(frozen=True)
class ConversationView:
    """A conversation as a tested system sees it: the question, the category use and the completed turns."""
    question: QuestionView
    category_use: CategoryUse
    interactions: tuple[TurnView, ...]


def question_view(question: Question) -> QuestionView:
    """Return the gold-free view of a question."""
    return QuestionView(db_id=question.db_id, question=question.question, evidence=question.evidence)


def conversation_view(conversation: Conversation) -> ConversationView:
    """Return the gold-free view of a conversation.

    Each turn keeps the system's action as the benchmark kept it after its checks, and the
    user's reply. The relevance label and the records of each turn stay out.
    """
    turns = tuple(
        TurnView(system_response=SystemResponse(system_question=turn.system_response.system_question,
                                                system_sql=turn.system_response.system_sql,
                                                system_feedback=turn.system_response.system_feedback),
                 user_response=turn.user_response)
        for turn in conversation.interactions
    )
    return ConversationView(question=question_view(conversation.question), category_use=conversation.category_use,
                            interactions=turns)
