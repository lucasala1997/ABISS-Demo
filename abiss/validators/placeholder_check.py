"""Rejection of generated texts that only copy the output template.

The generation prompt shows each output field as "<description>", and a model may
return such a copy ("<A natural language question...>", "<...>" or "...") as its
text, which a council judge may accept. The check looks at the whole text only: real
BIRD questions contain tags such as "<bayesian>" inside a sentence. The stage
PlaceholderCheck applies the rule to every generated question before Stage 1.
"""
import logging
import re
from validators.validator import Validator
from dataset_dataclasses.council_tracking import EVENT_PLACEHOLDER, StageEvent, StageResult
from dataset_dataclasses.question import Question, QuestionUnanswerable

logger = logging.getLogger(__name__)

# Only dots, ellipsis characters and spaces (this includes the empty text). An empty
# required text is a model error that the writer samples again, so it never
# reaches this check. The empty case stays as a safety net.
_ONLY_ELLIPSIS = re.compile(r"^[.…\s]*$")
# One angle-bracketed phrase and nothing else, e.g. "<...>" or "<A natural language question...>"
_ONLY_BRACKETED = re.compile(r"^<[^<>]*>$")
# A trailing ellipsis, as in a copy of a field description that was cut off
_TRAILING_ELLIPSIS = re.compile(r"(?:\.{3}|…)$")


def _normalize(text: str) -> str:
    """Strip surrounding spaces and quotes, and fold case and inner whitespace."""
    text = text.strip().strip("\"'").strip()
    return re.sub(r"\s+", " ", text).casefold()


def is_placeholder_text(text: str | None, field_descriptions: list[str]) -> bool:
    """Return True when the whole text is a template placeholder.

    A placeholder is an empty text or only an ellipsis, only one angle-bracketed phrase,
    or a copy of a field description from the output template, whole or cut off with
    an ellipsis. A text that merely contains such a fragment is not a placeholder.
    """
    if text is None:
        return False
    stripped = text.strip().strip("\"'").strip()
    if _ONLY_ELLIPSIS.match(stripped) or _ONLY_BRACKETED.match(stripped):
        return True
    normalized = _normalize(stripped)
    descriptions = [_normalize(d) for d in field_descriptions]
    if normalized in descriptions:
        return True
    if _TRAILING_ELLIPSIS.search(normalized):
        stem = _TRAILING_ELLIPSIS.sub("", normalized).strip()
        return bool(stem) and any(d.startswith(stem) for d in descriptions)
    return False


def _field_descriptions(question: Question) -> list[str]:
    """Return the descriptions of the output fields that the generator saw for this question's category."""
    output_model = question.category.get_output()
    return [f.description for f in output_model.model_fields.values() if f.description]


def placeholder_problems(question: Question) -> list[str]:
    """Return one problem for each field of the question that is a template placeholder.

    The fields are the question text and, for an unanswerable question, its hidden knowledge,
    which an unsolvable category uses for its feedback. Each problem names the field and
    quotes its text.
    """
    descriptions = _field_descriptions(question)
    fields: dict[str, str | None] = {"question": question.question}
    if isinstance(question, QuestionUnanswerable):
        knowledge_field = "hidden_knowledge" if question.category.is_solvable() else "feedback"
        fields[knowledge_field] = question.hidden_knowledge
    return [f"{field_name}: {text!r}" for field_name, text in fields.items() if is_placeholder_text(text, descriptions)]


class PlaceholderCheck(Validator):
    """Removes every question that has a template placeholder, before Stage 1, and records each
    placeholder as an event."""

    stage_name = "placeholder_check"

    def validate(self, questions: list[Question]) -> StageResult:
        valids: list[bool] = []
        events: list[StageEvent] = []
        for question in questions:
            problems = placeholder_problems(question)
            valids.append(not problems)
            for problem in problems:
                logger.warning("[PlaceholderCheck] %s: removing question with %s (db_id=%s, category=%s)",
                               EVENT_PLACEHOLDER, problem, question.db_id, question.category.get_label())
                events.append(StageEvent.for_question(EVENT_PLACEHOLDER, question, detail=problem))
        return StageResult(
            stage_name=self.stage_name,
            validities=valids,
            events=events,
        )
