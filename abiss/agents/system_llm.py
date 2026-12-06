"""A tested system backed by one of our model adapters.

Each call answers in two steps: a free answer with the model's own sampling, then a
greedy copy into the call's JSON format. A stated answer that already fits the format is
used as it is, and no copy runs for it. The tested systems get one try: no request is
retried, unlike the council's calls. The records of each call keep the
model's free answer next to its copy.
"""
from dataclasses import asdict
from typing import cast

from pydantic import BaseModel

from agents.system import System
from agents.question_view import ConversationView, QuestionView
from dataset_dataclasses.benchmark import SystemResponse
from categories.category import Category
from models.model import ConstrainedAnswer, Model
from db_datasets.db_dataset import DBDataset
from agents.prompts.system_category_prompt import (
    category_label,
    get_category_classification_prompt,
    get_category_classification_response_model,
    get_category_result,
)
from agents.prompts.system_response_prompt import (
    SystemAction,
    SystemFinalAction,
    get_system_response_prompt,
    get_system_response_result,
)


def get_answer_record(answer: ConstrainedAnswer) -> dict:
    """Return how one answer of the two-step call was obtained, for the result files.

    Keys: status ("stated", "copied" or "copy_failed", see models.model.CopyStatus),
    forced_closure (the free output ended inside its reasoning, which was closed before the
    copy), free_answer (what the model stated after its reasoning in the free step, or
    None after a forced closure), tokens (the answer's models.model.TokenCounts as a
    dict, or None from an adapter that does not count them) and trace_id (the id of
    the answer's line in the run's trace log, which keeps its whole free output and its
    copy text, also of a failed copy, or None when the run wrote no trace log) and
    finish_reason (how the free step ended as the engine reports it, "stop" or "length" for
    example, or None from an adapter that cannot report it). The answer
    itself, stated or copied, is kept as the system's response or as the conversation's
    predicted category.
    """
    return {
        "status": answer.status,
        "forced_closure": answer.forced_closure,
        "free_answer": answer.free_answer,
        "tokens": asdict(answer.tokens) if answer.tokens is not None else None,
        "trace_id": answer.trace_id,
        "finish_reason": answer.finish_reason,
    }


class SystemLLM(System):
    """The paper's tested system: one model answers with the paper's prompts.

    do_interaction.py builds one per --system_models entry unless --system_class names a plug-in class. get_category
    asks the model for one category of the system's taxonomy per question, and get_system_response asks it for one
    action per conversation (a clarification question, SQL or feedback); each request has one try.
    last_classification_records and last_response_records keep how each answer was obtained (get_answer_record).
    """

    def __init__(self, agent_name: str, model: Model, db: DBDataset, categories: list[Category], max_steps: int) -> None:
        super().__init__(agent_name, categories, max_steps)
        self.model: Model = model
        self.db: DBDataset = db
        # The copy can only give one of these labels
        self.category_response_model = get_category_classification_response_model(categories)
        self.categories_by_label: dict[str, Category] = {category_label(category): category for category in categories}

    def get_category(self, questions: list[QuestionView]) -> list[Category | None]:
        """Classify each question with the system's model.

        The copy into the format can only give one of the category labels, so each answer
        maps to exactly one category. A question whose answer the model refused (finish_reason
        "refusal", which the openai and anthropic backends report) gets None: the system declined
        it, and the benchmark scores it as System.get_category says. The per-question records of
        get_answer_record are kept in last_classification_records, which the benchmark stores
        in each conversation next to its predicted category.

        Raises:
            ValueError: If a question gets no category for another reason, because its copy
                failed. The run stops, and no default category is ever substituted. The
                message lists the index, status and free answer of each such question. A
                request that does not fit the context raises a ValueError in the adapter
                before this check.
        """
        prompts = [get_category_classification_prompt(self.db, question, self.categories, self.category_response_model)
                   for question in questions]

        # keep_alive loads the model and closes it afterwards, also when the generation raises
        with self.model.log_tag("system_classification"), self.model.keep_alive():
            answers = self.model.answer_batch(
                prompts,
                [self.category_response_model] * len(prompts)
            )

        # The copied label and its category repeat the conversation's predicted category, and a
        # refusal has none, so the record keeps only how the answer was obtained
        self.last_classification_records = [get_answer_record(answer) for answer in answers]
        refused = [answer.response is None and answer.finish_reason == "refusal" for answer in answers]
        failed_indices = [i for i, answer in enumerate(answers) if answer.response is None and not refused[i]]
        if failed_indices:
            # No checkpoint holds these records yet, so the message keeps them
            # The trace id points to the answer's line in the trace log, with its whole copy
            failed = [{"index": i, "status": answers[i].status, "free_answer": answers[i].free_answer,
                       "trace_id": answers[i].trace_id}
                      for i in failed_indices]
            raise ValueError(f"System '{self.agent_name}' gave no category for {len(failed_indices)} of "
                             f"{len(answers)} questions: {failed}")

        return [None if is_refused else self.categories_by_label[get_category_result(cast(BaseModel, answer.response))]
                for answer, is_refused in zip(answers, refused)]

    def get_system_response(
        self,
        conversations: list[ConversationView],
        categories_to_use: list[Category | None],
        current_steps: list[int]
    ) -> list[SystemResponse]:
        """Answer each conversation with one action: a question, SQL or feedback.

        The copy of each answer can hold exactly one action, and a question only before the
        final turn. A failed copy gives an empty response, which the benchmark
        logs as a failed turn. The records of get_answer_record are kept in
        last_response_records, in the order of the conversations.
        """
        prompts_and_constraints = [
            get_system_response_prompt(self.db, conv, category, current_step, self.max_steps,
                                       categories=self.categories)
            for conv, category, current_step in zip(conversations, categories_to_use, current_steps)
        ]
        prompts = [prompt for prompt, _ in prompts_and_constraints]
        constraints: list[type[BaseModel]] = [constraint for _, constraint in prompts_and_constraints]

        with self.model.log_tag("system_response"), self.model.keep_alive():
            answers = self.model.answer_batch(prompts, constraints)

        results: list[SystemResponse] = []
        for answer in answers:
            if answer.response is None:
                results.append(SystemResponse())
            else:
                assert isinstance(answer.response, (SystemAction, SystemFinalAction))
                results.append(get_system_response_result(answer.response))
        self.last_response_records = [get_answer_record(answer) for answer in answers]
        return results
