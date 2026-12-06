"""An example plug-in system for do_interaction.py --system_class (see docs/guides/ADD_SYSTEM.md).

SingleTurnSystem answers every question on its first turn, with SQL or with feedback, and
never asks a clarification question. It is a baseline of what a system loses on ambiguous
questions when it never asks. It shows the parts of a plug-in class:

- the constructor with the keyword arguments that the benchmark passes;
- get_system_response over the gold-free views of agents/question_view.py, with the
  category that the conversation's category use gives (or None);
- the system's model, built by the benchmark with the run's backend, budget and sampling
  values, and the per-item records that the result files keep.

It does not classify questions (get_category returns None), so the benchmark runs it only
in the no_category and no_taxonomy category uses. Run it with, for example,

    python do_interaction.py --config configs/paper/benchmark_bird.toml --machine my_machine.toml \
        --system_class examples/single_turn_system.py:SingleTurnSystem \
        --system_models /models/Qwen2.5-7B-Instruct --question_path <questions.json> --output_paths <result.json>

Its prompt is this example's own, not one of the paper's prompts.
"""
from agents.prompts.system_response_prompt import SystemFinalAction, get_system_response_result
from agents.question_view import ConversationView
from agents.system import System
from agents.system_llm import get_answer_record
from categories.category import Category
from dataset_dataclasses.benchmark import CategoryUse, SystemResponse
from db_datasets.db_dataset import DBDataset
from models.model import Model


class SingleTurnSystem(System):
    """Writes SQL, or feedback for a question that the database cannot answer, on the first turn."""

    # The benchmark builds a model for each --system_models entry. A system without a model of
    # ours, such as one that calls its own service, sets this to False and gets model=None.
    uses_model = True

    def __init__(self, agent_name: str, model: Model, db: DBDataset, categories: list[Category],
                 max_steps: int) -> None:
        super().__init__(agent_name, categories, max_steps)
        self.model = model
        self.db = db

    def _prompt(self, conversation: ConversationView, category: Category | None) -> str:
        question = conversation.question
        prompt = ("Answer the user's question about the SQLite database below. Write one SQLite query that "
                  "answers it, or, if the database cannot answer it, explain what is missing.\n\n")
        prompt += "## Database Schema\n" + self.db.get_schema_prompt(question.db_id, rows=5) + "\n\n"
        # The category that the category use gives: the gold one or the system's own prediction
        if category is not None and conversation.category_use != CategoryUse.NO_TAXONOMY:
            prompt += f"## Diagnosed Category\n{category.get_label()}: {category.get_definition()}\n\n"
        prompt += f"## Question\n{question.question}\n"
        if question.evidence:
            prompt += f"Evidence: {question.evidence}\n"
        prompt += ('\nEnd your answer with a JSON object: {"system_sql": "<query or null>", '
                   '"system_feedback": "<explanation or null>"}, with exactly one of the two filled.\n')
        return prompt

    def get_system_response(self, conversations: list[ConversationView],
                            categories_to_use: list[Category | None], current_steps: list[int]) -> list[SystemResponse]:
        prompts = [self._prompt(conversation, category) for conversation, category in zip(conversations, categories_to_use)]
        # keep_alive loads the model and closes it afterwards, also when generation raises
        with self.model.log_tag("system_response"), self.model.keep_alive():
            # The final-turn format allows SQL or feedback, never a question
            answers = self.model.answer_batch(prompts, [SystemFinalAction] * len(prompts))
        # How each answer was obtained (stated, copied or failed), kept in the result file
        self.last_response_records = [get_answer_record(answer) for answer in answers]
        # A failed answer is an empty response, which the benchmark counts as a failed turn
        return [get_system_response_result(answer.response) if answer.response is not None else SystemResponse()
                for answer in answers]
