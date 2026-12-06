from abc import ABC, abstractmethod
from agents.question_view import ConversationView, QuestionView
from dataset_dataclasses.benchmark import SystemResponse
from categories.category import Category


class System(ABC):
    """A tested system: it classifies questions and answers each turn of a conversation.

    The benchmark builds one instance per --system_models entry. SystemLLM, the paper's
    system, takes the keyword arguments agent_name, model, db, categories and max_steps, and a
    plug-in class (--system_class, see docs/guides/ADD_SYSTEM.md) takes the same. A class that
    brings its own model sets the class attribute uses_model = False, and then it gets model=None.

    Every system sees each question and conversation only through the gold-free views of
    agents/question_view.py. The benchmark clears last_classification_records and
    last_response_records before each call, so a system that keeps records sets them on every
    call, with one record per input in the order of the inputs. It copies every response before
    it writes the response's checks and record onto it, and it refuses a prediction that is neither
    a Category of self.categories nor None. It checks that each response holds exactly one action, and a
    response that does not becomes a failed turn (benchmarks/response_check.py).
    """

    # Whether the benchmark builds a model for the system; a class that brings its own sets False
    uses_model: bool = True

    def __init__(self, agent_name: str, categories: list[Category], max_steps: int) -> None:
        super().__init__()
        self.agent_name = agent_name
        self.categories = categories
        self.max_steps = max_steps
        # Per-item records of the last get_category and get_system_response calls, in the
        # order of their inputs, so that the benchmark can store them in the result files
        # A system that keeps no records leaves them empty.
        self.last_classification_records: list[dict] = []
        self.last_response_records: list[dict] = []

    def get_category(self, questions: list[QuestionView]) -> list[Category | None] | None:
        """
        Classify each question into a category.
        Returns None if this system does not support classification,
        in which case only the modes that need no predicted category
        (NO_CATEGORY and NO_TAXONOMY) will be used. An entry is None for a
        question that the system declines to classify, such as one that its
        provider refused: that classification counts as wrong, the question's
        Predicted-mode conversation ends at once with a failed turn, and its
        other modes run as usual.
        """
        return None

    @abstractmethod
    def get_system_response(
        self,
        conversations: list[ConversationView],
        categories_to_use: list[Category | None],
        current_steps: list[int]
    ) -> list[SystemResponse]:
        """Return one response per conversation, in the order of the conversations.

        Each response must hold exactly one action: a clarification question, SQL or
        feedback, and a question only while current_step < max_steps. The benchmark checks
        every response, and a response without exactly one valid action is a failed turn
        that ends the conversation without an answer (see benchmarks/response_check.py).
        """
