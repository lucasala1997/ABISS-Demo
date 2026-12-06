from abc import ABC, abstractmethod
from dataset_dataclasses.benchmark import Conversation
from typing import Any


class Evaluator(ABC):
    """A metric of the benchmark.

    evaluate() scores the conversations in place: it sets the metric's fields on each
    conversation, which the result file stores and the analysis reads. The benchmark ignores
    its return value. The Feedback evaluator is the exception: the benchmark calls its
    evaluate_systems() instead, which also returns the graders' votes for the council-tracking
    file. The Benchmark constructor takes the list of evaluators (benchmarks/benchmark.py), and
    without one it uses the paper's four. do_interaction.py passes none, so a new metric also
    needs that list in the entry point (docs/guides/EXTEND_PIPELINE.md, "A new evaluator").
    """

    @abstractmethod
    def evaluate(self, conversations: list[Conversation]) -> Any:
        """Set this metric's fields on each conversation."""
        pass
