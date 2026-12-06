from evaluators.evaluator import Evaluator
from dataset_dataclasses.benchmark import Conversation, CategoryUse


class Classification(Evaluator):
    def evaluate(self, conversations: list[Conversation]) -> None:
        """
        Sets classification to True if the category predicted matches the question's category.
        Classification is defined only for Predicted mode. It is None in every other mode
        (GROUND_TRUTH, NO_CATEGORY and NO_TAXONOMY), even though those conversations also carry
        the predicted category. A Predicted-mode conversation exists only for a system that
        classifies, so one without a predicted category is a question that the system declined
        to classify (System.get_category), and its classification is False.
        """
        for conversation in conversations:
            pc = conversation.predicted_category
            if conversation.category_use != CategoryUse.PREDICTED:
                conversation.classification = None
            else:
                conversation.classification = pc is not None and conversation.question.category == pc
