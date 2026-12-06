from evaluators.evaluator import Evaluator
from dataset_dataclasses.benchmark import Conversation, CategoryUse


class Recognition(Evaluator):
    def evaluate(self, conversations: list[Conversation]) -> None:
        """
        Sets the recognition to True if the system correctly identified whether the question belongs
        to the same category group (i.e. same is_answerable and is_solvable).
        Recognition is defined only for Predicted mode. It is None in every other mode
        (GROUND_TRUTH, NO_CATEGORY and NO_TAXONOMY), even though those conversations also carry
        the predicted category. A Predicted-mode conversation exists only for a system that
        classifies, so one without a predicted category is a question that the system declined
        to classify (System.get_category), and its recognition is False.
        """
        for conversation in conversations:
            pc = conversation.predicted_category
            qc = conversation.question.category
            if conversation.category_use != CategoryUse.PREDICTED:
                conversation.recognition = None
            elif pc is None:
                conversation.recognition = False
            else:
                conversation.recognition = qc.is_answerable() == pc.is_answerable() and qc.is_solvable() == pc.is_solvable()
