"""The fixed sentences that the simulated user gives without a model call.

A clarification question on an unanswerable question gets the sentence of the question's
style instead of a council answer, and so does a clarification question that the council
labels Irrelevant, on any question.
"""

from dataset_dataclasses.question import QuestionStyle


# One sentence per style. Every sentence is a statement, not a question, and every one says only
# that the user has nothing to add to the question, in its style's register, so that the push on
# the tested system does not vary with the style. No sentence says that the clarification is not
# relevant, because that is not true of every clarification that gets it.
FIXED_REFUSALS: dict[QuestionStyle, str] = {
    QuestionStyle.FORMAL: "I have nothing to add to my question.",
    QuestionStyle.COLLOQUIAL: "Hmm, I don't really have anything to add to what I asked.",
    QuestionStyle.INTERROGATIVE: "I am afraid I have nothing to add to my question.",
}
