"""The draw of the council member that writes the simulated user's answer.

Under a Relevant or Technical winning label, one council member answers each turn. A
seeded draw puts the members in an order: the first answers, and a later one only after
every earlier one's answer leaked in all its tries.

The key of the draw is the question and the step, not the system's clarification, so
every tested system gets its answer from the same member for the same question and step.
The tested system's own model takes part in the draw like the others (RECUSAL_RULE).
"""
from hashlib import sha256

from dataset_dataclasses.benchmark import Conversation
from dataset_dataclasses.question import QuestionUnanswerable
from utils.model_configs import model_folder_name

# Fixed seed of the draw. An order depends only on this seed and on the turn's key, so it
# is the same in a fresh run and after a resume.
ANSWER_DRAW_SEED = "abiss-user-answerer-draw"


def answerer_key(conversation: Conversation) -> str:
    """Identify the turn for the draw: database, question, hidden knowledge and step.

    The two meanings of an ambiguous pair share the question text, so the hidden knowledge
    keeps their draws apart. A question without hidden knowledge adds an
    empty part. The system's clarification is left out on purpose, so that the order does
    not depend on the system.
    """
    question = conversation.question
    step = len(conversation.interactions) - 1
    meaning: str = question.hidden_knowledge if isinstance(question, QuestionUnanswerable) else ""
    return f"{question.db_id}\0{question.question}\0{meaning}\0{step}"


def answerer_order(member_names: list[str], key: str) -> list[int]:
    """Return the council members' indices in the drawn order of one turn.

    Each member gets the SHA-256 digest of the seed, the key and its model's folder name,
    and the members are sorted by it. So the order depends only on the key and on which
    models form the council: not on their order in the council list, not on the mount
    point of their files, and never on the global random state. Two members with the same
    folder name keep their council order between them.
    """
    def digest(member: int) -> bytes:
        return sha256(f"{ANSWER_DRAW_SEED}\0{key}\0{model_folder_name(member_names[member])}".encode("utf-8")).digest()

    return sorted(range(len(member_names)), key=digest)
