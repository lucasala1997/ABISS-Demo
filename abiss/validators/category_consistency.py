"""Stage 9: each ambiguous or unsolvable question must be preferred to every competing category of its type."""
import logging
from utils.prompt_utils import SCHEMA_ROWS
import random
from collections import defaultdict
from typing import NamedTuple
from db_datasets.db_dataset import DBDataset
from validators.ambiguity_groups import judgment_units
from validators.validator import Validator, counted_votes, mark_writer
from dataset_dataclasses.council_tracking import StageResult, QuestionVotes, ModelVote
from validators.council import ask_model
from dataset_dataclasses.question import Question, QuestionDifficulty, QuestionStyle, QuestionUnanswerable
from models.model import Model
from categories.category import Category
from validators.prompts.category_consistency_prompt import get_category_consistency_prompt, CategoryConsistencyResponse, get_category_consistency_result
from models.parallel import map_models

logger = logging.getLogger(__name__)


class QuestionShape(NamedTuple):
    """Which parts a question record carries, and whether it is one meaning of a pair."""
    evidence: bool
    hidden_knowledge: bool
    reference_sql: bool
    pair: bool


def question_shape(question: Question) -> QuestionShape:
    """Read a question's shape from its record alone, so that it holds for any taxonomy.

    Stage 9 compares a question only with a competitor whose questions take the same shape:
    a category whose questions never look like this one cannot describe it better. In the
    ABISS taxonomy the shape separates the macro types (an ambiguous meaning is one of a pair
    with a reference, an unanswerable question is single without one) and Conflicting
    Knowledge, the only ambiguous category whose questions carry evidence.
    """
    return QuestionShape(
        evidence=bool(question.evidence),
        hidden_knowledge=bool(getattr(question, "hidden_knowledge", None)),
        reference_sql=bool(question.sql),
        pair=getattr(question, "ambiguity_group_id", None) is not None,
    )


def category_shapes(category: Category) -> set[QuestionShape] | None:
    """The shapes of the questions that a category's own get_question builds, or None if it cannot build them.

    A category without questions in Stage 9's input takes these shapes, so that a run that
    generates only some categories (--categories) compares as a full run does. Every field
    of the category's output gets a placeholder text. The
    questions carry a reference SQL when the category is solvable, because Phase 2 adds it,
    and they are one meaning of a pair when get_question builds more than one.
    """
    output = category.get_output()
    try:
        placeholder = output.model_construct(**{name: "x" for name in output.model_fields})
        built = category.get_question("db", placeholder, QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE)
    except Exception:  # a category that cannot build from placeholders is compared without the shape check
        return None
    return {QuestionShape(evidence=bool(question.evidence),
                          hidden_knowledge=bool(getattr(question, "hidden_knowledge", None)),
                          reference_sql=category.is_solvable(), pair=len(built) > 1) for question in built}


def competitor_shapes(questions: list[Question], categories: list[Category]) -> dict[Category, set[QuestionShape]]:
    """The shapes that each category's questions take in this input, which decide the comparisons of Stage 9.

    A category with questions in the input takes the shapes of those questions. A competitor of
    categories without questions in the input takes the shapes of the questions that its own
    get_question builds (category_shapes), as in a full run, unless it cannot build them.
    """
    shapes_of: dict[Category, set[QuestionShape]] = defaultdict(set)
    for question in questions:
        shapes_of[question.category].add(question_shape(question))
    for category in categories:
        if category not in shapes_of and not category.is_answerable():
            declared = category_shapes(category)
            if declared:
                shapes_of[category] = declared
    return shapes_of


def own_category_shown_first(unit: list[Question], competitor: Category) -> bool:
    """Draw whether one comparison shows the question's own category as Category A.

    unit is one question, or the two meanings of an ambiguous question, which are
    compared together. The draw is seeded with the comparison's content:
    the database, the question, the hidden knowledge of each meaning and the labels
    of the two categories, joined by a null character, as the evidence order of Answerable
    With Evidence is. Python turns a string seed into a number through SHA-512, so
    the draw is the same on every machine, in every process and after a resume, and the
    global random state is never touched. The competitor's label gives every comparison of
    one question its own draw.
    """
    question = unit[0]
    hidden_knowledge: list[str] = [(member.hidden_knowledge or "") if isinstance(member, QuestionUnanswerable) else ""
                                   for member in unit]
    key: str = "\0".join([question.db_id, question.question, *hidden_knowledge,
                          question.category.get_label(), competitor.get_label()])
    return random.Random(key).random() < 0.5


def own_category_wins(votes: list[ModelVote]) -> bool:
    """The rule for one comparison: the own category (vote 0) wins a strict majority of the votes given, so a tie loses."""
    main_votes: int = sum(1 for vote in votes if vote.vote == 0)
    return main_votes > len(votes) - main_votes


class CategoryConsistency(Validator):
    """Stage 9: each ambiguous or unsolvable question must be preferred to every competing category of its type.

    For each competitor, the council chooses between the question's category and the
    competitor. A competitor counts only if it has the question's type (ambiguous or
    unanswerable) and its questions in this input take the question's shape: the same parts
    of the record (evidence, hidden knowledge, reference SQL) and the same pairing
    (question_shape). A category whose questions never look like this one cannot describe
    it better: an evidence-free question, for example, does not belong to Conflicting
    Knowledge, whose questions always carry evidence. The shapes come from the questions,
    so the rule holds for any taxonomy. A competitor without questions in the input takes
    the shapes that its own get_question builds (category_shapes), so a run of some
    categories compares as a full run does; one that cannot build them is compared without
    the shape check.
    The two categories appear as Category A and Category B in an order drawn
    from the comparison's content (see own_category_shown_first), because a judge may
    favour the option shown first, and each vote is mapped back to the question's
    own category. A model's answer for the competitor is asked once more with the two
    categories swapped, and it counts only if it repeats; otherwise the vote goes to the
    own category. This gives the decisions of asking
    every comparison in both orders and counting a preference only when it holds in both,
    for a few percent more calls, and confirmed_competitor records the second answer.
    The question's category must win the majority of the votes; a tie loses.
    Every model votes on every comparison, because a model without a valid
    answer after MAX_TRIES tries stops the run. The record keeps every model's vote on
    every comparison, also after the comparison that removed the question.
    Each vote names its model as every other record does, so that the folder-name rule
    (generators.generator.model_tag) applies, the competing category in competitor, and the shown order in
    own_category_first.

    The two meanings of an ambiguous question are compared together, in one prompt
    per competitor that shows both readings, because the category belongs
    to the question, which both meanings share. Both meanings keep or lose
    the question together, and each gets its own record with the pair's votes.

    The writer rule: the question's writer still votes on every comparison, and
    its vote is recorded with wrote_question, but the majority counts only the other
    models. With a council of three that writes its own questions, the own category must
    then win both other votes against every competitor.
    """

    stage_name = "category_consistency"

    def __init__(self, db: DBDataset, models: list[Model], categories: list[Category],
                 schema_rows: int = SCHEMA_ROWS) -> None:
        self.db: DBDataset = db
        # Sample rows per table in this stage's schema prompts
        self.schema_rows: int = schema_rows
        self.models: list[Model] = models
        self.categories: list[Category] = categories

    # Each unit's comparisons are judged on their own prompts, but WHICH competitors a unit is compared with
    # depends on the shapes that the other questions of the input take (competitor_shapes), so same_results_on
    # compares those shapes
    independent_questions = True

    def same_results_on(self, checked: list[Question], subset: list[Question]) -> bool:
        """Whether the result on checked, restricted to subset, is the result on subset.

        It is when every competitor takes the same shapes in both inputs, because then every unit of
        subset is compared with the same competitors, in the same prompts, in both. A question removed
        by an earlier stage can take the last question of its category away, and with it a shape, and
        then the stage runs again on subset.
        """
        def relevant(questions: list[Question]) -> dict[Category, frozenset[QuestionShape]]:
            shapes = competitor_shapes(questions, self.categories)
            return {category: frozenset(shapes[category]) for category in self.categories if category in shapes}
        return relevant(checked) == relevant(subset)

    def validate(self, questions: list[Question]) -> StageResult:
        units: list[list[int]] = judgment_units(questions)
        # Build prompts for all comparisons, each with its drawn order
        prompts: list[str] = []
        prompt_metadata: list[tuple[int, int]] = []  # (unit_idx, other_cat_idx)
        own_first_of: dict[tuple[int, int], bool] = {}  # (unit_idx, other_cat_idx) -> own category shown as A
        # Each prompt's question unit and the categories it shows as A and B, for its swapped copy
        shown: list[tuple[list[Question], Category, Category]] = []
        # The shapes that each category's questions take in this input. A competitor whose
        # questions all take another shape is skipped. A competitor without questions in the
        # input takes the shapes of the questions that its own get_question builds, as in a
        # full run.
        shapes_of: dict[Category, set[QuestionShape]] = competitor_shapes(questions, self.categories)
        for category, shapes in shapes_of.items():
            logger.info("[CategoryConsistency] %s: questions take the shape(s) %s", category.get_label(),
                        sorted(tuple(shape) for shape in shapes))
        skipped: dict[tuple[str, str], int] = defaultdict(int)

        for u_idx, unit_indices in enumerate(units):
            unit = [questions[i] for i in unit_indices]
            main_cat = unit[0].category
            for cat_idx, other_cat in enumerate(self.categories):
                if other_cat == main_cat:
                    continue
                # Only compare against categories of the same type:
                # - ambiguous (is_solvable=True)
                # - unanswerable (is_solvable=False)
                # Answerable questions are excluded upstream (generator.py).
                if other_cat.is_answerable() or main_cat.is_solvable() != other_cat.is_solvable():
                    continue
                # Same shape: a competitor whose questions never take this question's shape
                if other_cat in shapes_of and question_shape(unit[0]) not in shapes_of[other_cat]:
                    skipped[(main_cat.get_label(), other_cat.get_label())] += 1
                    continue

                # The order changes only which category the template shows first
                own_first = own_category_shown_first(unit, other_cat)
                category_a, category_b = (main_cat, other_cat) if own_first else (other_cat, main_cat)
                prompts.append(get_category_consistency_prompt(self.db, category_a, category_b, unit, self.schema_rows))
                shown.append((unit, category_a, category_b))
                prompt_metadata.append((u_idx, cat_idx))
                own_first_of[(u_idx, cat_idx)] = own_first

        for (own_label, other_label), count in sorted(skipped.items()):
            logger.info("[CategoryConsistency] %d %s questions not compared with %s: its questions take another shape",
                        count, own_label, other_label)

        # Each model answers every comparison once, mapped back to the own category (0 = it won,
        # 1 = the competitor won). A model's answer for the competitor is asked once more with
        # the two categories swapped, and it counts only if it repeats, so that a preference for
        # the category shown first cannot remove a question on its own. A
        # first answer for the own category is not asked again, because it already shows that the
        # model does not prefer the competitor in both orders. With sleep mode the second batch only
        # wakes the model's engine.
        own_first_per_prompt: list[bool] = [own_first_of[key] for key in prompt_metadata]
        votes_per_prompt: list[list[ModelVote]] = [[] for _ in prompts]
        def model_votes(model: Model) -> list[ModelVote]:
            first = ask_model(model, prompts, CategoryConsistencyResponse, get_category_consistency_result,
                              stage="category_consistency")
            mapped: list[ModelVote] = [
                ModelVote(model_name=vote.model_name, vote=0 if (vote.vote == 0) == own_first else 1,
                          tries=vote.tries, own_category_first=own_first)
                for vote, own_first in zip(first, own_first_per_prompt)
            ]
            to_confirm: list[int] = [i for i, vote in enumerate(mapped) if vote.vote == 1]
            swapped: list[str] = [get_category_consistency_prompt(self.db, shown[i][2], shown[i][1], shown[i][0], self.schema_rows)
                                  for i in to_confirm]
            confirmations = ask_model(model, swapped, CategoryConsistencyResponse, get_category_consistency_result,
                                      stage="category_consistency_confirmation")
            for i, confirmation in zip(to_confirm, confirmations):
                # The swapped prompt shows the own category first exactly when the first prompt did not
                repeated: bool = (confirmation.vote == 0) != (not own_first_per_prompt[i])
                mapped[i].vote = 1 if repeated else 0
                mapped[i].confirmed_competitor = repeated
                mapped[i].confirmation_tries = confirmation.tries
            logger.info("[CategoryConsistency] %s: %d of %d first answers named the competitor, %d repeated "
                        "with the order swapped", model.model_name, len(to_confirm), len(prompts),
                        sum(1 for i in to_confirm if mapped[i].vote == 1))
            return mapped

        # each model's first answers and confirmations; the models at once when every engine stays awake
        for mapped in map_models(model_votes, self.models):
            for i, vote in enumerate(mapped):
                votes_per_prompt[i].append(vote)
        votes_per_comparison: dict[tuple[int, int], list[ModelVote]] = {
            key: votes for key, votes in zip(prompt_metadata, votes_per_prompt)
        }

        # For each unit, check if the main category wins the majority against all other categories
        final_valids: list[bool] = [False] * len(questions)
        question_votes: list[QuestionVotes] = []
        for u_idx, unit_indices in enumerate(units):
            # The writer, the text and the category are those of the question, which both
            # meanings share
            first = questions[unit_indices[0]]
            main_wins_all = True
            per_comparison_votes: list[ModelVote] = []
            # No early exit: a lost comparison removes the question, and the later
            # comparisons are still recorded
            for cat_idx in range(len(self.categories)):
                key = (u_idx, cat_idx)
                if key not in votes_per_comparison:
                    continue
                own_first = own_first_of[key]
                other_label = self.categories[cat_idx].get_label()
                # The votes are already mapped back to the own category and confirmed
                votes = votes_per_comparison[key]
                for vote in votes:
                    vote.competitor = other_label
                mark_writer(first, votes)
                per_comparison_votes.extend(votes)
                # The writer's vote is recorded; counted_votes leaves it out while another member votes
                counted: list[ModelVote] = counted_votes(votes)
                if not own_category_wins(counted):
                    main_wins_all = False
                    main_votes: int = sum(1 for vote in counted if vote.vote == 0)
                    logger.info("[CategoryConsistency] Question %s does not prefer %s over %s "
                                "(counted main votes %d, counted other votes %d, own category shown %s) | %r",
                                unit_indices, first.category.get_label(), other_label,
                                main_votes, len(counted) - main_votes, "first" if own_first else "second",
                                first.question)

            for q_idx in unit_indices:
                final_valids[q_idx] = main_wins_all
                question_votes.append(QuestionVotes.for_question(q_idx, questions[q_idx], per_comparison_votes, main_wins_all))

        question_votes.sort(key=lambda record: record.question_index)
        return StageResult(
            stage_name=self.stage_name,
            validities=final_valids,
            question_votes=question_votes,
        )
