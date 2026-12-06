"""Council judgments shared by the validation stages and the feedback graders.

Each council model answers every prompt through the retry rule of the model adapter: an
answer whose copy into the judgment's format fails is sampled again, up to MAX_TRIES tries,
and an answer without a valid try stops the run. An over-long prompt stops the run
too. So every model gives a vote on every prompt, and the majority, in which a tie rejects,
is taken over the votes that count: the writer of a question is asked and its
vote recorded, but it does not count while another member votes (in a council of
one model it counts, see validators.validator.counted_votes).
"""
from collections.abc import Callable
from pydantic import BaseModel
from dataset_dataclasses.council_tracking import ModelVote, QuestionVotes, answer_try_records, StageResult
from dataset_dataclasses.question import Question
from models.model import Model
from models.parallel import map_models
from validators.ambiguity_groups import judgment_units
from validators.validator import counted_votes, mark_writer


def ask_model(model: Model,
              prompts: list[str],
              constraint: type[BaseModel],
              parse: Callable[[BaseModel], bool | int],
              stage: str) -> list[ModelVote]:
    """Ask one council model for a judgment on each prompt.

    Returns one vote per prompt, from the model's accepted answer. Each vote keeps the tries
    of its answer.

    Raises:
        NoValidAnswerError: If an answer has no valid try after MAX_TRIES tries.
        ValueError: If a prompt does not fit the model's context.
    """
    if not prompts:
        return []
    with model.log_tag(stage):
        model.init()
        results = model.generate_batch_with_retries(prompts, [constraint] * len(prompts))
        model.close()
    return [ModelVote(model_name=model.model_name, vote=parse(result.response), tries=answer_try_records(result))
            for result in results]


def collect_council_votes(models: list[Model],
                          prompts: list[str],
                          constraint: type[BaseModel],
                          parse: Callable[[BaseModel], bool | int],
                          stage: str) -> list[list[ModelVote]]:
    """Ask every council model (in turn, or at once: models.parallel) and return, per prompt, the votes in model order.

    Every model votes on every prompt, because a model error stops the run.
    """
    votes_per_prompt: list[list[ModelVote]] = [[] for _ in prompts]
    # at once when every engine stays awake (models.parallel); the votes keep the models' order
    for votes in map_models(lambda model: ask_model(model, prompts, constraint, parse, stage), models):
        for i, vote in enumerate(votes):
            votes_per_prompt[i].append(vote)
    return votes_per_prompt


def majority_yes(votes: list[ModelVote]) -> bool:
    """The majority rule over yes/no votes: True only when Yes votes outnumber No votes, so a tie rejects.

    The rule counts the votes that it is given. A council decision passes it the counted
    votes (counted_votes). No vote at all rejects.
    """
    yes_votes = sum(1 for v in votes if v.vote)
    return yes_votes > len(votes) - yes_votes


def yes_no_stage(stage_name: str,
                 models: list[Model],
                 questions: list[Question],
                 prompts: list[str],
                 constraint: type[BaseModel],
                 parse: Callable[[BaseModel], bool]) -> StageResult:
    """Run a council stage with one yes/no judgment per question (Stages 3, 4, 8 and 10).

    A question passes when its counted Yes votes outnumber its counted No votes (a tie
    rejects). Every model is asked, the writer included, and every vote is
    recorded with wrote_question, but the writer's vote does not count while another member votes. With a
    council of three that writes its own questions, the two other models decide, so a
    question passes only when both say Yes. When the writer is unknown or not on the
    council, every vote counts.
    """
    votes_per_question = collect_council_votes(models, prompts, constraint, parse, stage_name)
    validities: list[bool] = []
    question_votes: list[QuestionVotes] = []
    for i, votes in enumerate(votes_per_question):
        mark_writer(questions[i], votes)
        # The writer's vote is recorded, and counted_votes leaves it out while another member votes
        passed = majority_yes(counted_votes(votes))
        validities.append(passed)
        question_votes.append(QuestionVotes.for_question(i, questions[i], votes, passed))
    return StageResult(
        stage_name=stage_name,
        validities=validities,
        question_votes=question_votes,
    )


def yes_no_stage_per_unit(stage_name: str,
                          models: list[Model],
                          questions: list[Question],
                          unit_prompt: Callable[[list[Question]], str],
                          constraint: type[BaseModel],
                          parse: Callable[[BaseModel], bool]) -> StageResult:
    """Run a yes/no council stage with one judgment per unit (Stages 3 and 10).

    A unit is the two meanings of an ambiguous question, or a single question
    (judgment_units). Category fit and style belong to the question text, which both
    meanings share, so the council judges a pair once, and both meanings
    keep or lose the question together. unit_prompt builds the prompt of one unit from its
    questions. The decision follows yes_no_stage, with the writer of the question (the same
    model for both meanings) asked but not counted while another member votes. Each meaning gets its own
    record with the unit's votes and decision, so that every question keeps its record.
    """
    units = judgment_units(questions)
    unit_result = yes_no_stage(
        stage_name=stage_name,
        models=models,
        questions=[questions[unit[0]] for unit in units],
        prompts=[unit_prompt([questions[i] for i in unit]) for unit in units],
        constraint=constraint,
        parse=parse,
    )
    validities: list[bool] = [False] * len(questions)
    question_votes: list[QuestionVotes] = []
    for unit, passed, unit_votes in zip(units, unit_result.validities, unit_result.question_votes):
        for i in unit:
            validities[i] = passed
            question_votes.append(QuestionVotes.for_question(i, questions[i], unit_votes.votes, passed))
    question_votes.sort(key=lambda record: record.question_index)
    return StageResult(stage_name=stage_name, validities=validities, question_votes=question_votes)
