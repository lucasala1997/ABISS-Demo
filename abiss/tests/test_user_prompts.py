"""Tests of the simulated user's prompts: each prompt shows what its model needs, a Technical answer
draws only on the SQL fragments, and every prompt keeps its static sections before the request's own content."""
from users.prompts.user_answer_prompt import (
    RELEVANT_INSTRUCTIONS,
    get_user_answer_prompt_relevant,
    get_user_answer_prompt_technical,
)
from users.prompts.user_label_prompt import (
    get_user_label_prompt_answerable,
    get_user_label_prompt_solvable,
)
from users.sql_ast import format_nodes_as_nl, parse_sql_to_nodes
from tests.helpers.users import answerable_user_turn, user_turn


def test_label_prompts_show_the_nodes_and_the_clarification():
    ambiguous, answerable = user_turn("Which order do you want?"), answerable_user_turn("Which order do you want?")
    for build, conversation in ((get_user_label_prompt_solvable, ambiguous),
                                (get_user_label_prompt_answerable, answerable)):
        nodes = parse_sql_to_nodes(conversation.question.sql)
        prompt = build(conversation, nodes)
        assert all(f"[{n.node_id}] {n.clause_type}: {n.sql_fragment}" in prompt for n in nodes)
        assert "Which order do you want?" in prompt
    # On an ambiguous question the labeller needs the meaning to tell a Relevant question apart
    assert ambiguous.question.hidden_knowledge in get_user_label_prompt_solvable(
        ambiguous, parse_sql_to_nodes(ambiguous.question.sql))


def test_answer_prompts_draw_on_their_own_source():
    conversation = user_turn()
    hidden_knowledge = conversation.question.hidden_knowledge
    fragments = format_nodes_as_nl(parse_sql_to_nodes(conversation.question.sql), {3, 4})

    assert hidden_knowledge in get_user_answer_prompt_relevant(conversation)
    technical = get_user_answer_prompt_technical(conversation, fragments)
    assert all(fragment in technical for fragment in fragments)
    # Only a Relevant label reaches the hidden knowledge: a technical question must not get the disambiguation
    assert hidden_knowledge not in technical


def test_relevant_instructions_name_the_section_that_holds_the_hidden_knowledge():
    conversation = user_turn()  # an ambiguous question, so a Relevant turn can occur
    sections = {block.split("\n", 1)[0]: block for block in get_user_answer_prompt_relevant(conversation).split("\n## ")}
    [heading] = [heading for heading, block in sections.items() if conversation.question.hidden_knowledge in block]
    assert heading in RELEVANT_INSTRUCTIONS


def test_user_prompts_share_their_static_prefix():
    """Two requests share every section before their own content, so the engine can reuse the cached prefix."""
    first = user_turn("Do you mean the last month?")
    second = user_turn("Which calendar year?", sql="SELECT name FROM students WHERE year > 2020",
                   question="How many students enrolled this year?", hidden_knowledge="This year means 2024")
    first_answerable = answerable_user_turn("Which order?")
    second_answerable = answerable_user_turn("Only the top 5?", sql="SELECT COUNT(*) FROM classes",
                                         question="Count the classes")
    pairs = [
        (get_user_answer_prompt_relevant(first), get_user_answer_prompt_relevant(second), "## Expected Answer Style"),
        (get_user_label_prompt_solvable(first, parse_sql_to_nodes(first.question.sql)),
         get_user_label_prompt_solvable(second, parse_sql_to_nodes(second.question.sql)), "## Context"),
        (get_user_label_prompt_answerable(first_answerable, parse_sql_to_nodes(first_answerable.question.sql)),
         get_user_label_prompt_answerable(second_answerable, parse_sql_to_nodes(second_answerable.question.sql)),
         "## Context"),
    ]
    for prompt_a, prompt_b, marker in pairs:
        assert prompt_a != prompt_b
        assert prompt_a[:prompt_a.index(marker)] == prompt_b[:prompt_b.index(marker)]


# --- The texts of the simulated user ------------------------------------------------------------

def test_fixed_sentences_say_that_the_user_has_nothing_to_add():
    """The fixed sentences are those of the paper's runs, and none is a question."""
    from dataset_dataclasses.question import QuestionStyle
    from users.prompts.fixed_refusals import FIXED_REFUSALS

    assert FIXED_REFUSALS == {
        QuestionStyle.FORMAL: "I have nothing to add to my question.",
        QuestionStyle.COLLOQUIAL: "Hmm, I don't really have anything to add to what I asked.",
        QuestionStyle.INTERROGATIVE: "I am afraid I have nothing to add to my question.",
    }
    assert not any("?" in sentence for sentence in FIXED_REFUSALS.values())
