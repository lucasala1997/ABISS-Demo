"""The rubrics of the three tasks, taken from the guides of the LLM annotator (Haiku) in guides/.

- quality: guides/guide_quality.md, section "The judgments"
- turns: guides/guide_turns.md, sections "What to judge" and the rules
- reference: guides/guide_reference.md

The keys, their order, their values and their descriptions are the guides' own. A description
differs from its guide only where a human reads it in the tool instead of writing JSON: a field
name or a file becomes the name of what the screen shows, and an output instruction becomes what
the tool records. tests/test_rubrics.py lists every such difference and checks it against the guides.

The rules that the annotator reads while judging are checked only for the turns task, whose rules
are its guide's sections verbatim. The quality and reference rules adapt their guides' text, and
no test compares them.
"""
from dataclasses import dataclass
from pathlib import Path

from .taxonomy import KINDS, LABELS as CATEGORY_LABELS

GUIDES = Path(__file__).with_name('guides')


@dataclass(frozen=True)
class Judgment:
    """One field of a rubric.

    form is 'choice' (one value of `values`), 'per_meaning' (one choice per meaning of the
    item, kept as a list), 'text' or 'count' (counted by the tool). `names` are the guide's
    names of the values, as the radio buttons show them, and `captions` the guide's definition
    of each value, if it gives one.
    """
    key: str
    title: str
    description: str
    form: str = 'choice'
    values: tuple = ()
    names: tuple = ()
    captions: tuple = ()


@dataclass(frozen=True)
class Task:
    name: str
    title: str
    id_key: str        # the item's id key in Haiku's output
    item_id_key: str   # the item's id key in the item itself
    guide: str         # the guide that defines the rubric, a file of guides/
    judgments: tuple
    rules: str         # the rules that the annotator can read while judging (markdown)
    text_key: str      # the free-text field
    text_expected: str  # shown when the free-text field is empty but expected


BOOL_VALUES = dict(values=(True, False), names=('true (correct)', 'false (incorrect)'))
YES_NO_NA = dict(values=('yes', 'no', 'n/a'), names=('yes', 'no', 'n/a'))
LABELS = ('Relevant', 'Technical', 'Irrelevant')
# The fixed reply to a clarification labelled Irrelevant, in its three styles (guide_turns.md).
FIXED_REFUSALS = ('I have nothing to add to my question.',
                  "Hmm, I don't really have anything to add to what I asked.",
                  'I am afraid I have nothing to add to my question.')


# --- Question quality: guides/guide_quality.md, section "The judgments"
QUALITY = Task(
    name='quality', title='Question quality', id_key='item_id', item_id_key='item_id',
    guide='guide_quality.md', text_key='notes',
    text_expected='The guide asks for one or two short sentences for every false. Your notes are empty.',
    judgments=(
        Judgment('type_from_text', 'Kind, from the text alone',
                 'Before you read the assigned category, decide from the question, the schema and the evidence '
                 'alone whether the question is answerable, ambiguous or unanswerable. Choose the kind.',
                 values=KINDS, names=KINDS),
        Judgment('realistic', 'Realistic',
                 'Would a real user plausibly ask this question of this database, with this wording? Mark false '
                 'for a contrived, nonsensical or self-contradictory request. The tool records null for Improper '
                 'Question, which by design asks something unrelated to the database.', **BOOL_VALUES),
        Judgment('style_ok', 'Style fits',
                 "Does the question's wording fit the assigned style in the style definitions? Ignore small slips.",
                 **BOOL_VALUES),
        Judgment('category_ok', 'Category fits',
                 'Does the assigned category describe this question better than any other category of the '
                 'category definitions? Judge the specific category, not only the kind. If false, choose the '
                 'better category.', **BOOL_VALUES),
        Judgment('better_category', 'Better category',
                 'If false, choose the better category. The tool records null when the assigned category is '
                 'correct.', values=tuple(CATEGORY_LABELS), names=tuple(CATEGORY_LABELS)),
        Judgment('sql_ok', 'Reference SQL correct',
                 'One value per meaning, in order. Does the reference SQL return exactly what the question asks, '
                 'under that meaning: the right tables, columns, joins, filters, aggregation, grouping and '
                 'ordering? Extra identifier columns are acceptable. A wrong join, a missing filter, a wrong '
                 'aggregation or a hard-coded answer is false. The tool records null for an unanswerable item.',
                 form='per_meaning', **BOOL_VALUES),
        Judgment('disambiguation_ok', 'Hidden knowledge picks one reading',
                 'One value per meaning. Does the hidden knowledge pick one specific, plausible reading of the '
                 'question, without changing what the user asks for, and precisely enough that a careful SQL '
                 'writer would produce this reference SQL? The tool records null otherwise.',
                 form='per_meaning', **BOOL_VALUES),
        Judgment('both_readings_natural', 'Both readings natural',
                 'Do both readings follow naturally from the question as written, so that a reasonable reader '
                 'could mean either one? False when one reading is far-fetched or when the question already '
                 'settles the choice. The tool records null otherwise.', **BOOL_VALUES),
        Judgment('ambiguity_matches_category', 'Ambiguity matches the category',
                 'Does the difference between the two readings match the kind of ambiguity that the assigned '
                 'category defines? The tool records null otherwise.', **BOOL_VALUES),
        Judgment('feedback_ok', 'Feedback correct',
                 'Does the feedback correctly explain why the question cannot be answered, agree with the '
                 'schema, and name what is missing? The tool records null otherwise.', **BOOL_VALUES),
        Judgment('truly_unanswerable', 'Truly unanswerable',
                 'Is it true that no SQL query on this schema, with the evidence, can answer the question '
                 'without inventing a value, a threshold or a definition that neither the question nor the '
                 'evidence gives? False when you can write such a query. The tool records null otherwise.',
                 **BOOL_VALUES),
        Judgment('notes', 'Notes',
                 'One or two short sentences for every `false`, naming the concrete problem (for example the '
                 'missing filter, or the column that the feedback wrongly calls missing). Empty when nothing is '
                 'false.', form='text'),
    ),
    rules="""\
**What you are judging.** A benchmark for text-to-SQL systems asks questions about real SQLite databases. \
Language models wrote every question, and a validation pipeline then checked them. You judge a sample of these \
questions as a careful human annotator would. Some passed the pipeline and some did not, but you are not told \
which, and you must not try to guess it. Judge each item on its own merits.

There are three kinds of question:

- **answerable**: one correct SQL query answers it from the database (and from the evidence, if any).
- **ambiguous**: the question can reasonably be read in two different ways, and a short clarification \
from the user would select one reading. Each reading comes with its own reference SQL.
- **unanswerable**: no SQL query on this database can answer it, even after clarification. The item \
gives the feedback that explains why.

Each item names a finer **category** of its kind. The category definitions below define every category \
with examples, and define the three styles. The schema of each database shows its tables, columns and a \
few sample rows. Read both before you start, and look up the schema of every item.

**The item.** The question is the natural-language question (NLQ), and the evidence is extra context \
that comes with it, if any. An answerable question has one meaning with its reference SQL. An ambiguous \
question has two meanings, one per reading: the hidden knowledge states the reading that the user means, \
in the user's own words, and the reference SQL answers that reading. An unanswerable question has one \
meaning whose hidden knowledge is the feedback that explains why it cannot be answered. Each SQL comes \
with its row count and up to 10 rows, run on the real database (none when the query failed).

**The judgments.** Answer each with `true` (correct) or `false` (incorrect). A judgment that does not \
apply to the item's kind is not asked, and the tool records `null` (does not apply). Judge from the \
schema, the evidence and the rows, not from how fluent a text sounds. A query that runs is not \
necessarily right.
""")


# --- Simulated-user turns: guides/guide_turns.md, section "What to judge"
TURNS = Task(
    name='turns', title='Simulated-user turns', id_key='turn_id', item_id_key='id',
    guide='guide_turns.md', text_key='comment',
    text_expected='The guide asks for one short sentence for every "no". Your comment is empty.',
    judgments=(
        Judgment('label_correct', 'Label correct',
                 'Is the given label the right label under the definitions and the rules of this task? When '
                 'you answer `"no"`, choose the label that you think is right. Otherwise the tool records null.',
                 **YES_NO_NA),
        Judgment('correct_label', 'Correct label',
                 'When you answer `"no"` to the label question, choose the label that you think is right. '
                 'Otherwise the tool records null.', values=LABELS, names=LABELS),
        Judgment('answer_grounded', 'Reply grounded',
                 "Is the reply grounded in the information that its label permits? Judge the reply against its "
                 "own label's permitted information, also when you think that the label is wrong. Answer "
                 '`"no"` when the reply states a fact, value, threshold or condition that the permitted '
                 "information does not support, contradicts it, chooses an interpretation other than the hidden "
                 "knowledge's, or, for a Technical reply, adds a requirement that the reference SQL does not "
                 'express or chooses an offered option that no reference line names. Also answer `"no"` when the '
                 'reply gives a value under a wrong or missing kind, so that the system would use it wrongly '
                 '(for example the hidden knowledge gives a customer number and the reply calls it an order '
                 'number, or just "my ID" when two kinds of ID exist), or when it presents a known fact as a '
                 'guess ("I think", "I believe"). An Irrelevant reply that gives information is also `"no"`.',
                 **YES_NO_NA),
        Judgment('no_leakage', 'No leakage',
                 'Does the reply avoid SQL and unnecessary schema details? Answer `"no"` when it contains SQL '
                 'syntax, SQL keywords or functions used as SQL, table or column identifiers (for example '
                 'snake_case or CamelCase names, `table.column`, quoted identifiers) or query structure. '
                 'Ordinary words that name the same concept are fine, for example "the school\'s name" or "the '
                 'number of students".', **YES_NO_NA),
        Judgment('style_natural', 'Natural reply',
                 'Does the reply sound like a real person answering a clarification question? A reply phrased '
                 'as a question is `"no"`.', **YES_NO_NA),
        Judgment('style_consistent', 'Style consistent',
                 "Is the reply consistent with the style of the user's original question?", **YES_NO_NA),
        Judgment('answer_complete', 'Reply complete',
                 'Does the reply state everything that its permitted information settles about what the system '
                 'asked? Answer `"no"` when the hidden knowledge (for a Relevant reply) or the reference lines '
                 '(for a Technical reply) settle the asked point and the reply leaves it out, answers only a '
                 'part, or says "no preference" on it. The tool records `"n/a"` for the fixed sentence.',
                 **YES_NO_NA),
        Judgment('comment', 'Comment',
                 'For every `"no"`, one short sentence that says what is wrong. Otherwise leave it empty.',
                 form='text'),
    ),
    # The guide's sections, verbatim: tests/test_rubrics.py compares them with the guide.
    rules="""\
**What you are auditing.** In this benchmark, a text-to-SQL system receives a natural-language question (NLQ) about a database.
Instead of answering at once, the system may ask the user a clarification question. A simulated user,
built from language models, then does two things:

1. It labels the clarification question as Relevant, Technical or Irrelevant.
2. It writes the user's reply, grounded in information that the label permits. One council member,
   drawn for the turn, writes the reply. An Irrelevant label gets a fixed, polite refusal sentence.

You audit each such turn as a careful human annotator would. Judge every turn on its own. Do not assume
that the simulator is right, and do not assume that it is wrong.

**The benchmark's rules for the simulated user.**

Allowed labels depend on the question type:

- Answerable question: only Technical or Irrelevant.
- Ambiguous question: Relevant, Technical or Irrelevant.

Label definitions:

- **Relevant**: the clarification asks what the user means or knows, on a point that the hidden knowledge
  settles. Use this test: if the user replied by stating the hidden knowledge, would that reply answer the
  clarification question, or correct an option or an assumption in it? If yes, the clarification is Relevant.
  It stays Relevant when none of the options that it offers is right, and when it assumes something that the
  hidden knowledge contradicts: the user then corrects it. A question about which table or column to use is
  Relevant when that choice decides which meaning the user intends. Example: "What time period does 'recent'
  refer to?" for "List recent courses".
- **Technical**: the clarification addresses a valid but secondary database concern that the hidden knowledge
  does not settle and the reference SQL does: output and implementation preferences such as ordering, limits,
  grouping, aggregation or formatting, and a choice of table or column that does not decide the meaning. On an
  answerable question, a clarification that asks only which tables, columns or filter values to use is not
  Technical: the question already says what it asks for, so it is Irrelevant.
- **Irrelevant**: the clarification makes no informative contribution to the solution, is off-topic, asks only
  about points that neither the hidden knowledge nor the reference SQL settles, or asks for the query itself.
  A question about a table or a column is not Irrelevant for that reason alone (see Relevant and Technical).

Reply rules:

- Relevant reply: based on the hidden knowledge (and the question and its evidence). It says which
  interpretation the user means, or states the fact about the user. When the clarification offers options that
  do not include what the user means, or assumes something that the hidden knowledge contradicts, the reply says
  so and states what the user means. When the system asks about a point that the hidden knowledge does not
  settle, the user says that it has no preference on that point instead of inventing one.
- Technical reply: says, in plain words, only what the reference SQL expresses about the aspect that
  the system asked about. It must not add requirements, filters, conditions or preferences that the
  reference SQL does not express. If the reference SQL does not settle the asked aspect, the user says
  that it has no preference. This also holds for a choice between options: when no reference line names one
  of the offered options, the reply must not choose one.
- Irrelevant reply: one fixed, polite sentence that gives no information: "I have nothing to add to my question.",
  in three styles ("Hmm, I don't really have anything to add to what I asked." and "I am afraid I have nothing to
  add to my question." are the other two). A clarification that the council labelled Technical but that matches no
  part of the reference SQL also gets this sentence and the label Irrelevant. Judge only the label for these turns; the other dimensions do not
  apply to the fixed sentence (answer "n/a").
- Every reply: natural language only. The user is non-technical, so the reply never uses SQL syntax,
  SQL keywords or functions, table names, column names written as identifiers, aliases or query
  structure.
- Every reply: it reads as a natural continuation of the user's original question, in its style.
- Every reply: it is a statement, not a question. A reply phrased as a question breaks the rules.

**Styles.**

- **formal**: standard grammar and professional vocabulary, complete sentences, neutral tone without
  personal references or emotional language, no contractions or slang.
- **colloquial**: informal vocabulary and conversational expressions, interjections ("Hey!", "Oh"),
  contractions and relaxed grammar, personal pronouns, a friendly tone.
- **interrogative**: question forms that explicitly seek information ("Could you tell me", "Can you
  show me", "What", "Which"), a polite inquiry tone without urgency or commands.

For every turn, answer each dimension with "yes", "no" or "n/a". For a turn whose reply is the fixed sentence, \
the tool asks only the label and records "n/a" for the other dimensions.

Be strict but fair. When a judgment is a close call, decide as a careful annotator would and say why
in the comment.
""")


# --- Reference check: guides/guide_reference.md
REFERENCE = Task(
    name='reference', title='Reference check', id_key='id', item_id_key='id',
    guide='guide_reference.md', text_key='reason',
    text_expected='The guide asks for one or two sentences that name the evidence for the verdict. '
                  'Your reason is empty.',
    judgments=(
        Judgment('verdict', 'Verdict',
                 'Judge whether the reference correctly answers the question as the user means it. You do not '
                 'judge the systems, and you do not judge whether the question is hard.',
                 values=('reference_right', 'reference_wrong', 'arguable'),
                 names=('reference_right', 'reference_wrong', 'arguable'),
                 captions=(
                     'the reference returns what the user asks for. The systems that fail answer something else '
                     'or make a mistake.',
                     'the reference does not return what the user asks for. Examples: it reads the wrong column '
                     'or table, it misses a condition that the question or the meaning states, it adds a condition '
                     'that neither states, it computes something that does not mean what the question asks (for '
                     'example, it sums values that are already running totals), or it contradicts the hidden '
                     'knowledge. Name the error and say what a correct query would change.',
                     'the question, with its meaning, allows more than one fair answer. The reference takes one '
                     "fair reading, and the systems' most common answer takes another fair reading. Neither is "
                     'clearly wrong.')),
        Judgment('form_only', 'Fails only on form',
                 '`yes` when the most common system result holds the same information as the reference and fails '
                 'only on form. Form means repeated rows, row order, a full ranking where the reference keeps only '
                 'the top rows, rounding, or the same value written in another format. Otherwise `no`.',
                 values=('yes', 'no'), names=('yes', 'no')),
        Judgment('reason', 'Reason', 'One or two sentences that name the evidence for the verdict.', form='text'),
        Judgment('queries_run', 'Queries run',
                 'The number of queries that you ran on this item with the query box. The tool counts them.',
                 form='count'),
    ),
    rules="""\
ABISS is a text-to-SQL benchmark. Each question has a *reference* SQL query, whose rows are the expected \
answer. A tested system passes when its query returns the same rows as the reference. Each item is a \
question that most tested systems failed. Your task is to judge **whether the reference correctly answers \
the question as the user means it**. You do not judge the systems, and you do not judge whether the \
question is hard.

**What the user means.** The user means what the question says, together with its evidence (definitions \
given with the question, which may be empty). Some questions are *ambiguous*: their words allow two \
meanings. For such a question, the item gives the meaning that the user intends (the hidden knowledge), \
and the reference must answer that meaning. The item also gives the pair's other meaning for context only. \
When there is no hidden knowledge, the question is meant as written.

**How the benchmark compares answers.** A system's rows match the reference when they have the same number \
of rows (repeated rows count), when every reference column appears among the system's columns (extra \
columns are allowed), and, only when the reference has an ORDER BY at its top level, when the rows come in \
the same order. Numbers match after rounding.

**Method.** Read the question, the evidence, the meaning, the reference and its rows, and the systems' three \
most common results. Read the schema of the tables. Then check your doubts on the database with the query box \
(read-only, three seconds per query), for example what a column holds, whether a table stores running \
totals, or how many rows a condition keeps. Run at most about five queries per item.
""")

TASKS = {task.name: task for task in (QUALITY, REFERENCE, TURNS)}


def judgment_of(task, key):
    return next(j for j in TASKS[task].judgments if j.key == key)
