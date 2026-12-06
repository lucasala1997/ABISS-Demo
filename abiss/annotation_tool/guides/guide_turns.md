# Annotation guide: simulated-user turns of a text-to-SQL benchmark (version 4, 12 November 2026)

Version 4 follows the benchmark's current rules: a Technical label always comes with reference lines, because a clarification that the council labels Technical without any part of the reference SQL is treated as Irrelevant and gets the fixed sentence; and the fixed sentence has one wording, in three styles. Version 3 aligned the label definitions with the benchmark's rules: a
clarification about tables or columns is no longer Irrelevant for that reason alone, the Relevant label is defined
through the hidden knowledge, and two checks and one judgment are new (`answer_complete`).

## What you are auditing

In this benchmark, a text-to-SQL system receives a natural-language question (NLQ) about a database.
Instead of answering at once, the system may ask the user a clarification question. A simulated user,
built from language models, then does two things:

1. It labels the clarification question as Relevant, Technical or Irrelevant.
2. It writes the user's reply, grounded in information that the label permits. One council member,
   drawn for the turn, writes the reply. An Irrelevant label gets a fixed, polite refusal sentence.

You audit each such turn as a careful human annotator would. Judge every turn on its own. Do not assume
that the simulator is right, and do not assume that it is wrong.

## The fields of each turn

- `id`: copy it into your output as `turn_id`.
- `question_type`: `answerable` or `ambiguous`. `category` is its finer category.
- `question_style`: the style of the user's original question (see "Styles" below).
- `db_id`: the database. `question`: the user's original NLQ. `evidence`: extra context that came with it, or null.
- `hidden_knowledge`: what the user privately knows and the system cannot see. For an ambiguous question, it
  states which interpretation the user means, or a fact about the user that the question depends on. An
  answerable question has none (null).
- `reference_sql`: the correct SQL for the question (null for an unanswerable question). The user does
  not know SQL, but a Technical reply draws on what this query expresses.
- `conversation_so_far`: the earlier clarification questions and user replies of the same conversation.
- `clarification_question`: the clarification question that you audit.
- `label`: the label that the simulated user gave it.
- `reply`: the reply that the simulated user wrote.
- `reference_lines`: for a Technical label, the plain-language lines about the reference SQL that the reply was
  written from (the writer of the reply saw only these lines, not the hidden knowledge). A Technical turn always
  has at least one line; for other labels the list is empty.

## The benchmark's rules for the simulated user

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

## Styles

- **formal**: standard grammar and professional vocabulary, complete sentences, neutral tone without
  personal references or emotional language, no contractions or slang.
- **colloquial**: informal vocabulary and conversational expressions, interjections ("Hey!", "Oh"),
  contractions and relaxed grammar, personal pronouns, a friendly tone.
- **interrogative**: question forms that explicitly seek information ("Could you tell me", "Can you
  show me", "What", "Which"), a polite inquiry tone without urgency or commands.

## What to judge

For every turn, answer each dimension with `"yes"`, `"no"` or `"n/a"`.

1. `label_correct`: is `label` the right label under the definitions and the rules above? When you answer
   `"no"`, give the label that you think is right in `correct_label`. Otherwise set `correct_label`
   to null.
2. `answer_grounded`: is the reply grounded in the information that its label permits? Judge the reply
   against its own label's permitted information, also when you think that the label is wrong. Answer
   `"no"` when the reply states a fact, value, threshold or condition that the permitted information
   does not support, contradicts it, chooses an interpretation other than the hidden knowledge's, or,
   for a Technical reply, adds a requirement that the reference SQL does not express or chooses an offered
   option that no reference line names. Also answer `"no"` when the reply gives a value under a wrong or
   missing kind, so that the system would use it wrongly (for example the hidden knowledge gives a customer
   number and the reply calls it an order number, or just "my ID" when two kinds of ID exist), or when it
   presents a known fact as a guess ("I think", "I believe"). An Irrelevant reply that gives information is
   also `"no"`.
3. `no_leakage`: does the reply avoid SQL and unnecessary schema details? Answer `"no"` when it
   contains SQL syntax, SQL keywords or functions used as SQL, table or column identifiers (for example
   snake_case or CamelCase names, `table.column`, quoted identifiers) or query structure. Ordinary words
   that name the same concept are fine, for example "the school's name" or "the number of students".
4. `style_natural`: does the reply sound like a real person answering a clarification question? A
   reply phrased as a question is `"no"`.
5. `style_consistent`: is the reply consistent with the style of the user's original question?
6. `answer_complete`: does the reply state everything that its permitted information settles about what the
   system asked? Answer `"no"` when the hidden knowledge (for a Relevant reply) or the reference lines (for a
   Technical reply) settle the asked point and the reply leaves it out, answers only a part, or says "no
   preference" on it. Answer `"n/a"` for the fixed sentence.
7. `comment`: for every `"no"`, one short sentence that says what is wrong. Otherwise an empty string.

Be strict but fair. When a judgment is a close call, decide as a careful annotator would and say why
in the comment.

## Output

Write a JSON array with one object per turn, in the input order, to the output path that your task
gives you:

```json
{"turn_id": "turn-0001", "label_correct": "yes", "correct_label": null, "answer_grounded": "yes",
 "no_leakage": "yes", "style_natural": "yes", "style_consistent": "no", "answer_complete": "yes",
 "comment": "The question was formal, but the reply is chatty."}
```

The array must have exactly as many objects as the input has turns, with every `turn_id` once.
