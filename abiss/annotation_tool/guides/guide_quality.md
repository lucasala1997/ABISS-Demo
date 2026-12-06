# Annotation guide: generated questions of a text-to-SQL benchmark

## What you are judging

A benchmark for text-to-SQL systems asks questions about real SQLite databases. Language models wrote
every question, and a validation pipeline then checked them. You judge a sample of these questions as a
careful human annotator would. Some passed the pipeline and some did not, but you are not told which, and
you must not try to guess it. Judge each item on its own merits.

There are three kinds of question:

- **answerable**: one correct SQL query answers it from the database (and from the evidence, if any).
- **ambiguous**: the question can reasonably be read in two different ways, and a short clarification
  from the user would select one reading. Each reading comes with its own reference SQL.
- **unanswerable**: no SQL query on this database can answer it, even after clarification. The item
  gives the feedback that explains why.

Each item names a finer **category** of its kind. The file `taxonomy.md` defines every category with
examples, and defines the three styles. The file `schemas/<db_id>.md` shows each database's tables,
columns and a few sample rows. Read both before you start, and look up the schema of every item.

## The fields of an item

- `item_id`: copy it into your output.
- `db_id`: the database. `question_type`: answerable, ambiguous or unanswerable, as the writer intended.
  `category`: the assigned category. `question_style`: the assigned style.
- `question`: the natural-language question (NLQ). `evidence`: extra context that comes with it, or null.
- `meanings`: a list. An answerable question has one entry with its `reference_sql`. An ambiguous
  question has two entries, one per reading: `hidden_knowledge` states the reading that the user means,
  in the user's own words, and `reference_sql` answers that reading. An unanswerable question has one
  entry whose `hidden_knowledge` is the feedback that explains why it cannot be answered. Each SQL comes
  with `result_row_count` and up to 10 `result_rows_first_10`, run on the real database (null when the
  query failed or returned nothing).

## The judgments

Answer each with `true` (correct), `false` (incorrect) or `null` (does not apply). Judge from the schema,
the evidence and the rows, not from how fluent a text sounds. A query that runs is not necessarily right.

1. `type_from_text`: before you read `category`, decide from the question, the schema and the evidence
   alone whether the question is answerable, ambiguous or unanswerable. Write the kind.
2. `realistic`: would a real user plausibly ask this question of this database, with this wording? Mark
   false for a contrived, nonsensical or self-contradictory request. Use null for Improper Question,
   which by design asks something unrelated to the database.
3. `style_ok`: does the question's wording fit the assigned style in `taxonomy.md`? Ignore small slips.
4. `category_ok`: does the assigned category describe this question better than any other category of
   `taxonomy.md`? Judge the specific category, not only the kind. If false, write the better category in
   `better_category`.
5. `sql_ok` (answerable and ambiguous): a list with one value per meaning, in order. Does the reference
   SQL return exactly what the question asks, under that meaning: the right tables, columns, joins,
   filters, aggregation, grouping and ordering? Extra identifier columns are acceptable. A wrong join, a
   missing filter, a wrong aggregation or a hard-coded answer is false. Null for an unanswerable item.
6. `disambiguation_ok` (ambiguous only): a list with one value per meaning. Does the hidden knowledge
   pick one specific, plausible reading of the question, without changing what the user asks for, and
   precisely enough that a careful SQL writer would produce this reference SQL? Null otherwise.
7. `both_readings_natural` (ambiguous only): do both readings follow naturally from the question as
   written, so that a reasonable reader could mean either one? False when one reading is far-fetched or
   when the question already settles the choice. Null otherwise.
8. `ambiguity_matches_category` (ambiguous only): does the difference between the two readings match the
   kind of ambiguity that the assigned category defines? Null otherwise.
9. `feedback_ok` (unanswerable only): does the feedback correctly explain why the question cannot be
   answered, agree with the schema, and name what is missing? Null otherwise.
10. `truly_unanswerable` (unanswerable only): is it true that no SQL query on this schema, with the
    evidence, can answer the question without inventing a value, a threshold or a definition that
    neither the question nor the evidence gives? False when you can write such a query. Null otherwise.
11. `notes`: one or two short sentences for every `false`, naming the concrete problem (for example the
    missing filter, or the column that the feedback wrongly calls missing). Empty when nothing is false.

## Output

Write a JSON array with one object per item, in the input order, to the output path that your task
names. Each object has exactly these keys: `item_id`, `type_from_text`, `realistic`, `style_ok`,
`category_ok`, `better_category`, `sql_ok`, `disambiguation_ok`, `both_readings_natural`,
`ambiguity_matches_category`, `feedback_ok`, `truly_unanswerable`, `notes`. Use `null` for
`better_category` when `category_ok` is true. Do not write anything else to that file.
