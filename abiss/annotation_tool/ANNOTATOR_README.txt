ABISS — Annotation package

This package holds one annotation task for one annotator. The header of the
page names the task: "Question quality", "Reference check" or "Simulated-user
turns". The written guide of each task is in annotation_tool/guides/.

START THE TOOL
The package uses the Python already installed on your computer (3.9 or newer,
except 3.9.7). Extract the ZIP, keep the whole extracted folder together in a
location where you can save files, open Terminal in that folder and run:

  python3 -m pip install -r requirements.txt
  python3 -m streamlit run app.py

The first command needs Internet access once. Annotation itself works offline.
Your browser opens the annotation page. Keep Terminal open while working, and
press Control-C in Terminal to stop. If pip reports an externally managed
environment or a permissions error, run:

  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m streamlit run app.py

THE SCREEN
The top of the page shows the task, your name, your progress (complete items
out of all items) and the number of the current item, with the buttons Back,
Next and Next incomplete. To jump to an item, type its number and choose Go.
The item is on the left and your judgments are on the right. Each judgment
shows its full description, taken from the written guide of the task, above
its answer buttons. The buttons use the guide's names for the answers: true
and false, or yes, no and n/a. A judgment that does not apply to the item is
not asked: the tool records its value itself and says so under the judgments.
The sidebar holds the rules of the task, so that you can read them while you
judge. In the question-quality task, the database schema under the item shows
every table with a few example rows. The reference check shows instead the
schema of the tables that the queries read. The simulated-user turns show no
schema.

Every change saves at once. You can stop at any time and resume later from the
same extracted folder. An item is complete when every judgment that it asks
has an answer. The text field (notes, comment or reason) does not block
completion, but the tool shows a warning when the guide expects a sentence and
the field is empty: write one or two short sentences for every false or "no",
and a reason for every verdict.

QUESTION QUALITY
You judge generated questions of a text-to-SQL benchmark.

Each question opens on its own screen, and you judge its kind first. At first
the screen shows only the question, its evidence and the database schema, and
asks one judgment: is the question answerable, ambiguous or unanswerable,
decided from the text alone? Once you answer, the same screen shows the
assigned category and style, each meaning with its hidden knowledge, its
reference SQL and the first rows of its result, and the other judgments. You
can change the kind later. Do not open the package's JSON files or your
downloads to look ahead, because they contain the labels of every question.

After the kind, you see the assigned category and style, and each meaning with
its hidden knowledge, its reference SQL and the first rows of its result. You
judge whether the question is realistic, whether its wording fits the style, whether the category fits (and choose a better one when it does
not), and, depending on the kind of question, the reference SQL of each
meaning, the hidden knowledge of each reading, whether both readings are
natural and match the category, or the feedback and whether the question is
truly unanswerable. The sidebar gives the rules and every category and style
definition.

REFERENCE CHECK
Each item is a question that most tested systems answered with the same rows,
and the benchmark scored those rows wrong. The item shows the reference SQL
with its first rows and the systems' three most common results, each with one
of their queries and its first rows. You judge whether the reference SQL
correctly answers the question as the user means it. Choose the verdict
(reference_right, reference_wrong or arguable; the screen defines each one),
say whether the systems' most common result fails only on form, and give a
reason of one or two sentences. The query box under the item runs your own
read-only query on the database, for at most three seconds, and shows the
first 30 rows. Run at most about five queries per item; the tool counts them.

SIMULATED-USER TURNS
Each item is one turn of a conversation between a text-to-SQL system and a
simulated user: the system's clarification question, the label that the
simulated user gave it (Relevant, Technical or Irrelevant), and the user's
reply. The earlier turns of the conversation appear above it. The sidebar
gives the benchmark's rules for the labels and the replies, and the three
styles. When the reply is the fixed sentence (“I have nothing to add to my
question.”, in one of its three styles), you judge only the label, and the
tool records “n/a” for the other judgments.

RETURN YOUR RESULTS
Choose “Download annotations and campaign” and send the downloaded JSON file
to the coordinator. It holds your judgments, your progress and the items.
“Download judgments only” gives only the judgments, as a JSON list.

KEEP YOUR WORK
Progress is in annotation_tool/workspace/campaigns.sqlite3. Do not replace this
file with the one from a newly extracted ZIP. Back up the entire folder, or
download your annotations regularly. Separate browser tabs can hold stale
progress; if a save conflict appears, download your work before reloading.

WHAT IS INCLUDED
- The annotation tool, the category definitions, the task definitions and the
  written guide of each task (annotation_tool/guides/).
- The items of your task, and only your own saved progress, already loaded.
- The SQLite databases that the items read (from BIRD or Spider).
- saved_annotations/: JSON snapshots of the judgments supplied in this package.
  These are starting snapshots; use the download buttons for later progress.
- bundle_manifest.json: the campaign, the annotator, the task and the databases.

The application license is LICENSE at the package's root. It does not relicense
the datasets. Use this research package under the dataset terms.

TROUBLESHOOTING
If the browser does not open, copy the local http://localhost:... address printed
in Terminal into your browser. Do not close Terminal until you finish working.
To use a new location, stop the tool before moving the complete folder, then
start it again. If the start fails, keep the error message and send it to the
coordinator.
