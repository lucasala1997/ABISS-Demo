# ABISS demo GUI

The web application of the ABISS demonstration (ICDE 2027, demonstrations track), built with React, Vite and Tailwind.
It shows, step by step, what the ABISS pipeline did in real runs: the candidate questions that the council of LLMs wrote,
the ten validation stages that kept or removed each of them with the council's votes, and the dialogues between the
Text-to-SQL systems under test and the simulated user. It replays recorded runs: without the gateway it calls no model
and needs no network.

With the gateway (`../gateway`), a visitor can also upload a database of their own and follow its run; its questions
and dialogues then open on the same screens as the stored runs (see [Uploads](#uploads)).

Every text, question, SQL query, vote, dialogue and number comes from the files in `data/`. The code holds no example
content.

## Run it

Node.js 20 or later.

```bash
npm ci
npm run dev        # development server, http://localhost:5173 (reloads when the data JSON changes)
npm run build      # static build in dist/, with the data copied into dist/data/
npm run preview    # serves dist/ at http://localhost:4173
npm test           # unit tests (Vitest)
npm run lint       # ESLint
```

The fonts are bundled: the page makes no request outside its own host. The static build runs from any file server, for
example `python3 -m http.server 4173 --directory dist`, without `node_modules`.

In development, Vite forwards `/api` to the gateway at `http://localhost:8765`. The gateway also serves the built GUI
itself (`python -m abiss_gateway`, port 8765). When no gateway answers, the GUI is the replay of the stored runs.

## The screens

| Key | Screen | What it shows |
|---|---|---|
| `0` | Overview | the three acts of the demo (bring your database, generate and validate, benchmark in dialogue), the taxonomy, the databases, and the upload |
| `1` | Generate & Validate | a question written by a model and the ten stages that keep or remove it, with the council's votes |
| `2` | Benchmarking | the dialogue between a system under test and the simulated user, and what happens behind the simulated user |
| `3` | Four Modes | the same question in the four category modes, in four columns |
| `4` | Results | per database or collection: candidates, accepted questions, removals per stage, results of the dialogues, downloads |

Each screen states its selection as a sentence with clickable words (collection, database, subcategory, style,
difficulty, system, mode). The selection is shared by all screens.

- **Presentation** (key `P`, or `?present=1`): larger type; `→` and `←` step forward and back, `0` to `4` change
  screen. Entering presentation empties the sentence, and the arrows fill it in. Outside presentation each screen opens
  on its final state.
- **Bottom bar**: restart, step back, play/pause, step forward, skip to the end, speed `1×`/`4×`. The step is fixed:
  the runs did not record the time of each answer, so the replay shows no timings.
- **Reset demo** (bottom left): back to the default questions, between two visitors.

| Flag | Effect |
|---|---|
| `?present=1` | start in presentation |
| `?speed=4` | initial replay speed |
| `?dev=1` | show the data schema version and the badges of placeholder content |
| `?paper=1` | type sizes of the paper's figures |
| `?operator=1` | operator mode of the upload (needs the gateway's operator token, see `../gateway/README.md`) |
| `ABISS_DATA=/path/file.json` | dev server and build use another main JSON, to try a candidate file without replacing `data/` |

## Data

```
data/
  abiss_demo_data.json                                  main JSON: taxonomy, models, stages and their counts, databases,
                                                        index of every candidate question, paper results, Overview texts
  questions/<collection>/<database>/<subcategory>.json  full trace of each candidate (question, SQL, votes stage by stage)
  dialogues/<collection>/<database>/<subcategory>.json  dialogues of the benchmark
```

The main JSON is loaded at start. The detail files (about 250 MB in all) are fetched only when a database and a
subcategory are chosen, one at a time. Every file is checked against a schema (`src/data/schema.ts`,
`src/data/detailSchema.ts`, Zod): when a field is wrong, the GUI names the field instead of showing a blank page.

What the data hold:

| Collection | Content |
|---|---|
| BIRD | generation run of 9 Nov 2026 on 11 BIRD dev databases: 5,148 candidate questions, 2,098 accepted (2,871 interpretations); benchmark of ten systems under test in the four category modes on 722 of them (988 interpretations), 39,520 dialogues |
| Spider | the same run on 11 Spider test databases: 5,148 candidates, 2,203 accepted (2,984 interpretations); benchmark on 779 of them (1,066 interpretations), 42,640 dialogues |
| Uploaded, DataHealth_DBs | example uploads of the toy databases of `../toy_db`: Uploaded with one model (GPT-OSS-120B) that writes and judges, DataHealth_DBs (the two databases of `toy_db/exports/nexora.zip`) with the paper's council, benchmark included |

The accepted counts include ABISS's clock rule of stage 2 (a reference SQL that reads the current date or time is
removed): the stored runs predate the rule, and `npm run apply:clock-rule` applies it to them, as in the benchmark
released with the paper.

**The data are not edited by hand.** They come in only through the scripts below, which read the files of a run.

## Importing a run

Every command is a dry run by default: it reports what would change and writes nothing. With `--write` it writes, and
only if every file validates.

```bash
# The generation of a collection (the run package and the folder of its SQLite databases)
npm run import:run -- --generation <run package> --databases <databases folder> \
    --collection BIRD --source "ABISS final generation run on BIRD dev, 9 Nov 2026" --write

# The benchmark of a collection (the results folder; it may also hold the files of another collection)
npm run import:run -- --benchmark <results folder> --collection BIRD --source "ABISS final benchmark run on BIRD dev, 11 Nov 2026" --write

# The question each screen opens on
npm run import:run -- --default-generate <id> --default-benchmark <id> --default-modes <id> --write

# After a new import of the BIRD or Spider generation: the clock rule of stage 2
npm run apply:clock-rule -- --write
```

- `--collection` is the name shown in the GUI.
- `--upload`: the collection was uploaded at the booth (the gateway uses it): it replaces only the questions of the
  databases of the run, it is listed with status `upload`, and it has one database for each `db_id` of the run, also
  one without questions.
- `--source` is the text shown as the source of the data. **It is public**: the import stops on internal names or
  server paths.
- Every input is optional: only the part asked for changes. Running the same command again gives the same result.
- The import **recomputes** the outcome of every question and the decision of every council stage, and stops when they
  differ from those recorded by the run. It also checks that the hashes of the databases are those of the run's
  manifest. When it stops, it names the file, the question and the field: fix the import, with a test on that case,
  not the data.
- The benchmark import recomputes each turn's label from the council's votes, checks that each EX outcome matches the
  recorded reason, and recomputes each feedback verdict from the graders' votes. It replaces all the dialogues of the
  collection; if a default question disappears, nothing is written until another is given (`--default-benchmark`,
  `--default-modes`). A system under test that the demo does not know is added with the name of its results file.

Other commands:

```bash
# Overview texts: the accepted input formats and the note on the origin of the taxonomy, each with its source
npm run set:overview -- --formats ".sqlite,.db,.sql,.csv,.xlsx,.zip" --formats-source "<who confirmed them, when>" --write
npm run set:overview -- --taxonomy-origin "<text>" --taxonomy-source "<where it comes from>" --write
# Four Modes: what a mode says the system sees ("System sees: ..." on top of its column)
npm run set:overview -- --mode-sees "predicted=its own guess of the subcategory" --write

# Cut a few real questions out of a run, for the tests (tests/fixtures/run_cut/)
npm run cut:fixture -- <run package> <output folder> <question key>... [--max-answer 300]
# Cut the conversations of a few questions out of a benchmark results file (tests/fixtures/bench_real/)
npm run cut:bench -- <results folder> <output folder> <results file name> <question key>...
# Rebuild tests/fixtures/dialogues_cut.json, the dialogues used by the tests of the screens
npm run fixture:dialogues
```

`import:schemas`, `import:traces` and `swap` are the scripts of the first version of the GUI (April data); they stay
for their tests. `npm run shots:paper` saves the components used in the paper's figures into `shots/paper/`;
`npm run shots` still walks the screens of the first version.

## Uploads

With the gateway running, the Overview offers the upload of a database (SQLite, SQL dump, CSV, Excel, or a `.zip` of
them; formats and limits in `../gateway/README.md`, "Upload formats"). The visitor checks the schema that the gateway
read (keys inferred from column names are marked), chooses the run settings and starts it. Then:

- the database appears in the menu under **Uploaded**, greyed with a spinner while its job runs; a chip next to the
  screen tabs counts the jobs at work and opens a panel with each job's steps and state, and Cancel, Retry and Remove
  (Cancel and Remove ask for a confirmation);
- the candidate questions appear on Generate & Validate while they are validated (the stages not reached yet are
  marked), the database opens on Generate & Validate and Results once its questions are imported, and on Benchmarking
  and Four Modes once its dialogues are;
- a toast says "<db> is ready · Open";
- a `.zip` of several databases (as BIRD and Spider are laid out) becomes a **collection** with the name typed in the
  dialog: one job, one ABISS call on all its databases. It is listed beside BIRD and Spider, its databases as
  `<collection> › <db>` (id `<collection>.<db>` in the data), the toast says "<collection>: 2 databases ready · Open",
  and Results with "all databases" shows the table of its databases and the download of the whole collection in
  ABISS's dataset layout.

`npm run e2e:live` runs this flow end to end without GPUs: it starts an isolated gateway on a replay pod (fixed runs
from `../gateway/tests/fixtures`) and drives the built GUI in a headless browser (Playwright).

## Tests

`npm test` runs the unit tests of the data schemas, the importer, the replay engine, the selection, the vote rules, the
upload client and the screens' helpers. Two tests of the first version's scripts (`scripts/lib/convert.test.ts`,
`scripts/lib/traces.test.ts`) read inputs that are not in this repository and run only with `ABISS_V1_INPUTS` set.

`src/names.test.ts` checks that no internal working name of the group (run codes, server names, server paths) appears in
any source text that a screen can show or in the data; the list is in `scripts/lib/run/names.ts`. The sections of the
main JSON that come from the first version (`examples`, `scenario1_generation_traces`, `scenario2_branches`,
`scenario3_mode_comparisons`) are read by no screen.

## Layout

```
src/data/        schemas (Zod) of the main JSON and of the detail files, loading, question selection, vote rules,
                 stage and dialogue views, the per-database numbers of Results
src/replay/      the replay engine (pure reducer and hook)
src/present/     the keys of presentation mode
src/state/       global state (zustand), URL flags, the selection shared by the screens
src/screens/     Overview, GenerateValidate, Benchmarking, FourModes, Results
src/components/  the selection sentence, question cards, stage line, chat, simulated-user panel, database sheet,
                 bottom bar, upload dialog, job chip and panel
src/live/        the client of the gateway (uploads, jobs, operator mode)
scripts/         import_run, apply_clock_rule, set_overview, the fixture cutters, e2e_live (lib/run holds the importer
                 and its tests); the scripts of the first version
plugins/         the Vite plugin that serves data/ and copies it into the build
tests/fixtures/  real questions and conversations cut from the runs, a hand-made benchmark example, a minimal
                 database, the frozen April JSON
```
