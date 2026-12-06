# ABISS gateway

`uv run python -m abiss_gateway --port 8765` serves the GUI and runs the jobs of uploaded databases on the pod.
State lives in `state/` (`jobs.json`, `jobs/<id>/{db,run,bench<n>}`, `exports/`).

## Booth runbook

Before the doors open (laptop, in `~/abiss-live/gateway`; the JupyterLab tab of the pod open in Chrome, the bridge
extension connected):

1. Start the gateway. The two configurations (A and B as in the paper's Scenario 1; the presenter chooses):

   Configuration A, the live mode: one model alone behind the resident server (gpt-oss-120b, Qwen3.5 or Nemotron, the
   visitor's choice). Measured on 21 Nov with gpt-oss-120b: about 64 s of generation per mini run, 2 min 46 s from
   upload to a selectable database, plus a one-time server start of about 5.5 min (Qwen3.5 131 s and Nemotron 40 s of
   generation, starts of about 6 min; table below). One model writes and judges, so this is not the paper's council.

       uv run python -m abiss_gateway --port 8765 --operator --council-server

   Configuration B, the paper's three-model council in process, with vLLM sleep level 1 (v4, since 2 Dec 2026: the
   pod's container has 512 GiB, and the three sleeping models hold about 440 GiB): each model loads once, then sleeps
   and wakes in seconds. The DataHealth_DBs mini run (2 databases, 36 candidates) took 30 min instead of 2 h 11 min
   (`notes/runs/20261202-sleep1-datahealth/TIMING.md`). After the import of its questions the job benchmarks the three
   systems on them (phase `benchmarking`, below), so the uploaded database also opens on Benchmarking and Four Modes.

       uv run python -m abiss_gateway --port 8765 --operator

   `--no-benchmark` ends each job at the import of its questions, as v3 did.

   Configuration B with the models preloaded (`--resident`, the booth's setting): the jobs' ABISS calls run in the
   resident worker of the pod (`abiss-live/worker`, `abiss_gateway/worker.py`), one process that loads the three models
   once and keeps them asleep between jobs, so that a job never loads a model. Start it before the doors open (it loads
   the three models in about 18 min, then reports `ready`); a job starts it otherwise, and waits for it:

       uv run python -m abiss_gateway.worker_ctl start     # then `status` until "ready"
       uv run python -m abiss_gateway --port 8765 --operator --resident

   Measured on 2 Dec 2026 with the models preloaded, upload to every screen (Benchmarking and Four Modes included):
   DataHealth_DBs 21 min 26 s (generation and validation 12.2 min, benchmark 5.6 min, the rest the gateway's sending,
   polls, downloads and imports); `notes/runs/20261202-resident/TIMING.md`. The worker holds the GPUs (about 12 GiB on
   each while all three sleep) and about 440 GiB of pinned host memory for as long as it lives: stop it with
   `worker_ctl stop` (the end-of-day cleanup stops it too); it ends by itself after 8 h without a job. A cancelled job
   ends the worker (a call into ABISS cannot be interrupted safely): the next job starts it again and waits for the
   18 min of the models' load. So does a job that fails with a model still awake (the worker checks ABISS's engines
   after every job, so that a second engine never starts beside one in use). A job without `--resident`, and the
   council server, stop a running worker first (it holds the GPUs and the pinned memory).

   The gateway's own share of a resident job (4 Dec 2026; about 2 min of a 16-min two-database job before, each call
   through the bridge costing about 4 s): the job's files (databases, protocol, machine file, run.sh, the worker's files
   when this gateway has not sent them yet) go in one tar.gz with the start of run.sh in one kernel call
   (`BridgePod.deliver`; 31 s to the worker's start before). run.sh goes on with the benchmark by itself as soon as the
   generation ends well (exit code 0, the end event "finished", at least one accepted question): the gateway sends
   `bench1/bench.sh` with the job, and run.sh becomes it (`exec`, so `run/pid` stays the handle on the job's group), while
   the gateway imports the questions and then adopts the running attempt (51 s between the two ABISS calls before). The
   poll that sees the benchmark end brings back its folder (`snapshot(archive=...)`, up to 1 MiB packed) and needs no
   stop of a group that is gone (35 s to Ready before). A cancel, or an import that fails, stops the chained benchmark
   with the job's group; a retry runs `bench2`.

   A smaller system under test, the visitor's choice (`--extra-system`, at the booth only, not in the paper): the upload
   dialog then offers Qwen2.5-7B-Instruct (one of the nine systems of the ABISS paper, `~/abiss-live/models/
   Qwen2.5-7B-Instruct`) besides the three models. A job that ticks it benchmarks four systems instead of three; the
   council and the simulated user stay the three models, and the 7B never writes or judges. The resident worker warms
   it too when its folder is on the pod (about 15 GiB more of pinned host memory, one more sleeping engine), so that
   the choice loads nothing; its dialogues open on Benchmarking and Four Modes beside the three others.

       uv run python -m abiss_gateway --port 8765 --operator --resident --extra-system

   Leave out `--operator` if nobody will edit `run.sh` or remove a finished database.
2. **Operator token.** With `--operator` the gateway prints one line at start: `Operator token (...): <token>`. Open
   the GUI as `http://127.0.0.1:8765/?operator=1`. The page asks for the token once per browser session (a prompt) and
   keeps it in `sessionStorage`. Only requests that carry it may send an edited `run.sh`, retry an edited job, stop the
   council server, remove a database whose benchmark is finished, or skip the visitor limits below. A wrong token is
   dropped, and the next opening of the upload dialog asks again. Visitors use the plain URL, without `?operator=1`.
3. **Host check.** The gateway answers only to the Host names `127.0.0.1` and `localhost` (and `--host`, plus any
   `--allowed-host <name>`). A request with another Host gets 400, which blocks DNS rebinding. An unsafe request (POST,
   DELETE) whose `Origin` is not the scheme, host and port it was sent to gets 403 (a page on another port of
   localhost is another site). JSON endpoints need `Content-Type: application/json` (415
   otherwise).
4. **GPU check.** On the pod (JupyterLab terminal), `nvidia-smi` shows both GPUs. Nothing else of ours should hold
   them: no `vllm` process, or the resident server alone in configuration A (`bash ~/abiss-live/server/serve.sh
   status`).

5. **Keep the pod awake.** JupyterLab stops an idle server, and a v4 job takes about an hour (generation and benchmark).
   On the pod: `cd ~/abiss-live && rm -f STOP_KEEPAWAKE && setsid nohup /opt/conda/bin/python3 keepawake.py >
   logs/keepawake.out 2>&1 < /dev/null &` (the conda python: the venv has no `websocket`). It keeps a kernel busy for at
   most 10 h; `touch ~/abiss-live/STOP_KEEPAWAKE` ends it within 30 s (remove the file before the next start).

What a visitor can queue (without the token): a run of any size (the presenter watches the booth), one queued or
running job per database, and at most 3 jobs waiting in the queue. Uploads: at most 3 visitors' uploads without a
job at once. When all three are taken, the oldest one older than 10 min is removed to make room; otherwise 429, with
the wait. Those uploads and the conversions in progress take at most 1 GiB (413). Any upload, the operator's too, is
refused while the disk would keep less than 2 GiB free (507). The gateway refuses with a one-line message, which the GUI
shows. A visitor's upload that never got a job is deleted after 15 min, the operator's after 2 h (swept at start and
every 2 min), and the GUI removes its pending upload on a reload or a closed tab (`pagehide`). The operator's uploads use
no visitor slot. A `.sql` upload with a view or a trigger is refused (the benchmark reads tables only). A database
whose benchmark is finished (READY, imported) can be removed by the operator only. Cancel and Remove in the GUI ask for
a confirmation.

Each job's ABISS call runs under `timeout --foreground`: 6 h in process, 30 min in the live mode (a collection gets a
third more per extra database, at most twice; see Upload formats). `ABISS_JOB_TIMEOUT_S` in `env.sh` overrides it. A job that hits the limit fails with "The run took longer than its time limit and was
stopped". When a job ends (ready, failed or cancelled), the gateway stops what is left of its process group on the pod.
The next job starts only once that group is gone (at most 10 min): a retry, a remove or the end-of-day cleanup keeps
the pod folder of a job whose group lives on (its `run/pid` is the handle) and removes it once the group is gone. An
import whose run folder is gone from the pod fails with "The run's files are no longer on the pod" (Retry then runs
again), and an import can be cancelled; Retry of an import cancelled that way imports the same run again.

**The benchmark of a job (v4).** After the import of its questions, a job of the three-model council in process
(not the live mode: the simulated user of the benchmark is the council of three) with at least one accepted question
runs `bench<n>/bench.sh` in its pod folder: ABISS `do_interaction.py` with the paper's protocol
(`configs/paper/benchmark_*.toml`: the three-model simulated user, the four category modes, three clarification turns,
the same budgets and seed) on every accepted question (no balancing), the three systems under test being the council's
own models (they share its engines, sleep level 1). Meanwhile the database is open on Generate and Validate and Results,
and greyed "benchmarking" on Benchmarking and Four Modes; the toast says "questions ready, benchmark running", then
"is ready" when the dialogues are imported (`npm run import:run -- --benchmark <bench>/results --upload`, which changes
only the databases of those dialogues). The benchmark starts only once the job's last process group is gone (at most
10 min, else it fails). A failed or cancelled benchmark keeps the questions in the demo: Retry runs the benchmark alone
again in a new folder `bench<n+1>/` (or imports the same one again when it had finished on the pod). Its time limit is
6 h. The download of the database (or of the collection) then holds `dialogues/` with the result and tracking files
of the three systems.

**Stop the council server** (configuration A, or before handing the GPUs back): `POST /api/council-server/stop` from
the operator page (refused while a job is active). With the gateway stopped, run `uv run python -m
abiss_gateway.server_ctl stop`. On the pod, run `bash ~/abiss-live/server/serve.sh stop`. Its watchdog also stops it
after 15 min without a job.

**End of day.** Stop the gateway (Ctrl-C), then:

    uv run python -m abiss_gateway.cleanup --end-of-day --keep healthtech_toy --keep datahealth_dbs

This removes every uploaded database except those named with `--keep`, on the laptop and on the pod. That covers their
jobs, their questions in the demo data, their upload folders and downloads, and `abiss-live/jobs/<id>/` on the pod.
The command then stops the council server. `healthtech_toy` is the plan-B database; keep it, or leave out `--keep` to
remove everything. A collection (a `.zip` of several databases) is kept, or removed, whole by its name: `--keep toys`. The command refuses while a gateway answers on `--port` (8765). If the pod cannot be reached, the
pod copies stay and the command says so; run it again once the bridge is back. Removing a database in the GUI also
removes its jobs' folders on the pod (best effort).

## Council profiles (`--council light`)

The council is the three models that write the questions, validate them, play the simulated user and are the systems
under test of the benchmark. `--council paper` (the default) is the paper's three, and nothing changes without the
option. `--council light` gives the uploads a lighter, faster council: `gemma-4-26B-A4B-it`, `Qwen3.6-35B-A3B-FP8` and
`Inkling-2-Mini` (Gemma 4, Qwen3.6, Inkling 2 Mini on screen). The profiles live in one place, `jobs.COUNCILS`.

    uv run python -m abiss_gateway.worker_ctl start --council light [--tensor-parallel 4]
    uv run python -m abiss_gateway --port 8765 --operator --resident --council light [--tensor-parallel 4]

- **What it changes.** The models that `/api/settings` offers, and those of each new job. Its `protocol.toml` and
  `benchmark.toml` take their sampling from `abiss/configs/sampling_light.json` instead of `sampling.json`. The job
  still benchmarks after its generation, with the three light models as the simulated user and the systems under test.
- **Its own Python.** Inkling 2 Mini needs a vLLM nightly (0.35.0 or later); the paper's runs use vLLM 0.32.0 in
  `~/abiss-live/.venv`. A light job's `run.sh` and `bench.sh` call `~/abiss-live/.venv-light/bin/python`, and
  `worker.sh` starts the worker with it (`council.json` names the environment: `"venv": ".venv-light"`). `env.sh` is
  the same for both. The paper's scripts keep `.venv`.
- **The resident worker.** With `--resident`, the worker warms the three light models and keeps all three awake: none
  sleeps or wakes between two uses, so `--two-awake` is not needed. `awake.json` lists the three, and
  `engine_overrides.json` gives each its share of every GPU (0.30, 0.26 and 0.22: weights of about 24, 17.5 and 9.5 GiB
  per GPU at tensor parallel 2, the rest KV cache). The gateway also writes `council.json` (the models that `worker.py`
  warms, and its Python environment). Without `--resident`, a job's own ABISS call loads the three in turn at sleep level 1, with 0.85 of the GPUs
  each, as the paper's council does.
- **Switching council.** Give `worker_ctl` the same `--council` and `--tensor-parallel` as the gateway. If a worker is
  already running with other models or other engine settings, `worker.sh start` stops it and starts it again; the next
  job pays the warm-up.
- **`--tensor-parallel 4`** (the booth server's four GPUs) sets `tensor_parallel_size` in the jobs' and the worker's
  machine files. It applies only when given; without it the size is 2.
- **What stays.** The demo's stored runs keep the paper's council. A job queued under one council and run after a
  restart with the other gets its own models' files, but the worker is warmed for the new council and the job's
  machine file follows the new start's `--two-awake` setting. Let the queue empty, or remove its jobs, before you switch.
  The live mode (`--council-server`) and the smaller system
  (`--extra-system`) work with the paper's council only, and the gateway refuses them with `--council light` at start.
- **On the pod.** Each light model's weights must be in `~/abiss-live/models/<folder>` (the three folder names above),
  `~/abiss-live/abiss/configs/sampling_light.json` must exist, and `~/abiss-live/.venv-light` must hold ABISS's
  dependencies with the vLLM nightly.

### The booth's council (`--council light-gptoss-q`)

The booth's runs (5-6 Dec 2026) use the profile `light-gptoss-q`: `gemma-4-26B-A4B-it`, `Qwen3.6-35B-A3B-FP8` and
`gpt-oss-20b` (Gemma 4, Qwen3.6, GPT-OSS-20B on screen), all three awake at tensor parallel 1: Qwen3.6 alone on GPU 0
with its MTP speculative decoding (share 0.85), Gemma 4 and gpt-oss-20b together on GPU 1 (0.48 and 0.40). It needs the
same `.venv-light` and `sampling_light.json` as `light`, and ABISS at the demo's commit (the `abiss/` folder of the
public repository, `abiss/DEMO_CHANGES.md`). The default stays `--council paper`; start the booth with:

    uv run python -m abiss_gateway.worker_ctl start --council light-gptoss-q
    uv run python -m abiss_gateway --port 8765 --operator --resident --council light-gptoss-q

With every engine awake, the worker asks the three models at once (`ABISS_PARALLEL_MODELS=1`, set by the worker). For
times like the booth's, also export `ABISS_PARALLEL_STAGES=1` (validation stages 3 to 10 at once) and
`ABISS_PARALLEL_BENCH=1` (the benchmark's phases overlapped) in `env.sh` on the GPU server. Measured on two H200 GPUs with the worker
warm, for the example upload `toy_db/exports/nexora.zip` (DataHealth_DBs, two databases): first candidates within a
minute of the upload, dialogues on every screen after 2.6 to 3.9 min; with three uploads at once, the third had its
dialogues within 9 min. The other profiles (`light`, `light-fast`, `light-nemotron`, `light-gptoss`, `light-fast-q`,
`light-mirror`) are the variants measured on the way there; the profiles live in `jobs.COUNCILS`.

## Upload formats

One database: a `.sqlite`/`.db`/`.sqlite3` file, a `.sql` dump (SQLite, MySQL or PostgreSQL), a `.csv` (one table), an
`.xlsx` (one table per sheet), or a `.zip` of one of these. It takes the name typed in the dialog. ABISS reads
`<root>/<db>/<db>.sqlite` (ABISS `docs/guides/ADD_DATASET.md`), so the gateway converts every format to that.

**A collection** (as BIRD and Spider are) is a `.zip` with two databases or more. The databases of an archive are, in
this order:

1. if the archive holds any SQLite file (`.sqlite`, `.db`, `.sqlite3`): exactly its SQLite files, each named after its
   file. Everything else is not read and is named in one warning line: BIRD's `dev.sql`, `dev.json`,
   `dev_tables.json`, and Spider's `schema.sql`, `dev_gold.sql`, `train_gold.sql`, `tables.json`, CSV files, and so on.
   BIRD's `<db>/database_description/*.csv` still goes beside its SQLite file, where ABISS reads the column descriptions
   (the run records their hash, `column_descriptions_sha256`).
2. else, if it holds `.sql` dumps: each dump, named after its file;
3. else (CSV, or XLSX when there is no CSV): two or more **sibling** folders of tables with no table above them are a
   collection, one folder one database named after the folder. Any other layout is **one** database of all the tables,
   as before the collections (CSV files at the top, one folder, a folder inside another).

An archive holds at most 10 000 files, and the databases are counted before anything is converted. For example:

    toys.zip
    ├── bikeshare_toy/                 one database, bikeshare_toy
    │   └── bikeshare_toy.sqlite
    ├── healthtech_toy/                BIRD's layout: one database, healthtech_toy, with its descriptions
    │   ├── healthtech_toy.sqlite
    │   └── database_description/employees.csv ...
    └── dev.json                       not read (named in the warning)

The name typed in the dialog is the collection's. It can never be `uploaded` (in any case), the name of a collection
or a database of the demo, or that of a dataset of the paper results. Each database keeps its file or folder name,
cleaned as the dialog cleans a file name (lowercase, accents dropped, other characters to `_`, a leading digit gets
`db_`). Two databases with the same name, a name that cannot be cleaned ("Database 'x/x.sqlite': ..."), or one database
that does not convert ("Database 'shop' cannot be converted: ...") refuse the whole upload in one line that names it.

- **Limits.** A visitor's `.zip` holds at most 5 databases (`--max-upload-databases N`, at least 1). The operator has
  no such limit. The databases of an archive share one budget: 512 MiB of databases and 30 s of conversion together
  (the limits of one `.sql` dump before; a lone `.sql` file has the same budget, and `--max-upload-mb` raises it for
  both). The 30 s interrupt a `.sql` dump only: a SQLite copy, a CSV or an XLSX conversion is checked when it ends,
  before the next database starts, so its own time is bounded by the unpacked-size and entry caps, not by the 30 s. Any
  upload is at most 200 MB, 200 MiB once unpacked (`--max-upload-mb`, see below). The candidate cap of a visitor (24) counts every database: the mini run of the in-process council (12
  candidates) on two databases is 24, and on three it is refused.
- **Time limit.** The ABISS call of a collection gets a third more of its backend's limit for each database after the
  first, at most twice: in the live mode 30, 40, 50, then 60 min; in process 6, 8, 10, then 12 h. `ABISS_JOB_TIMEOUT_S`
  overrides it.
- **One job, one ABISS call.** The job's `run.sh` passes `--db_ids` with every database and one checkpoint folder,
  `run/intermediate/`, where ABISS mixes their checkpoints (as the measured run `notes/runs/exp-resident-multidb`). The
  import splits the run per `db_id`: the collection is a collection of its own in the demo, beside BIRD, Spider and
  Uploaded, and its databases are `<collection>.<db>` in the demo data (named `<db>`, so an uploaded `financial` never
  meets BIRD › financial); the menu shows `<collection> › <db>`. On the pod and in the downloads they keep their names.
  Every database of the run is imported, also one for which nothing was written (0 written, 0 accepted; Results says
  "No candidate was written for this database" and offers no download, the gateway would serve an empty benchmark).
  A run that wrote no candidate at all, for one database or a whole collection, fails its import.
- **Downloads.** `api/export/<collection>.<db>.zip`: one database, as for a single upload (its README tells the run's
  backend, council, commit and date, and points to the collection's zip for the run's own files).
  `api/export/<collection>.zip`: the whole collection in ABISS's dataset layout, which runs with ABISS as it is:
  `databases/<db>/<db>.sqlite` (the dataset root), the run's `questions/` and `intermediate/`, `benchmark/<db>/`
  (readable JSON and CSV), and a README with the `do_interaction.py` and `do_question_generation.py` commands
  (`--db_root_path <folder>/databases --db_ids ...`, the run's own protocol from its manifest). The Results screen
  downloads it with "all databases" chosen.
- **Remove** in the panel removes the whole collection (databases, questions, downloads, the pod folder of its job).
- **Rehearsal.** `scripts/replay_run.sh` with `FIXTURE` set to `tests/fixtures/run_resident_multidb` replays the
  multi-database run for a `.zip` of `bikeshare_toy` and `healthtech_toy` (the e2e does).

## Run it locally with your own datasets

Whoever downloads the demo can upload a dataset of many databases on their own machine: run the gateway as the
operator, with a larger upload size, and open the GUI with `?operator=1` (the page asks for the token that the gateway
prints at start).

    cd ~/abiss-live/gateway
    uv run python -m abiss_gateway --port 8765 --operator --max-upload-mb 2000 [--council-server] [--pod local:<dir>]

    open "http://127.0.0.1:8765/?operator=1"

What blocks a visitor and what lifts it:

| limit | visitor (default) | how to lift it |
|---|---|---|
| databases per `.zip` | 5 | none for the operator (`--max-upload-databases N` for visitors) |
| candidates per job | 24 | none for the operator |
| uploads waiting for a run, their storage | 3, 1 GiB | none for the operator |
| upload size, unpacked size | 200 MB, 200 MiB | `--max-upload-mb N` (everyone) |
| databases of an upload, their conversion | 512 MiB, 30 s together (the time stops a `.sql` dump; other formats are checked between databases) | `--max-upload-mb N`: max(512 MiB, 3 N MiB), max(30 s, 30 s × N/200), for a lone file and an archive alike |
| files in an archive | 10 000 | fixed (BIRD's dev set is about 100 files) |

A subset of BIRD or Spider, as their releases lay it out, uploads as it is (zip the folders of the databases you want):

    cd bird/dev_20240627 && zip -r ~/bird_subset.zip dev_databases/financial dev_databases/california_schools dev.json
    cd spider && zip -r ~/spider_subset.zip database/concert_singer database/pets_1 dev_gold.sql tables.json

The first gives the collection's two databases with their column descriptions; `dev.json`, `dev_gold.sql` and
`tables.json` are not read (one warning line). Name the upload, say `bird_dev`, and start the run: one job, one ABISS
call with `--db_ids california_schools financial`. Whole releases are larger than any sensible upload. Upload the
databases you need, or run ABISS on them directly (ABISS `docs/guides/ADD_DATASET.md`).

## Re-importing a job

A job whose import failed (`failed`, "Import failed: ...") keeps its downloaded run in `state/jobs/<id>/run`. After the
importer is fixed, import that run again without repeating the pod run. Stop the gateway first:

    uv run python -m abiss_gateway.reimport <job_id> [--port 8765] [--state-dir state] [--data-dir ../demo-gui-v3/data] \
        [--gui-dir ../demo-gui-v3]

With the gateway running, Retry in the GUI does the same for a job that failed after its generation finished (download
or import). It imports the same job again and does not start a new run on the pod. Only a failed generation runs again
as a new job.

Only a `failed` or `ready` job is accepted. It refuses while `http://127.0.0.1:<port>/api/health` answers. It runs the gateway's own import and download build on the
run folder (database: the job's own `db/`, the file that was sent to the pod), and on success sets the job to `ready` in `jobs.json`
(atomic write, message `Ready`). On failure nothing is changed and the error is printed. Start the gateway afterwards.

## Resident council server (live mode)

`--council-server` (off by default) is the live mode. Each job has exactly one model, and that model writes the
questions and is the only judge. It runs behind a resident `vllm serve` on the pod, which ABISS reaches with
`--council_backend openai_compatible`. The default stays the paper's three-model council in process: each stage loads
its models in its own vLLM engine. The three models cannot be resident together, because their weights (61 + 119 +
120 GiB) do not fit in 2 × 141 GB.

Measured on the pod (21 Nov, bikeshare_toy, mini settings, `notes/runs/exp-resident-0550`, `-qwen35`, `-nemotron`;
server starts with warm caches):

| | gpt-oss-120b | Qwen3.5-122B-A10B-FP8 | Nemotron-3-Super-120B-A12B-FP8 |
|---|---|---|---|
| in process (run.sh of the default mode) | 40 min, 93% of it in 9 model loads | | |
| resident server: start, once | 322 s | 381 s | 370 s |
| resident server: the whole generation | **64 s** | **131 s** | **40 s** |
| candidates written / kept | 4 / 3 | 4 / 2 | 4 / 2 |

A cold first start (empty caches) can add a one-off FlashInfer JIT of about 25 min (seen with Qwen3.5).

    uv run python -m abiss_gateway --port 8765 --council-server [--operator]

- **Settings.** `/api/health` and `/api/settings` say `council_server: true`, and the three models are offered
  (`jobs.LIVE_MODELS`). The GUI shows them as a single choice, with "Live mode: one model writes and judges (the
  paper's council has three)". A job with more than one model, or with an unknown one, is refused. In process, a council is one model
  or all three ("One model or the full council of three"), because a two-model council was never run.
- **run.sh** of a job first calls `abiss-live/server/serve.sh start <model>`. The gateway uploads `serve.sh` with every
  job of this mode, and it lives at `abiss_gateway/serve.sh` here. run.sh then waits for `/v1/models` to list the model,
  for at most 35 min (`ABISS_SERVER_WAIT_S`, default 2100 s: warm starts take about 6.3 min, and a cold first start
  may hold the one-off ~25 min JIT). If the server never answers, run.sh stops it and fails the job with one line.
  Meanwhile the job shows "Starting the council server (about 6 min when it is not up yet, longer the first time)". Then ABISS runs with `--council_backend
  openai_compatible --api_base_url http://127.0.0.1:<port>/v1`. run.sh writes `abiss-live/server/last_used` at its
  start, every minute while it runs and at its end.
- **serve.sh** starts `vllm serve` detached, in its own session, bound to 127.0.0.1 only, on port 8011
  (`ABISS_SERVER_PORT`). It writes `server/run/pid`, `model`, `port`, `started` and `logs/server.log`. It is idempotent:
  a server that is up with the same model is reused, and one that is up with another model is stopped first. For
  gpt-oss-120b it uses the flags of the measured recipe (`exp.sh`). For Qwen3.5 and Nemotron it holds ABISS's
  `MODEL_ENGINE_SETTINGS` translated to `vllm serve` flags, run unchanged on the pod (`notes/runs/exp-resident-qwen35`,
  `-nemotron`). All three are in `MEASURED_MODELS`; a model outside it would need `ABISS_SERVER_UNMEASURED_MODELS=1`.
- **Idle shutdown on the pod**, needing neither the Mac nor the bridge: a watchdog started by serve.sh stops the server
  when `last_used` is older than 15 min (`ABISS_SERVER_IDLE_S`, so the GPUs go back to the colleagues). It also stops
  the server after 10 h in any case (`ABISS_SERVER_MAX_S`). It ends when the server's group is gone.
- **Exclusion.** The run.sh of the in-process mode stops a resident server before it loads its own models. It stops
  the server first; it does not fail.
- **Stop by hand.** `POST /api/council-server/stop` (operator mode only; refused while a job is active) while the
  gateway runs, or with the gateway stopped (a second bridge client next to a running gateway is untried):

      uv run python -m abiss_gateway.server_ctl status|stop [--pod bridge|local:<dir>]

  On the pod itself, run `bash ~/abiss-live/server/serve.sh status|stop`.
- **Records.** jobs.json records each job's `backend` (`in_process` or `council_server`). The export README names the
  backend ("one-model council behind a resident vLLM server (openai_compatible)") and the run's own writer and judge.
  It points to ABISS `docs/guides/API_BACKENDS.md`, section "What differs from the paper's systems": an API council's
  questions do not follow the paper's generation.
- **Download.** The README of the zip gives the run's date and the ABISS commit, which run.sh records in
  `run/abiss_commit.txt`. `abiss_native/` holds the run's `questions/` and `intermediate/` and a `usage_summary.json`
  (calls, tokens and seconds per stage and model). It leaves out the logs, the pid, the traces and the raw usage log,
  which hold the pod's paths. An upload with no imported run cannot be downloaded (409).
