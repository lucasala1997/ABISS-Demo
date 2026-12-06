# ABISS demo: interactive evaluation of Text-to-SQL agents on ambiguous and unanswerable questions

This repository holds the demonstration of ABISS for the ICDE 2027 demonstrations track. ABISS builds a Text-to-SQL
benchmark of answerable, ambiguous and unanswerable questions from a relational database, validates each candidate question
in ten stages judged mostly by a council of three LLMs, and evaluates Text-to-SQL systems in dialogues with a simulated user
played by the same council. The demo shows the paper's stored runs and lets a visitor upload a database of their own and
follow its run, from the first candidate questions to the dialogues of the systems under test.

Video: https://youtu.be/VQ-bAzAczs4

## What is here

| Folder | What it is |
|---|---|
| `demo-gui-v3/` | the web application (React, Vite): Overview (upload), Generate & Validate, Benchmarking, Four Modes, Results; its data in `demo-gui-v3/data/` |
| `gateway/` | the Python gateway: converts an uploaded database to SQLite, runs ABISS on a GPU server, imports the run, serves the GUI and the downloads |
| `abiss/` | the ABISS code that the demo runs: a copy of the original repository with the demo's changes (`abiss/DEMO_CHANGES.md`) |
| `toy_db/` | small fictional databases used to try the upload, in every accepted format |

The screens share one selection (collection, database, subcategory, style, difficulty, question), made by clicking the parts
of the sentence at the top of each screen.

## Two councils: the paper's stored runs and the booth's uploads

**The stored runs of the paper.** The 11 BIRD and 11 Spider databases (22): 10,296 candidate questions generated and
validated by the paper's council (GPT-OSS-120B, Qwen3.5-122B-A10B and Nemotron 3 Super 120B-A12B), and the benchmark of
ten systems under test in the four category modes, 82,160 dialogues on 2,054 NLQ objects. They open on every screen
without a GPU.

**The booth's council.** An upload at the booth runs with three smaller LLMs, so that a visitor sees the result while
standing at the booth: Gemma 4 26B-A4B, Qwen3.6-35B-A3B (FP8) and gpt-oss-20b (the gateway's council profile
`light-gptoss-q`). They stay loaded together on two GPUs, and play every role of the paper's council: writers,
validators, simulated user and, in the benchmark of the upload, systems under test. The pipeline, its prompts and its
decision rules are the paper's; the models are not, so an upload's decisions are similar to, not the same as, those that
the paper's council would take. The stored runs above all come from the paper's council.

Measured on two H200 GPUs with the models loaded, for the example upload `toy_db/exports/nexora.zip` (the collection
DataHealth_DBs, two databases): the first candidate questions appear within a minute of the upload, and the dialogues
of the benchmark after 2.6 to 3.9 minutes. With three uploads at once, the third visitor had their dialogues within
9 minutes.

## Run the screens without a GPU

You need Node.js 20 or later.

```bash
cd demo-gui-v3
npm ci
npm run dev        # http://localhost:5173
npm run build      # static build in demo-gui-v3/dist/, with the data copied into dist/data/
```

Without the gateway the application is a replay of the stored runs (and of the uploaded example `DataHealth_DBs`).

## Upload a database (gateway and GPU server)

The gateway (`gateway/`, Python 3.11, `uv`) accepts SQLite files, SQL dumps, CSV and Excel files (column types and keys are
inferred), or a `.zip` of them. For each upload it runs ABISS's generation and validation, then the interactive
evaluation in the four category modes, on a GPU server that it reaches through a JupyterLab bridge (`ABISS_BRIDGE_DIR`),
and imports questions and dialogues so that the uploaded database opens on every screen. With `--resident`, the
council's models stay loaded in one process on the server between uploads.

The booth's setting, with the light council:

```bash
cd gateway
uv run pytest -q
uv run python -m abiss_gateway.worker_ctl start --council light-gptoss-q              # load the three models once
uv run python -m abiss_gateway --port 8765 --resident --council light-gptoss-q        # then open http://127.0.0.1:8765
```

Without `--council` the gateway runs the paper's council (`--council paper`, the default): three models of about
120B parameters that take turns on the GPUs with vLLM's sleep mode, so an upload takes several times longer.
Give `worker_ctl` the same `--council` as the gateway.

On the GPU server the gateway expects, under `~/abiss-live`: the ABISS code (this repository's `abiss/`) in
`~/abiss-live/abiss`, its virtual environments (`.venv` with vLLM 0.32.0 for the paper's council, `.venv-light` with a
newer vLLM for the light councils), the models in `~/abiss-live/models/<folder>`, and `env.sh`. The worker sets
`ABISS_PARALLEL_MODELS=1` itself when every model stays loaded; for times like the booth's, also export
`ABISS_PARALLEL_STAGES=1` and `ABISS_PARALLEL_BENCH=1` in `env.sh` (`abiss/DEMO_CHANGES.md` explains the three switches).
`gateway/README.md` has the setup, the council profiles, the runbook and the measurements.

## The ABISS code

`abiss/` is a copy of ABISS (MIT License, kept in `abiss/LICENSE`). The original code and data are at
https://github.com/giosullutrone/ABISS-Evaluating-Text-to-SQL-Systems-Through-Agent-Interaction. The copy starts from the
ABISS code of 20 Nov 2026 and adds the demo's changes, listed in `abiss/DEMO_CHANGES.md`: they make the pipeline faster
and add the booth council's model entries and sampling values, without changing prompts or decision rules.

## Citation

```bibtex
@inproceedings{sullutrone2027abiss,
  title     = {{ABISS}: Evaluating Text-to-{SQL} Systems Through Agent Interaction},
  author    = {Sullutrone, Giovanni and Sala, Luca and Aftar, Sania and Koutrika, Georgia and Bergamaschi, Sonia},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027},
  note      = {To appear. arXiv:2607.23340}
}
```
