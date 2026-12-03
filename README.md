# ABISS demo: interactive evaluation of Text-to-SQL agents on ambiguous and unanswerable questions

This repository holds the demonstration of ABISS for the ICDE 2027 demonstrations track. ABISS builds a Text-to-SQL
benchmark of answerable, ambiguous and unanswerable questions from a relational database, validates each candidate question
in ten stages judged mostly by a council of three LLMs, and evaluates Text-to-SQL systems in dialogues with a simulated user.
ABISS itself: https://github.com/giosullutrone/ABISS-Evaluating-Text-to-SQL-Systems-Through-Agent-Interaction.

Video: https://youtu.be/VQ-bAzAczs4

## What is here

| Folder | What it is |
|---|---|
| `demo-gui-v3/` | the web application (React, Vite): Overview (upload), Generate & Validate, Benchmarking, Four Modes, Results; its data in `demo-gui-v3/data/` |
| `gateway/` | the Python gateway: converts an uploaded database to SQLite, runs ABISS on a GPU server, imports the run, serves the GUI and the downloads |
| `toy_db/` | small fictional databases used to try the upload, in every accepted format |

The screens share one selection (collection, database, subcategory, style, difficulty, question), made by clicking the parts
of the sentence at the top of each screen. They show the stored runs of the ABISS paper (the 11 BIRD and 11 Spider databases:
10,296 candidate questions, and 24,648 dialogues of three systems under test in the four category modes) and the runs of
uploaded databases, replayed step by step.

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
inferred), or a `.zip` of them. For each upload it runs ABISS's generation and validation with the three-model council and
then the interactive evaluation of the three systems in the four category modes, on a GPU server that it reaches through a
JupyterLab bridge, and imports questions and dialogues so that the uploaded database opens on every screen. With
`--resident`, the three models stay loaded (asleep, vLLM sleep mode) in one process on the server between uploads. On two
H200 GPUs, the two-database example `toy_db/exports/nexora.zip` (24 candidates) showed its questions 14 min after the upload
and its dialogues 21 min after. See `gateway/README.md` for the setup, the runbook and the measurements.

```bash
cd gateway
uv run pytest -q
uv run python -m abiss_gateway.worker_ctl start          # load the three models once on the GPU server
uv run python -m abiss_gateway --port 8765 --resident     # then open http://127.0.0.1:8765
```

The gateway reaches the server through a JupyterLab bridge (`ABISS_BRIDGE_DIR`), and expects on the server an ABISS checkout,
its virtual environment, the three models and `env.sh` under `~/abiss-live` (`gateway/README.md`).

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
