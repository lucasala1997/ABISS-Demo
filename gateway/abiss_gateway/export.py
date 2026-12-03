"""Export of one database's benchmark: README, questions (json/csv), validation trace, database, native run; and of a
whole uploaded collection, in ABISS's dataset layout (build_collection_export)."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from datetime import date, datetime
from pathlib import Path

from .council_server import DIFFERENCES_DOC, backend_of_run
from .jobs import BACKEND_LABELS, BACKEND_SERVER, member_id

QUESTION_COLUMNS = [
    "id", "meaning", "nlq", "type", "subcategory", "style", "difficulty", "evidence", "gt_sql",
    "hidden_knowledge", "feedback", "writer", "outcome", "rejected_at_stage",
]


def run_date(run_dir: Path) -> str:
    """The day the run ended, as '21 Nov 2026': the time of the last event of its usage log (UTC),
    else today. Taken from the run, so that a second import on another day writes the same text."""
    usage = Path(run_dir) / "usage.jsonl"
    day: date | None = None
    if usage.is_file():
        for line in reversed(usage.read_text(encoding="utf-8", errors="replace").splitlines()):
            try:
                day = datetime.fromisoformat(json.loads(line)["time"]).date()
                break
            except (ValueError, KeyError, TypeError):
                continue
    day = day or date.today()
    return f"{day.day} {day:%b %Y}"


def run_commit(run_dir: Path | None) -> str | None:
    """The ABISS commit that run.sh recorded in run/abiss_commit.txt (git rev-parse HEAD), None without one."""
    f = Path(run_dir) / "abiss_commit.txt" if run_dir else None
    if f is None or not f.is_file():
        return None
    text = f.read_text(encoding="utf-8", errors="replace").strip()
    return text if re.fullmatch(r"[0-9a-f]{7,64}", text) else None


# abiss_native/: the run's own data (the questions, the checkpoints of validation) and a summary of its usage log;
# not its logs, pid, traces or raw usage log, which hold the pod's paths and process ids
NATIVE_DIRS = ("questions", "intermediate")
# dialogues/: the benchmark of the run (gateway v4), bench<n>/ of the job: one result file and one council tracking file
# per system under test (results/), its protocol (benchmark.toml) and a summary of its usage log
DIALOGUES = "dialogues"


def _bench_results(bench_dir: Path | None) -> list[Path]:
    results = Path(bench_dir) / "results" if bench_dir else None
    return sorted(p for p in results.glob("*.json") if p.is_file() and not p.is_symlink()) if results and results.is_dir() else []


def _dialogues_readme(files: list[Path]) -> str:
    systems = sorted(p.stem for p in files if not p.stem.endswith("_council_tracking"))
    return "\n".join([
        "", "## Dialogues", "",
        f"The systems under test ({', '.join(systems)}) were benchmarked on the accepted questions with ABISS "
        "`do_interaction.py`: each question in the four category modes (Ground Truth, Predicted, Taxonomy-Only, "
        "Taxonomy-Free), with the three-model simulated user and at most three clarification questions before the final "
        "turn, as in the paper.", "",
        f"- `{DIALOGUES}/results/<system>.json`: the dialogues of a system and their scores (EX, feedback accuracy); "
        f"`{DIALOGUES}/results/<system>_council_tracking.json`: the votes of the simulated user and of the feedback "
        "graders (ABISS `docs/OUTPUTS.md`).",
        f"- `{DIALOGUES}/benchmark.toml`: the protocol of the benchmark; `{DIALOGUES}/{USAGE_SUMMARY}`: calls, tokens and "
        "seconds per step and model.",
    ]) + "\n"


def _write_dialogues(zf: zipfile.ZipFile, bench_dir: Path, files: list[Path]) -> None:
    for p in files:
        zf.write(p, f"{DIALOGUES}/results/{p.name}")
    protocol = Path(bench_dir) / "benchmark.toml"
    if protocol.is_file():
        zf.write(protocol, f"{DIALOGUES}/benchmark.toml")
    zf.writestr(f"{DIALOGUES}/{USAGE_SUMMARY}", json.dumps(usage_summary(Path(bench_dir)), indent=1))
USAGE_SUMMARY = "usage_summary.json"


def usage_summary(run_dir: Path) -> dict:
    """Per stage and model (folder name only): calls, tokens and seconds of the generate events, model loads; the
    outcome of the end event and the first and last times."""
    stages: dict[str, dict[str, dict]] = {}
    out: dict = {"outcome": None, "started": None, "ended": None, "stages": stages}
    usage = Path(run_dir) / "usage.jsonl"
    if not usage.is_file():
        return out
    for line in usage.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if not isinstance(e, dict):
            continue
        if isinstance(e.get("time"), str):
            out["started"] = out["started"] or e["time"]
            out["ended"] = e["time"]
        if e.get("event") == "end":
            out["outcome"] = e.get("outcome")
        if e.get("event") not in ("generate", "load", "connect") or not isinstance(e.get("stage"), str):
            continue
        model = str(e.get("model") or "").rstrip("/").rsplit("/", 1)[-1] or "unknown"
        row = stages.setdefault(e["stage"], {}).setdefault(model, {
            "calls": 0, "input_tokens": 0, "output_tokens": 0, "generate_s": 0.0, "loads": 0, "load_s": 0.0})
        num = lambda k: e.get(k) if isinstance(e.get(k), (int, float)) and not isinstance(e.get(k), bool) else 0  # noqa: E731
        if e["event"] == "generate":
            row["calls"] += 1
            row["input_tokens"] += num("input_tokens")
            row["output_tokens"] += num("output_tokens")
            row["generate_s"] = round(row["generate_s"] + num("elapsed_s"), 3)
        elif e["event"] == "load":
            row["loads"] += 1
            row["load_s"] = round(row["load_s"] + num("elapsed_s"), 3)
    return out


def _load_questions(db_id: str, data_dir: Path) -> list[dict]:
    """Candidates of the database from the detail files, in file order, restricted to the index when it lists them."""
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    indexed = {r["id"] for r in demo.get("question_index", []) if r.get("db_id") == db_id}
    out: list[dict] = []
    for path in sorted((data_dir / "questions").glob(f"*/{db_id}/*.json")):
        for q in json.loads(path.read_text(encoding="utf-8")).get("questions", []):
            if not indexed or q["id"] in indexed:
                out.append(q)
    return out


def _csv_bytes(header: list[str], rows: list[dict]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=header, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _questions_csv(qs: list[dict]) -> bytes:
    rows = []
    for q in qs:
        for i, m in enumerate(q["meanings"]):
            rows.append({
                "id": q["id"], "meaning": i, "nlq": q["nlq"], "type": q["type"], "subcategory": q["subcategory"],
                "style": q["style"], "difficulty": m.get("difficulty") or q.get("requested_difficulty", ""),
                "evidence": " | ".join(q.get("evidence", [])), "gt_sql": m.get("gt_sql") or "",
                "hidden_knowledge": m.get("hidden_knowledge") or "", "feedback": m.get("feedback") or "",
                "writer": q.get("generator_model") or "", "outcome": q["outcome"],
                "rejected_at_stage": q.get("rejected_at_stage", "") if q["outcome"] == "rejected" else "",
            })
    return _csv_bytes(QUESTION_COLUMNS, rows)


def _questions_json(qs: list[dict]) -> bytes:
    out = []
    for q in qs:
        if q["outcome"] != "accepted":
            continue
        out.append({
            "id": q["id"], "nlq": q["nlq"], "type": q["type"], "subcategory": q["subcategory"], "style": q["style"],
            "difficulty": q["meanings"][0].get("difficulty") or q.get("requested_difficulty"),
            "evidence": q.get("evidence", []),
            "meanings": [
                {"gt_sql": m.get("gt_sql"), "hidden_knowledge": m.get("hidden_knowledge"), "feedback": m.get("feedback")}
                for m in q["meanings"]
            ],
            "writer": q.get("generator_model"),
        })
    return json.dumps(out, indent=2, ensure_ascii=False).encode("utf-8")


def _validation_csv(qs: list[dict], stage_names: dict[int, str], council: list[str]) -> bytes:
    for q in qs:  # models seen in votes but not in the council list still get a column
        for s in q.get("validation", []):
            for c in s.get("checks", []):
                for v in c.get("votes", []):
                    if v["model"] not in council:
                        council.append(v["model"])
    header = ["candidate_id", "stage", "stage_name", "outcome"] + [f"vote_{m}" for m in council] + ["reason"]
    rows = []
    for q in qs:
        for s in q.get("validation", []):
            if s["outcome"] in ("skipped", "unreached"):
                continue
            row = {"candidate_id": q["id"], "stage": s["stage"], "stage_name": stage_names.get(s["stage"], ""), "outcome": s["outcome"]}
            for m in council:
                row[f"vote_{m}"] = "/".join(v["vote"] for c in s["checks"] for v in c["votes"] if v["model"] == m)
            row["reason"] = " | ".join(r for c in s["checks"] for r in c.get("reasons", []))
            rows.append(row)
    return _csv_bytes(header, rows)


def _find_db(db_id: str, db_dir: Path) -> tuple[Path, Path | None] | None:
    for base in (db_dir, db_dir / db_id):
        f = base / f"{db_id}.sqlite"
        if f.is_file():
            desc = base / "database_description"
            return f, desc if desc.is_dir() else None
    return None


# Where to get the databases of the public benchmarks that an export does not include
DATASET_SOURCES = {
    "bird": ("BIRD", "https://bird-bench.github.io/"),
    "spider": ("Spider", "https://yale-lily.github.io/spider"),
}


def _no_db_note(db_id: str, dataset: str | None) -> str:
    known = DATASET_SOURCES.get((dataset or "").lower())
    if known is None:
        return "- Note: the database file is not included in this export."
    name, url = known
    return (f"- Note: the database file is not included in this export. `{db_id}` is a database of {name}: "
            f"download {name} from its official page, {url}, and take `{db_id}/{db_id}.sqlite` from it.")


def _run_models(qs: list[dict]) -> tuple[list[str], list[str]]:
    """The writers of the candidates and the models that voted on them, in order of appearance."""
    writers = list(dict.fromkeys(q["generator_model"] for q in qs if q.get("generator_model")))
    voters = list(dict.fromkeys(v["model"] for q in qs for s in q.get("validation", []) for c in s.get("checks", [])
                                for v in c.get("votes", [])))
    return writers, voters or writers


def _readme(db_id: str, qs: list[dict], generators: list[str], council: list[str], commit: str | None, has_db: bool, has_native: bool,
            dataset: str | None = None, backend: str | None = None, day: str | None = None,
            collection: str | None = None, label: str | None = None) -> str:
    accepted = sum(q["outcome"] == "accepted" for q in qs)
    council_line = ", ".join(council) or "not recorded"
    if backend == BACKEND_SERVER and len(council) == 1:
        council_line += " (one model: it writes and is the only judge)"
    lines = [
        f"# ABISS benchmark for database `{label or db_id}`", "",
        "Questions generated and validated by ABISS (taxonomy-guided generation, 10 validation stages).", "",
        f"- Candidates: {len(qs)}; accepted: {accepted}; rejected: {len(qs) - accepted}",
        f"- ABISS commit: {commit or 'not recorded'}",
        *([f"- Run date: {day}"] if day else []),
        f"- Writer models: {', '.join(generators) or 'not recorded'}",
        f"- Validation council: {council_line}",
    ]
    if backend in BACKEND_LABELS:
        lines.append(f"- Council backend: {BACKEND_LABELS[backend]}")
    if backend == BACKEND_SERVER:
        lines += [
            "", "These questions do not follow the paper's generation: the paper's council has three models and runs "
            "each one in its own vLLM engine, while this run asked one model behind a resident vLLM server "
            "(`--council_backend openai_compatible`). How an API council differs from the paper's systems: ABISS "
            f"`{DIFFERENCES_DOC}` (section \"What differs from the paper's systems\").",
        ]
    lines += [
        "",
        "## Files", "",
        "- `questions.json`: accepted questions (nlq, type, subcategory, style, difficulty, evidence, meanings with gt_sql / hidden_knowledge / feedback, writer).",
        "- `questions.csv`: one row per question object (each meaning of an ambiguous question is a row), accepted and rejected, with `outcome` and `rejected_at_stage`.",
        "- `validation.csv`: one row per candidate and validation stage it went through, with each council model's vote and the reason.",
    ]
    if has_db:
        lines.append(f"- `database/{db_id}/`: the SQLite database (and its descriptions, if any).")
    else:
        lines.append(_no_db_note(db_id, dataset))
    if has_native:
        lines += ["- `abiss_native/`: the run's own question and tracking files (`questions/`, `intermediate/`) and "
                  f"`{USAGE_SUMMARY}` (calls, tokens and seconds per stage and model); rerun with `do_interaction.py`."]
    if collection:
        lines += ["", f"`{db_id}` is a database of the uploaded collection `{collection}`, whose databases were generated "
                  "in one ABISS run. The run's own files (its question file of every database, its checkpoints) are "
                  f"in the download of the whole collection, `{collection}_abiss_benchmark.zip`."]
    lines += ["", "## Rerun", "",
              f"Place `{db_id}.sqlite` under `<root>/{db_id}/` and run ABISS `do_question_generation.py` with `--db_ids {db_id}`."]
    return "\n".join(lines) + "\n"


def build_export(db_id: str, data_dir: Path, db_dir: Path, out_zip: Path, native_run_dir: Path | None = None, abiss_commit: str | None = None,
                 backend: str | None = None, *, name: str | None = None, collection: str | None = None,
                 label: str | None = None, bench_dir: Path | None = None) -> Path:
    """backend: the run's council backend (jobs.BACKEND_*); by default read from the native run's usage log, and not
    named without a native run. abiss_commit: by default the one the run recorded (run_commit); the run date comes from
    the native run's usage log. A run of the one-model council (BACKEND_SERVER) names its own models, not the demo's
    council.

    A database of an uploaded collection: db_id is its id in the demo (<collection>.<db>), name its own name (that of
    its file in db_dir, of its folder in the zip, of --db_ids), collection the collection's (its id). label: the name the
    visitor typed, for the README's title (the zip's file names keep the id). bench_dir: the job's downloaded benchmark
    (bench<n>/), whose result files go into dialogues/ (not for a database of a collection: they hold every database)."""
    name = name or db_id
    data_dir, db_dir, out_zip = Path(data_dir), Path(db_dir), Path(out_zip)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    models = demo.get("models", {})
    council = list(models.get("council", []))
    generators = list(models.get("generators", []))
    stage_names = {s["id"]: s["name"] for s in demo.get("validation_stages", [])}
    qs = _load_questions(db_id, data_dir)
    if backend is None and native_run_dir:
        backend = backend_of_run(Path(native_run_dir))
    if backend == BACKEND_SERVER and qs:
        generators, council = _run_models(qs)
    dataset = next((d.get("dataset") for d in demo.get("databases", []) if isinstance(d, dict) and d.get("id") == db_id), None)
    found = _find_db(name, db_dir) if db_dir.exists() else None
    native = Path(native_run_dir) if native_run_dir else None
    if abiss_commit is None:
        abiss_commit = run_commit(native)
    day = run_date(native) if native and native.is_dir() else None
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        # a database of a collection: the run's facts, but its own files are those of every database (the collection's zip)
        ship_native = native is not None and native.is_dir() and not collection
        dialogues = [] if collection else _bench_results(bench_dir)
        zf.writestr("README.md", _readme(name, qs, generators, council, abiss_commit, found is not None, ship_native, dataset,
                                         backend, day, collection, label) + (_dialogues_readme(dialogues) if dialogues else ""))
        if dialogues:
            _write_dialogues(zf, Path(bench_dir), dialogues)
        zf.writestr("questions.json", _questions_json(qs))
        zf.writestr("questions.csv", _questions_csv(qs))
        zf.writestr("validation.csv", _validation_csv(qs, stage_names, council))
        if found:
            f, desc = found
            zf.write(f, f"database/{name}/{name}.sqlite")
            if desc:
                for p in sorted(desc.rglob("*")):
                    if p.is_file():
                        zf.write(p, f"database/{name}/database_description/{p.relative_to(desc).as_posix()}")
        if ship_native:
            for sub in NATIVE_DIRS:
                for p in sorted((native / sub).rglob("*")):
                    if p.is_file() and not p.is_symlink():
                        zf.write(p, f"abiss_native/{p.relative_to(native).as_posix()}")
            zf.writestr(f"abiss_native/{USAGE_SUMMARY}", json.dumps(usage_summary(native), indent=1))
    return out_zip


def _run_settings(native: Path | None) -> dict:
    """The settings of the run's manifest (intermediate/generation_manifest.json), {} without one."""
    f = native / "intermediate" / "generation_manifest.json" if native else None
    try:
        settings = json.loads(f.read_text(encoding="utf-8")).get("settings") if f and f.is_file() else None
    except ValueError:
        settings = None
    return settings if isinstance(settings, dict) else {}


def _generation_flags(settings: dict) -> list[str]:
    """The flags of do_question_generation.py that repeat the run's protocol (its models, subcategories, styles,
    difficulties, samples, seed); the paper's single model when the run recorded none."""
    strs = lambda k: [str(x) for x in settings.get(k) or [] if isinstance(x, str)]  # noqa: E731
    models = [f"/models/{m.rstrip('/').rsplit('/', 1)[-1]}" for m in strs("generator_models")] or ["/models/gpt-oss-120b"]
    flags = [f"--model_names {' '.join(models)}"]
    cats = [c.removesuffix("Category") for c in strs("categories")]
    if cats:
        flags.append(f"--categories {' '.join(cats)}")
    line = ([f"--styles {' '.join(strs('styles'))}"] if strs("styles") else []) + \
        ([f"--difficulties {' '.join(strs('difficulties'))}"] if strs("difficulties") else []) + \
        [f"--n_samples {int(settings.get('n_samples') or 1)}"]
    flags.append(" ".join(line))
    if isinstance(settings.get("seed"), int):
        flags.append(f"--seed {settings['seed']}")
    return flags


def _collection_readme(collection: str, databases: list[str], per_db: dict[str, list[dict]], generators: list[str],
                       council: list[str], commit: str | None, backend: str | None, day: str | None, has_native: bool,
                       settings: dict | None = None, label: str | None = None) -> str:
    ids = " ".join(databases)
    total = sum(len(qs) for qs in per_db.values())
    kept = sum(q["outcome"] == "accepted" for qs in per_db.values() for q in qs)
    council_line = ", ".join(council) or "not recorded"
    if backend == BACKEND_SERVER and len(council) == 1:
        council_line += " (one model: it writes and is the only judge)"
    lines = [
        f"# ABISS benchmark for the collection `{label or collection}`", "",
        f"Questions generated and validated by ABISS on {len(databases)} databases in one run (taxonomy-guided "
        "generation, 10 validation stages), as the paper's BIRD and Spider collections.", "",
        f"- Candidates: {total}; accepted: {kept}; rejected: {total - kept}",
        f"- ABISS commit: {commit or 'not recorded'}",
        *([f"- Run date: {day}"] if day else []),
        f"- Writer models: {', '.join(generators) or 'not recorded'}",
        f"- Validation council: {council_line}",
        *([f"- Council backend: {BACKEND_LABELS[backend]}"] if backend in BACKEND_LABELS else []),
        "", "| Database | Candidates | Accepted |", "|---|---|---|",
        *[f"| `{db}` | {len(per_db[db])} | {sum(q['outcome'] == 'accepted' for q in per_db[db])} |" for db in databases],
    ]
    if backend == BACKEND_SERVER:
        lines += ["", "These questions do not follow the paper's generation: this run asked one model behind a resident "
                  "vLLM server (`--council_backend openai_compatible`). How an API council differs from the paper's "
                  f"systems: ABISS `{DIFFERENCES_DOC}` (section \"What differs from the paper's systems\")."]
    lines += [
        "", "## Files", "",
        "The layout is ABISS's dataset layout (ABISS `docs/guides/ADD_DATASET.md`): the folder `databases/` is the "
        "root of the dataset, and the question file names each database by its folder.", "",
        "- `databases/<db>/<db>.sqlite`: the SQLite database of each, and its `database_description/` when it has one.",
    ]
    if has_native:
        lines += [
            "- `questions/questions.json`: the accepted questions of every database, in ABISS's own format (the input "
            "of `do_interaction.py`); `questions/questions_council_tracking.json`: the council's votes.",
            "- `intermediate/`: the run's checkpoints, one per step, every database together.",
            f"- `{USAGE_SUMMARY}`: calls, tokens and seconds per stage and model.",
        ]
    lines += [
        "- `benchmark/<db>/`: the same questions per database, readable: `questions.json` (accepted), `questions.csv` "
        "(accepted and rejected, one row per meaning), `validation.csv` (each council model's vote per stage).",
        "", "## Run it with ABISS", "",
        "Unzip this file, then, from your ABISS checkout, with a machine file of your own (ABISS `README.md`, "
        "\"Generate questions\", for the machine file and the vLLM environment). Put the unzipped folder in place of "
        "`<this folder>`.", "",
        "Benchmark a Text-to-SQL system on these questions (the simulated user and the feedback grader are the models "
        "of `--model_names`):", "",
        "```bash",
        f"python do_interaction.py --machine my_machine.toml --db_name {collection} \\",
        f"  --db_root_path <this folder>/databases --db_ids {ids} \\",
        "  --question_path <this folder>/questions/questions.json \\",
        "  --model_names /models/gpt-oss-120b --system_models /models/Qwen2.5-7B-Instruct \\",
        "  --sampling_overrides configs/sampling.json \\",
        f"  --output_paths outputs/{collection}/qwen25_7b.json \\",
        f"  --intermediate_results_folder outputs/{collection}/checkpoints/benchmark",
        "```", "",
        "Generate the questions again on the same databases, in one call with this run's protocol (its models, "
        "subcategories, styles, difficulties and samples, from its manifest" + ("" if settings else
        "; this download has none, so the flags below are an example") + "). This run's council backend (above) is "
        "not part of the command: for an API council, ABISS `docs/guides/API_BACKENDS.md`.", "",
        "```bash",
        f"python do_question_generation.py --machine my_machine.toml --db_name {collection} \\",
        f"  --db_root_path <this folder>/databases --db_ids {ids} \\",
        *[f"  {flag} \\" for flag in _generation_flags(settings or {})],
        f"  --intermediate_results_folder outputs/{collection}/checkpoints/generation \\",
        f"  --output_path outputs/{collection}/questions.json",
        "```",
    ]
    return "\n".join(lines) + "\n"


def build_collection_export(collection: str, databases: list[str], data_dir: Path, db_root: Path, out_zip: Path,
                            native_run_dir: Path | None = None, abiss_commit: str | None = None,
                            backend: str | None = None, *, label: str | None = None,
                            bench_dir: Path | None = None) -> Path:
    """The download of a whole uploaded collection, which runs with ABISS as it is: databases/<db>/<db>.sqlite (the
    dataset root; db_root holds them under their own names, the job's db/), the run's own questions/ and
    intermediate/ (one ABISS call on every database: their db_id are those folder names) with a usage summary,
    benchmark/<db>/ with the readable files of each database, and a README with the commands (--db_ids)."""
    data_dir, db_root, out_zip = Path(data_dir), Path(db_root), Path(out_zip)
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text(encoding="utf-8"))
    models = demo.get("models", {})
    council = list(models.get("council", []))
    generators = list(models.get("generators", []))
    stage_names = {s["id"]: s["name"] for s in demo.get("validation_stages", [])}
    per_db = {db: _load_questions(member_id(collection, db), data_dir) for db in databases}
    native = Path(native_run_dir) if native_run_dir and Path(native_run_dir).is_dir() else None
    if backend is None and native:
        backend = backend_of_run(native)
    every = [q for qs in per_db.values() for q in qs]
    if backend == BACKEND_SERVER and every:
        generators, council = _run_models(every)
    if abiss_commit is None:
        abiss_commit = run_commit(native)
    day = run_date(native) if native else None
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        dialogues = _bench_results(bench_dir)
        zf.writestr("README.md", _collection_readme(collection, databases, per_db, generators, council, abiss_commit,
                                                    backend, day, native is not None, _run_settings(native), label)
                    + (_dialogues_readme(dialogues) if dialogues else ""))
        if dialogues:
            _write_dialogues(zf, Path(bench_dir), dialogues)
        for db in databases:
            found = _find_db(db, db_root)
            if found:
                f, desc = found
                zf.write(f, f"databases/{db}/{db}.sqlite")
                for p in sorted(desc.rglob("*")) if desc else []:
                    if p.is_file():
                        zf.write(p, f"databases/{db}/database_description/{p.relative_to(desc).as_posix()}")
            qs = per_db[db]
            zf.writestr(f"benchmark/{db}/questions.json", _questions_json(qs))
            zf.writestr(f"benchmark/{db}/questions.csv", _questions_csv(qs))
            zf.writestr(f"benchmark/{db}/validation.csv", _validation_csv(qs, stage_names, list(council)))
        if native:
            for sub in NATIVE_DIRS:
                for p in sorted((native / sub).rglob("*")):
                    if p.is_file() and not p.is_symlink():
                        zf.write(p, p.relative_to(native).as_posix())
            zf.writestr(USAGE_SUMMARY, json.dumps(usage_summary(native), indent=1))
    return out_zip
