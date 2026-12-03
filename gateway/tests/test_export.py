import csv
import io
import json
import zipfile
from pathlib import Path

from abiss_gateway.export import USAGE_SUMMARY, build_export

COUNCIL = ["GPT-OSS-120B", "Qwen3.5-122B-A10B-FP8"]


def _stage(n, outcome, checks=()):
    return {"stage": n, "outcome": outcome, "checks": list(checks)}


def _check(meaning, outcome, reasons=(), votes=()):
    return {"meaning": meaning, "outcome": outcome, "reasons": list(reasons), "partner_removed": False, "votes": list(votes)}


def _vote(model, vote):
    return {"model": model, "vote": vote, "raw": vote == "pass", "rationale": None}


def _meaning(i, qid, sql, hk=None, fb=None):
    return {"record_id": f"q_{qid}_{i}", "hidden_knowledge": hk, "gt_sql": sql, "feedback": fb, "difficulty": "simple"}


def make_data(tmp_path: Path, db="toy", accepted=True) -> Path:
    d = tmp_path / "data"
    qdir = d / "questions" / "BIRD" / db
    qdir.mkdir(parents=True)
    index = []
    qs = []
    if accepted:
        qs.append({
            "id": "a1", "type": "ambiguous", "subcategory": "scope", "db_id": db, "style": "formal",
            "requested_difficulty": "simple", "generator_model": "GPT-OSS-120B", "nlq": "How many, \"total\"?",
            "evidence": ["note one", "note two"],
            "meanings": [_meaning(0, "a1", "SELECT 1", hk="reading A"), _meaning(1, "a1", "SELECT 2", hk="reading B")],
            "outcome": "accepted", "generation": [],
            "validation": [
                _stage(2, "pass", [_check(0, "pass"), _check(1, "pass")]),
                _stage(3, "pass", [_check(None, "pass", votes=[_vote("GPT-OSS-120B", "pass"), _vote("Qwen3.5-122B-A10B-FP8", "fail")])]),
                _stage(4, "skipped"),
            ],
            "provenance": "logged",
        })
    qs.append({
        "id": "r1", "type": "answerable", "subcategory": "ans_without_evidence", "db_id": db, "style": "formal",
        "requested_difficulty": "simple", "generator_model": "Qwen3.5-122B-A10B-FP8", "nlq": "List ids",
        "evidence": [], "meanings": [_meaning(0, "r1", "SELECT id FROM t")],
        "outcome": "rejected", "rejected_at_stage": 2, "generation": [],
        "validation": [
            _stage(1, "pass", [_check(None, "pass")]),
            _stage(2, "fail", [_check(0, "fail", reasons=["does not execute"])]),
            _stage(3, "unreached"),
        ],
        "provenance": "logged",
    })
    (qdir / "scope.json").write_text(json.dumps({"collection": "BIRD", "db_id": db, "subcategory": "scope", "source": "x", "questions": qs}))
    for q in qs:
        index.append({"id": q["id"], "collection": "BIRD", "db_id": db, "subcategory": q["subcategory"], "outcome": q["outcome"]})
    demo = {
        "models": {"council": COUNCIL, "generators": COUNCIL},
        "validation_stages": [{"id": i, "name": f"Stage {i}"} for i in range(11)],
        "question_index": index + [{"id": "other", "collection": "BIRD", "db_id": "elsewhere", "subcategory": "scope", "outcome": "accepted"}],
    }
    (d / "abiss_demo_data.json").write_text(json.dumps(demo))
    return d


def _read(zf, name):
    return list(csv.DictReader(io.StringIO(zf.read(name).decode("utf-8"))))


def test_export_files_and_csv(tmp_path):
    data = make_data(tmp_path)
    db_dir = tmp_path / "dbs"
    (db_dir / "database_description").mkdir(parents=True)
    (db_dir / "toy.sqlite").write_bytes(b"SQLITE")
    (db_dir / "database_description" / "t.csv").write_text("a")
    out = build_export("toy", data, db_dir, tmp_path / "toy_abiss_benchmark.zip", abiss_commit="abc123")
    with zipfile.ZipFile(out) as zf:
        assert sorted(zf.namelist()) == sorted([
            "README.md", "questions.json", "questions.csv", "validation.csv",
            "database/toy/toy.sqlite", "database/toy/database_description/t.csv",
        ])
        readme = zf.read("README.md").decode()
        assert "abc123" in readme and "GPT-OSS-120B" in readme
        qj = json.loads(zf.read("questions.json"))
        assert [q["id"] for q in qj] == ["a1"]
        q = qj[0]
        assert q["difficulty"] == "simple" and q["writer"] == "GPT-OSS-120B" and q["evidence"] == ["note one", "note two"]
        assert q["meanings"] == [
            {"gt_sql": "SELECT 1", "hidden_knowledge": "reading A", "feedback": None},
            {"gt_sql": "SELECT 2", "hidden_knowledge": "reading B", "feedback": None},
        ]
        rows = _read(zf, "questions.csv")
        assert list(rows[0].keys()) == [
            "id", "meaning", "nlq", "type", "subcategory", "style", "difficulty", "evidence", "gt_sql",
            "hidden_knowledge", "feedback", "writer", "outcome", "rejected_at_stage",
        ]
        assert len(rows) == 3
        assert [r["id"] for r in rows] == ["a1", "a1", "r1"]
        assert rows[0]["nlq"] == 'How many, "total"?' and rows[0]["evidence"] == "note one | note two"
        assert rows[2]["outcome"] == "rejected" and rows[2]["rejected_at_stage"] == "2" and rows[0]["rejected_at_stage"] == ""
        v = _read(zf, "validation.csv")
        assert list(v[0].keys()) == ["candidate_id", "stage", "stage_name", "outcome"] + [f"vote_{m}" for m in COUNCIL] + ["reason"]
        got = [(r["candidate_id"], r["stage"]) for r in v]
        assert got == [("a1", "2"), ("a1", "3"), ("r1", "1"), ("r1", "2")]  # skipped and unreached are left out
        s3 = v[1]
        assert s3["vote_GPT-OSS-120B"] == "pass" and s3["vote_Qwen3.5-122B-A10B-FP8"] == "fail"
        assert v[3]["outcome"] == "fail" and "does not execute" in v[3]["reason"]


def test_missing_db_dir_noted_in_readme(tmp_path):
    data = make_data(tmp_path)
    out = build_export("toy", data, tmp_path / "nope", tmp_path / "e.zip")
    with zipfile.ZipFile(out) as zf:
        assert not any(n.startswith("database/") for n in zf.namelist())
        assert "database file is not included" in zf.read("README.md").decode()


def test_zero_accepted_still_exports(tmp_path):
    data = make_data(tmp_path, accepted=False)
    out = build_export("toy", data, tmp_path / "nope", tmp_path / "e.zip")
    with zipfile.ZipFile(out) as zf:
        assert json.loads(zf.read("questions.json")) == []
        assert len(_read(zf, "questions.csv")) == 1
        assert "questions.csv" in zf.namelist()


def test_native_run_dir_included(tmp_path):
    data = make_data(tmp_path)
    nat = tmp_path / "run"
    (nat / "questions").mkdir(parents=True)
    (nat / "questions" / "questions.json").write_text("{}")
    (nat / "intermediate").mkdir()
    (nat / "intermediate" / "t.json").write_text("{}")
    out = build_export("toy", data, tmp_path / "nope", tmp_path / "e.zip", native_run_dir=nat)
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "abiss_native/questions/questions.json" in names and "abiss_native/intermediate/t.json" in names


def _native_with_usage(tmp_path, events) -> Path:
    nat = tmp_path / "run"
    (nat / "questions").mkdir(parents=True)
    (nat / "questions" / "questions.json").write_text("{}")
    (nat / "usage.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return nat


def test_a_resident_server_run_names_its_backend_and_its_one_model_council(tmp_path):
    """The live mode: the README names the backend, links ABISS's section on how it differs from the paper, and gives
    the models of this run (its writer, the models that voted), not the demo's three-model council."""
    data = make_data(tmp_path)
    nat = Path(__file__).parent / "fixtures" / "run_resident"
    # the questions of the fixture data: one writer each; here, as on the pod, the run's model is the only voter
    demo = json.loads((data / "abiss_demo_data.json").read_text())
    path = data / "questions" / "BIRD" / "toy" / "scope.json"
    detail = json.loads(path.read_text())
    for q in detail["questions"]:
        q["generator_model"] = "GPT-OSS-120B"
        for s in q["validation"]:
            for c in s["checks"]:
                c["votes"] = [v for v in c["votes"] if v["model"] == "GPT-OSS-120B"]
    path.write_text(json.dumps(detail))
    out = build_export("toy", data, tmp_path / "nope", tmp_path / "e.zip", native_run_dir=nat)
    with zipfile.ZipFile(out) as zf:
        readme = zf.read("README.md").decode()
        assert "- Council backend: one-model council behind a resident vLLM server (openai_compatible)" in readme
        assert "What differs from the paper's systems" in readme and "API_BACKENDS.md" in readme
        assert "- Writer models: GPT-OSS-120B\n" in readme
        assert "- Validation council: GPT-OSS-120B (one model: it writes and is the only judge)\n" in readme
        v = _read(zf, "validation.csv")
        assert [k for k in v[0] if k.startswith("vote_")] == ["vote_GPT-OSS-120B"]
    assert demo["models"]["council"] == COUNCIL


def test_an_in_process_run_names_the_in_process_council(tmp_path):
    data = make_data(tmp_path)
    nat = _native_with_usage(tmp_path, [{"event": "load", "model": "x", "stage": "question_generation"}])
    with zipfile.ZipFile(build_export("toy", data, tmp_path / "nope", tmp_path / "e.zip", native_run_dir=nat)) as zf:
        readme = zf.read("README.md").decode()
        assert "- Council backend: in-process vLLM council (each model in its own engine)" in readme
        assert f"- Validation council: {', '.join(COUNCIL)}\n" in readme


def test_without_a_native_run_no_backend_is_claimed(tmp_path):
    with zipfile.ZipFile(build_export("toy", make_data(tmp_path), tmp_path / "nope", tmp_path / "e.zip")) as zf:
        assert "Council backend" not in zf.read("README.md").decode()


# --- I9: the run's date and ABISS commit; M4: abiss_native/ holds only the run's data ---------------------

def test_the_readme_takes_the_date_and_the_commit_from_the_run(tmp_path):
    nat = _native_with_usage(tmp_path, [{"event": "load", "model": "x", "stage": "question_generation",
                                         "time": "2026-11-21T00:07:10.828+00:00"}])
    (nat / "abiss_commit.txt").write_text("0123456789abcdef0123456789abcdef01234567\n")
    with zipfile.ZipFile(build_export("toy", make_data(tmp_path), tmp_path / "nope", tmp_path / "e.zip",
                                      native_run_dir=nat)) as zf:
        readme = zf.read("README.md").decode()
    assert "- ABISS commit: 0123456789abcdef0123456789abcdef01234567\n" in readme
    assert "- Run date: 21 Nov 2026\n" in readme


def test_a_commit_file_that_is_not_a_commit_is_not_recorded(tmp_path):
    nat = _native_with_usage(tmp_path, [])
    (nat / "abiss_commit.txt").write_text("fatal: not a git repository\n")
    with zipfile.ZipFile(build_export("toy", make_data(tmp_path), tmp_path / "nope", tmp_path / "e.zip",
                                      native_run_dir=nat)) as zf:
        assert "- ABISS commit: not recorded\n" in zf.read("README.md").decode()


def test_abiss_native_ships_questions_intermediate_and_a_usage_summary_only(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "run_bikeshare"
    with zipfile.ZipFile(build_export("toy", make_data(tmp_path), tmp_path / "nope", tmp_path / "e.zip",
                                      native_run_dir=fixture)) as zf:
        native = [n for n in zf.namelist() if n.startswith("abiss_native/")]
        summary = json.loads(zf.read("abiss_native/usage_summary.json"))
    assert native and all(n.split("/")[1] in ("questions", "intermediate", "usage_summary.json") for n in native)
    assert "abiss_native/questions/questions.json" in native
    assert summary["outcome"] == "finished"
    gen = summary["stages"]["question_generation"]["gpt-oss-120b"]
    assert gen["calls"] > 0 and gen["output_tokens"] > 0
    assert "/home/" not in json.dumps(summary)


# --- a collection: one download per database, and one for the whole collection in ABISS's dataset layout ----------

from abiss_gateway.export import build_collection_export  # noqa: E402


def make_collection_data(tmp_path: Path) -> Path:
    """Two databases of the uploaded collection toys, toys.a1 and toys.b2 in the demo, each with the questions of
    make_data (other ids for b2)."""
    data = make_data(tmp_path, db="toys.a1")
    demo = json.loads((data / "abiss_demo_data.json").read_text())
    src = json.loads((data / "questions" / "BIRD" / "toys.a1" / "scope.json").read_text())
    b2 = {**src, "db_id": "toys.b2", "questions": [{**q, "id": f"b_{q['id']}", "db_id": "toys.b2"} for q in src["questions"]]}
    (data / "questions" / "BIRD" / "toys.b2").mkdir(parents=True)
    (data / "questions" / "BIRD" / "toys.b2" / "scope.json").write_text(json.dumps(b2))
    demo["question_index"] += [{"id": q["id"], "collection": "toys", "db_id": "toys.b2", "subcategory": q["subcategory"],
                                "outcome": q["outcome"]} for q in b2["questions"]]
    demo["databases"] = [{"id": "toys.a1", "dataset": "toys", "name": "a1"}, {"id": "toys.b2", "dataset": "toys", "name": "b2"}]
    (data / "abiss_demo_data.json").write_text(json.dumps(demo))
    return data


def _collection_root(tmp_path: Path) -> Path:
    """The job's db/: each database under its own name, as ABISS reads it."""
    root = tmp_path / "db"
    for db in ("a1", "b2"):
        (root / db).mkdir(parents=True)
        (root / db / f"{db}.sqlite").write_bytes(b"SQLITE " + db.encode())
    (root / "b2" / "database_description").mkdir()
    (root / "b2" / "database_description" / "t.csv").write_text("a")
    return root


def test_the_collection_download_is_an_abiss_dataset_with_its_questions_and_a_readme_that_says_how_to_run_it(tmp_path):
    data = make_collection_data(tmp_path)
    nat = Path(__file__).parent / "fixtures" / "run_resident_multidb"
    out = build_collection_export("toys", ["a1", "b2"], data, _collection_root(tmp_path), tmp_path / "toys.zip",
                                  native_run_dir=nat, abiss_commit="abc123")
    with zipfile.ZipFile(out) as zf:
        names = set(zf.namelist())
        # the dataset root: one folder per database, <db>/<db>.sqlite (ABISS docs/guides/ADD_DATASET.md)
        assert {"databases/a1/a1.sqlite", "databases/b2/b2.sqlite", "databases/b2/database_description/t.csv"} <= names
        assert zf.read("databases/a1/a1.sqlite") == b"SQLITE a1"
        # the run's own question files, whose db_id are the folder names above, and its checkpoints
        assert {"questions/questions.json", "questions/questions_council_tracking.json", "usage_summary.json",
                "intermediate/intermediate_initial.json", "intermediate/generation_manifest.json"} <= names
        assert {q["db_id"] for q in json.loads(zf.read("questions/questions.json"))} == {"bikeshare_toy", "healthtech_toy"}
        assert not any(n.endswith(("usage.jsonl", "traces.jsonl", "pid", ".log")) for n in names)
        # the demo's readable files, per database
        for db in ("a1", "b2"):
            assert {f"benchmark/{db}/questions.json", f"benchmark/{db}/questions.csv", f"benchmark/{db}/validation.csv"} <= names
        assert [q["id"] for q in json.loads(zf.read("benchmark/b2/questions.json"))] == ["b_a1"]
        readme = zf.read("README.md").decode()
        assert "# ABISS benchmark for the collection `toys`" in readme
        assert "--db_ids a1 b2" in readme and "--db_root_path <this folder>/databases" in readme
        assert "--question_path <this folder>/questions/questions.json" in readme and "do_interaction.py" in readme
        assert "do_question_generation.py" in readme and "abc123" in readme
        assert "| `a1` | 2 | 1 |" in readme and "| `b2` | 2 | 1 |" in readme


def test_the_download_of_one_database_of_a_collection_uses_its_own_name_and_points_to_the_collection(tmp_path):
    data = make_collection_data(tmp_path)
    out = build_export("toys.a1", data, _collection_root(tmp_path) / "a1", tmp_path / "a1.zip", name="a1",
                       collection="toys")
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "database/a1/a1.sqlite" in names and not any(n.startswith("abiss_native/") for n in names)
        readme = zf.read("README.md").decode()
        assert "# ABISS benchmark for database `a1`" in readme and "toys" in readme
        assert "--db_ids a1" in readme and "toys.a1" not in readme
        assert [q["id"] for q in json.loads(zf.read("questions.json"))] == ["a1"]


def _bench(tmp_path: Path) -> Path:
    b = tmp_path / "bench1"
    (b / "results").mkdir(parents=True)
    for m in ("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8"):
        (b / "results" / f"{m}.json").write_text("{}")
        (b / "results" / f"{m}_council_tracking.json").write_text("{}")
    (b / "benchmark.toml").write_text('kind = "benchmark"\n')
    (b / "usage.jsonl").write_text('{"time": "2026-12-02T19:00:00+00:00", "event": "end", "outcome": "finished"}\n')
    return b


def test_the_benchmark_of_the_run_ships_in_dialogues(tmp_path):
    data = make_data(tmp_path)
    out = build_export("toy", data, tmp_path / "none", tmp_path / "toy.zip", abiss_commit="abc", bench_dir=_bench(tmp_path))
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        assert "dialogues/results/gpt-oss-120b.json" in names
        assert "dialogues/results/Qwen3.5-122B-A10B-FP8_council_tracking.json" in names
        assert "dialogues/benchmark.toml" in names and f"dialogues/{USAGE_SUMMARY}" in names
        readme = zf.read("README.md").decode()
        assert "## Dialogues" in readme and "Qwen3.5-122B-A10B-FP8, gpt-oss-120b" in readme


def test_without_a_benchmark_or_for_a_database_of_a_collection_no_dialogues_ship(tmp_path):
    data = make_data(tmp_path)
    with zipfile.ZipFile(build_export("toy", data, tmp_path / "none", tmp_path / "a.zip", abiss_commit="abc")) as zf:
        assert not any(n.startswith("dialogues/") for n in zf.namelist())
        assert "## Dialogues" not in zf.read("README.md").decode()
    out = build_export("toy", data, tmp_path / "none", tmp_path / "b.zip", abiss_commit="abc", name="toy", collection="c",
                       bench_dir=_bench(tmp_path))
    with zipfile.ZipFile(out) as zf:
        assert not any(n.startswith("dialogues/") for n in zf.namelist())
