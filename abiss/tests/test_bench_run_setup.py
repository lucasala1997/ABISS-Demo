"""Tests for the checks around a benchmark run: the clock references, the database and reference-SQL
check, the system names, output path protection, atomic output files and the environment record."""
import json
import os
import shutil
import sqlite3
import subprocess

import pytest

from benchmarks.run_setup import (
    check_databases_and_references,
    check_output_paths,
    leave_out_clock_references,
    load_question_files,
    load_questions,
    system_names_for,
    write_outputs,
)
from dataset_dataclasses.benchmark import Results
from dataset_dataclasses.question import question_from_dict
from dataset_dataclasses.council_tracking import BenchmarkTrackingReport
from db_datasets.db_dataset import DBDataset
from utils.run_records import collect_environment, input_hashes, model_file_hashes, tracking_path_for
from tests.helpers.benchmark import AMBIGUOUS, ANSWERABLE, UNANSWERABLE, question_record


def test_load_questions_lists_every_bad_record(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([
        question_record(ANSWERABLE),
        question_record(AMBIGUOUS, is_solvable=True),
        question_record(ANSWERABLE),
        question_record(UNANSWERABLE, sql=None, hidden_knowledge="Nothing to ask."),
    ]))
    with pytest.raises(ValueError) as error:
        load_questions(str(path))
    # Both bad records are named in the one error, not only the first
    assert "record 1:" in str(error.value) and "record 3:" in str(error.value)


def test_merge_of_two_rounds_refuses_a_question_in_both_files(tmp_path):
    # A dataset of a first round and a top-up round is merged before balancing
    pair = [question_record(AMBIGUOUS, question="Big shops?", hidden_knowledge=f"meaning {i}", is_solvable=True,
                    ambiguity_group_id="g1") for i in (1, 2)]
    first, top_up = tmp_path / "first.json", tmp_path / "top_up.json"
    first.write_text(json.dumps([question_record(ANSWERABLE), *pair]))
    top_up.write_text(json.dumps([question_record(ANSWERABLE, question="How many pens?")]))

    merged = load_question_files([str(first), str(top_up)])
    # The two meanings of one question share their text within a file
    assert [q.question for q in merged] == ["How many items are there?", "Big shops?", "Big shops?", "How many pens?"]

    # Same database and question text in both files, or the same ambiguity group
    top_up.write_text(json.dumps([question_record(ANSWERABLE, sql="SELECT 2"),
                                  question_record(AMBIGUOUS, question="Large shops?", hidden_knowledge="x", is_solvable=True,
                                          ambiguity_group_id="g1")]))
    with pytest.raises(ValueError) as error:
        load_question_files([str(first), str(top_up)])
    assert str(error.value).startswith("2 questions appear in more than one question file")
    assert "'How many items are there?'" in str(error.value) and "ambiguity group g1" in str(error.value)


def _make_database(root, db_id: str) -> None:
    folder = root / db_id
    folder.mkdir(parents=True)
    conn = sqlite3.connect(folder / f"{db_id}.sqlite")
    conn.execute("CREATE TABLE items (id INTEGER, name TEXT)")
    conn.executemany("INSERT INTO items VALUES (?, ?)", [(1, "pen"), (2, "ink")])
    conn.commit()
    conn.close()


def test_database_check_lists_every_problem(tmp_path):
    _make_database(tmp_path, "shop")
    db = DBDataset(str(tmp_path), "test")
    questions = [
        question_from_dict(question_record(ANSWERABLE)),
        question_from_dict(question_record(ANSWERABLE, question="Broken", sql="SELECT nope FROM items")),
        question_from_dict(question_record(ANSWERABLE, question="Empty", sql="SELECT * FROM items WHERE id > 5")),
        question_from_dict(question_record(AMBIGUOUS, question="No SQL", sql=None, hidden_knowledge="x", is_solvable=True)),
        question_from_dict(question_record(ANSWERABLE, db_id="missing_db")),
        # Unanswerable questions have no reference SQL, which is fine
        question_from_dict(question_record(UNANSWERABLE, sql=None, hidden_knowledge="x", is_solvable=False)),
    ]
    with pytest.raises(ValueError) as error:
        check_databases_and_references(db, questions)
    message = str(error.value)
    assert message.startswith("4 problems")
    assert "missing_db: database file not found" in message
    assert "'Broken': reference SQL fails: no such column: nope" in message
    assert "'Empty': reference SQL returns no rows" in message
    assert "'No SQL': solvable question without reference SQL" in message
    assert not (tmp_path / "missing_db").exists()

    # The run settings hash the database of each evaluated question
    hashes = input_hashes(db, sorted({question.db_id for question in (questions[0], questions[5])}), [])
    assert list(hashes["database_sha256"]) == ["shop"] and len(hashes["database_sha256"]["shop"]) == 64


# A reference whose rows change with the day; the clock forms themselves are tested in test_val_rules.py
CLOCK_REFERENCE = "SELECT COUNT(*) FROM items WHERE datetime('now') > '2000-01-01'"


def _pair_record(group: str, index: int, sql: str) -> dict:
    """One meaning of an ambiguous question, as a record of the question files."""
    return question_record(AMBIGUOUS, question=f"Pair {group}", sql=sql, question_id=f"q_{group}_{index}",
                   hidden_knowledge=f"Meaning {index}.", is_solvable=True, ambiguity_group_id=group)


def test_clock_references_are_left_out_with_their_whole_unit(caplog):
    # A reference whose rows change with the day cannot be a stable answer key: its question,
    # or its whole pair of meanings, leaves the pool
    clock = question_from_dict(question_record(ANSWERABLE, sql=CLOCK_REFERENCE, question_id="q_clock"))
    clock_pair = [question_from_dict(_pair_record("clockpair", 0, "SELECT name FROM items WHERE date('now', '-5 years') > '2000'")),
                  question_from_dict(_pair_record("clockpair", 1, "SELECT name FROM items"))]
    plain = question_from_dict(question_record(ANSWERABLE, question_id="q_plain"))
    pool = [clock, clock_pair[0], plain, clock_pair[1]]

    with caplog.at_level("WARNING", logger="benchmarks.run_setup"):
        kept, excluded = leave_out_clock_references(pool)

    assert kept == [plain]
    assert excluded == ["q_clock", "q_clockpair_0", "q_clockpair_1"]
    assert "Left out 2 draw units (3 questions)" in caplog.text and "q_clockpair_1" in caplog.text


def _make_numbers_table(root) -> None:
    """Add to the shop database a table of the numbers 1 to 100,001."""
    conn = sqlite3.connect(root / "shop" / "shop.sqlite")
    conn.execute("CREATE TABLE numbers (n INTEGER)")
    conn.execute("INSERT INTO numbers WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 100001) "
                 "SELECT n FROM c")
    conn.commit()
    conn.close()


def test_load_check_lists_references_above_100000_rows_without_refusing_them(tmp_path, caplog):
    # Such references are never cached and slow to score, so the run lists them
    _make_database(tmp_path, "shop")
    _make_numbers_table(tmp_path)
    db = DBDataset(str(tmp_path), "test")
    # A reference that reads the clock is not refused either: the run leaves it out before balancing
    clock = [question_from_dict(question_record(ANSWERABLE, question="Clock", sql=CLOCK_REFERENCE, question_id="q_clock"))]
    questions = [question_from_dict(question_record(ANSWERABLE, question="All", sql="SELECT n FROM numbers", question_id="q_all")),
                 question_from_dict(question_record(ANSWERABLE, question="Bound", sql="SELECT n FROM numbers WHERE n <= 100000",
                                            question_id="q_bound"))] + clock

    with caplog.at_level("WARNING", logger="benchmarks.run_setup"):
        check = check_databases_and_references(db, questions)

    assert check.large_references == [{"question_id": "q_all", "rows": 100_001}]
    assert "q_all (100001 rows)" in caplog.text and "q_bound" not in caplog.text


def test_output_paths_refuse_existing_files_unless_overwrite(tmp_path):
    output = str(tmp_path / "bird_sys_model.json")
    check_output_paths([output], overwrite=False)

    with open(tracking_path_for(output), "w") as f:
        f.write("{}")
    with pytest.raises(ValueError, match="already exist"):
        check_output_paths([output], overwrite=False)
    check_output_paths([output], overwrite=True)


def test_output_paths_refuse_two_outputs_in_one_file(tmp_path):
    with pytest.raises(ValueError, match="same file"):
        check_output_paths([str(tmp_path / "a.json"), str(tmp_path / "a.json")], overwrite=True)


def test_write_outputs_writes_nothing_when_a_payload_cannot_be_serialized(tmp_path):
    good = (Results("system-a", "council", "bird_dev", [], run_metadata={"max_steps": 3}),
            BenchmarkTrackingReport([], []))
    bad = (Results("system-b", "council", "bird_dev", [], run_metadata={"not_json": object()}),
           BenchmarkTrackingReport([], []))
    paths = [str(tmp_path / "a.json"), str(tmp_path / "b.json")]

    with pytest.raises(TypeError):
        write_outputs(paths, [good, bad], overwrite=False)
    assert os.listdir(tmp_path) == []

    write_outputs(paths[:1], [good], overwrite=False)
    with open(paths[0]) as f:
        assert Results.from_dict(json.load(f)).run_metadata == {"max_steps": 3}
    assert os.path.isfile(tracking_path_for(paths[0]))
    assert sorted(os.listdir(tmp_path)) == ["a.json", "a_council_tracking.json"]


def test_write_outputs_replaces_existing_files_only_with_overwrite(tmp_path):
    def outputs(attempts: list) -> list:
        return [(Results("system-a", "council", "bird_dev", [], run_metadata={"max_steps": 3, "attempts": attempts}),
                 BenchmarkTrackingReport([], []))]

    paths = [str(tmp_path / "a.json")]
    write_outputs(paths, outputs([{"attempt": 1}]), overwrite=False)
    with pytest.raises(ValueError, match="already exist"):
        write_outputs(paths, outputs([{"attempt": 1}, {"attempt": 2}]), overwrite=False)

    write_outputs(paths, outputs([{"attempt": 1}, {"attempt": 2}]), overwrite=True)
    with open(paths[0]) as f:
        assert json.load(f)["run_metadata"]["attempts"] == [{"attempt": 1}, {"attempt": 2}]


def test_environment_record_tolerates_missing_git_and_gpus(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))  # neither git nor nvidia-smi can be found
    environment = collect_environment(code_dir=tmp_path)
    assert environment["git"] == {"commit": None, "dirty": None, "diff_sha256": None}
    assert environment["gpus"] is None
    assert environment["sqlite_version"] == sqlite3.sqlite_version
    assert "sqlglot" in environment["library_versions"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_environment_record_names_the_commit_and_the_diff_hash(tmp_path):
    repo = tmp_path / "code"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.com",
           "-c", "commit.gpgsign=false"]
    (repo / "prompt.py").write_text("TEXT = 'old'\n")
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "prompt.py"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "release"], check=True)
    commit = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    clean = collect_environment(code_dir=repo)["git"]
    assert clean["commit"] == commit and clean["dirty"] is False
    (repo / "prompt.py").write_text("TEXT = 'new'\n")

    record = collect_environment(code_dir=repo)["git"]

    # A change to a tracked file marks the tree and changes the hash of its diff
    assert record["commit"] == commit and record["dirty"] is True
    assert record["diff_sha256"] != clean["diff_sha256"]
    # A second attempt on the same tree records the same state
    assert collect_environment(code_dir=repo)["git"] == record


def test_model_record_identifies_the_weights(tmp_path):
    commit = "a" * 40
    model = tmp_path / "Qwen2.5-7B-Instruct"
    (model / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (model / "model-00001-of-00002.safetensors").write_bytes(b"x" * 3)
    (model / "README.md").write_text("not a weight file")
    # What `huggingface-cli download --local-dir` keeps per file: commit, etag, time
    (model / ".cache" / "huggingface" / "download" / "config.json.metadata").write_text(f"{commit}\netag\n1.0\n")

    record = model_file_hashes(str(model))

    assert set(record) == {"config.json", "model.safetensors.index.json", "hub_commits"}
    assert record["hub_commits"] == [commit]
    # A folder of the hub cache is named by its commit
    snapshot = tmp_path / "models--Qwen--Qwen2.5-7B-Instruct" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    assert model_file_hashes(str(snapshot)) == {"hub_commits": [commit]}


def test_system_names_default_to_the_folder_names_and_must_be_one_unique_name_per_model():
    """--system_names: one name per model, none empty or repeated; without it, the names are the folder names."""
    models = ["/models/Qwen2.5-7B-Instruct/", "/models/Qwen2.5-7B-Instruct"]
    assert system_names_for(models[:1], None) == ["Qwen2.5-7B-Instruct"]
    assert system_names_for(models, ["mine", "theirs"]) == ["mine", "theirs"]
    for names, message in ((["mine"], "one name per"), (["mine", "mine"], "the same name"),
                           (["mine", " "], "empty name"), (["mine", "theirs "], "spaces at its ends")):
        with pytest.raises(ValueError, match=message):
            system_names_for(models, names)
    # Two model folders with one name would give two systems one name, which the analysis cannot tell apart
    with pytest.raises(ValueError, match="--system_names"):
        system_names_for(["/a/Qwen2.5-7B-Instruct", "/b/Qwen2.5-7B-Instruct"], None)
