"""python -m abiss_gateway.cleanup --end-of-day (I8): every uploaded database goes, on the laptop and on the pod, except
those named with --keep; the council server is stopped."""
import json

import pytest

from abiss_gateway import cleanup
from abiss_gateway.manager import Phase

from test_security import make
from test_server import data_dir, gui_dist, small_csv, stop_all, tc, upload  # noqa: F401


@pytest.fixture
def booth(tmp_path, data_dir, gui_dist):  # noqa: F811
    """Three uploads: plan_b (READY, imported), visitor_db (READY, imported), unstarted_db (no job)."""
    a = make(tmp_path, data_dir, gui_dist, operator=True)
    c = tc(a)
    jobs = {}
    for name in ("plan_b", "visitor_db", "unstarted_db"):
        up = upload(c, name=name, path=small_csv(tmp_path)).json()
        if name != "unstarted_db":
            job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
            a.state.manager._update(job["id"], phase=Phase.READY)
            (tmp_path / "home" / "abiss-live" / "jobs" / job["id"] / "run").mkdir(parents=True)
            jobs[name] = job["id"]
    f = data_dir / "abiss_demo_data.json"
    demo = json.loads(f.read_text())
    for name in ("plan_b", "visitor_db"):
        demo["databases"].append({"id": name, "dataset": "Uploaded"})
        demo["question_index"].append({"id": f"q_{name}", "collection": "Uploaded", "db_id": name})
    f.write_text(json.dumps(demo))
    yield a, jobs
    stop_all(tmp_path, a)


def run(tmp_path, data_dir, *extra):  # noqa: F811
    return cleanup.main(["--end-of-day", "--pod", f"local:{tmp_path / 'home'}", "--state-dir", str(tmp_path / "state"),
                         "--data-dir", str(data_dir), "--port", "1", *extra])


def test_end_of_day_removes_every_upload_but_the_kept_ones_and_stops_the_server(tmp_path, data_dir, booth, monkeypatch, capsys):  # noqa: F811
    app, jobs = booth
    monkeypatch.setattr(cleanup, "gateway_answers", lambda port: False)
    stopped = []
    monkeypatch.setattr(cleanup.LocalPod, "stop", lambda self, cwd: stopped.append(cwd))
    run(tmp_path, data_dir, "--keep", "plan_b")
    out = capsys.readouterr().out
    assert "visitor_db" in out and "unstarted_db" in out
    left = [json.loads(p.read_text())["db_id"] for p in (tmp_path / "state" / "uploads").glob("*/meta.json")]
    assert left == ["plan_b"]
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text())
    assert [d["id"] for d in demo["databases"] if d.get("dataset") == "Uploaded"] == ["plan_b"]
    assert [q["db_id"] for q in demo["question_index"]] == ["plan_b"]
    saved = json.loads((tmp_path / "state" / "jobs.json").read_text())["jobs"]
    assert [j["db_id"] for j in saved] == ["plan_b"]
    home_jobs = tmp_path / "home" / "abiss-live" / "jobs"
    assert (home_jobs / jobs["plan_b"]).is_dir() and not (home_jobs / jobs["visitor_db"]).exists()
    assert "abiss-live/server" in stopped


def test_end_of_day_refuses_while_the_gateway_answers(tmp_path, data_dir, booth, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cleanup, "gateway_answers", lambda port: True)
    with pytest.raises(SystemExit, match="stop it first"):
        run(tmp_path, data_dir)
    assert len(list((tmp_path / "state" / "uploads").glob("*/meta.json"))) == 3


def test_end_of_day_needs_its_flag(tmp_path, data_dir, monkeypatch):  # noqa: F811
    monkeypatch.setattr(cleanup, "gateway_answers", lambda port: False)
    with pytest.raises(SystemExit):
        cleanup.main(["--pod", f"local:{tmp_path / 'home'}", "--state-dir", str(tmp_path / "state")])


def test_end_of_day_also_removes_orphans_of_earlier_retries(tmp_path, data_dir, booth, monkeypatch):  # noqa: F811
    """Job folders that no job of jobs.json names (a retry of before the fix dropped the job but not its files): the
    local ones, and the pod ones that are named like a job of the gateway; anything else on the pod is left alone."""
    app, jobs = booth
    monkeypatch.setattr(cleanup, "gateway_answers", lambda port: False)
    monkeypatch.setattr(cleanup.LocalPod, "stop", lambda self, cwd: None)
    orphan = "20261121-101010-visitor_db"
    (tmp_path / "state" / "jobs" / orphan / "db").mkdir(parents=True)
    pod_jobs = tmp_path / "home" / "abiss-live" / "jobs"
    (pod_jobs / orphan).mkdir(parents=True)
    (pod_jobs / "exp-resident-0550").mkdir()
    run(tmp_path, data_dir, "--keep", "plan_b")
    assert not (tmp_path / "state" / "jobs" / orphan).exists() and not (pod_jobs / orphan).exists()
    assert (pod_jobs / "exp-resident-0550").is_dir() and (pod_jobs / jobs["plan_b"]).is_dir()
    assert (tmp_path / "state" / "jobs" / jobs["plan_b"]).is_dir()


# --- a collection is kept, or removed, by its name ---------------------------------------------------------------------

def test_end_of_day_keeps_a_collection_by_its_name_and_removes_another_whole(tmp_path, data_dir, gui_dist, monkeypatch):  # noqa: F811
    from test_server import collection_zip, mark_collection_imported
    monkeypatch.setattr(cleanup, "gateway_answers", lambda port: False)
    monkeypatch.setattr(cleanup.LocalPod, "stop", lambda self, cwd: None)
    a = make(tmp_path, data_dir, gui_dist, operator=True)
    c = tc(a)
    jobs = {}
    for name in ("toys", "games"):
        up = upload(c, name=name, path=collection_zip(tmp_path)).json()
        job = c.post("/api/jobs", json={"upload_id": up["upload_id"], "settings": {}}).json()
        a.state.manager._update(job["id"], phase=Phase.READY)
        (tmp_path / "home" / "abiss-live" / "jobs" / job["id"] / "run").mkdir(parents=True)
        jobs[name] = job["id"]
        mark_collection_imported(data_dir, name)
        assert c.get(f"/api/export/{name}.zip").status_code == 200
        assert c.get(f"/api/export/{name}.alpha.zip").status_code == 200
    stop_all(tmp_path, a)
    run(tmp_path, data_dir, "--keep", "toys")
    demo = json.loads((data_dir / "abiss_demo_data.json").read_text())
    assert [x["id"] for x in demo["collections"]] == ["BIRD", "toys"]
    assert sorted(d["id"] for d in demo["databases"] if d.get("dataset") in ("toys", "games")) == ["toys.alpha", "toys.beta"]
    assert {q["collection"] for q in demo["question_index"]} == {"toys"}
    assert (data_dir / "questions" / "toys").is_dir() and not (data_dir / "questions" / "games").exists()
    left = [json.loads(p.read_text())["db_id"] for p in (tmp_path / "state" / "uploads").glob("*/meta.json")]
    assert left == ["toys"]
    assert sorted(p.name for p in (tmp_path / "state" / "exports").glob("*.zip")) == ["toys.alpha.zip", "toys.zip"]
    assert [j["db_id"] for j in json.loads((tmp_path / "state" / "jobs.json").read_text())["jobs"]] == ["toys"]
    home_jobs = tmp_path / "home" / "abiss-live" / "jobs"
    assert (home_jobs / jobs["toys"]).is_dir() and not (home_jobs / jobs["games"]).exists()


def test_keep_takes_the_name_in_any_case(tmp_path, data_dir, booth, monkeypatch):  # noqa: F811
    """--keep Plan_B keeps plan_b: the id is the lowercase of the name the visitor typed."""
    monkeypatch.setattr(cleanup, "gateway_answers", lambda port: False)
    monkeypatch.setattr(cleanup.LocalPod, "stop", lambda self, cwd: None)
    run(tmp_path, data_dir, "--keep", "Plan_B")
    left = [json.loads(p.read_text())["db_id"] for p in (tmp_path / "state" / "uploads").glob("*/meta.json")]
    assert left == ["plan_b"]
