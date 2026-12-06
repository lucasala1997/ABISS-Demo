"""The benchmark phase of a job (v4): after the import of its generation, bench<n>/bench.sh runs on the pod and its
dialogues are imported. JobManager on a LocalPod, with a fake run.sh and a fake bench.sh (manager.bench_script patched)."""
import dataclasses
import json
import time
from pathlib import Path

import pytest

from abiss_gateway import manager as manager_module
from abiss_gateway.jobs import MODELS, RunSettings
from abiss_gateway.manager import (BENCH_FAILED, BENCH_NO_RESULTS, DIALOGUE_IMPORT_FAILED, Job, JobManager, Phase,
                                   accepted_questions)
from abiss_gateway.pod import LocalPod

from test_manager import job_dir, sqlite_dir, stop_started_jobs, tick_until  # noqa: F401 (fixtures)

# run.sh: a finished generation with one accepted question (or none, with NONE in its environment of the test)
RUN = """#!/bin/bash
set -eu
mkdir -p run/logs run/questions run/intermediate/toy
printf '{"phase": "started", "exit_code": null}\\n' > status.json
echo '{}' > run/intermediate/toy/intermediate_initial.json
echo 'QUESTIONS' > run/questions/questions.json
echo '{"event": "end", "outcome": "finished", "error_type": null}' >> run/usage.jsonl
printf '{"phase": "finished", "exit_code": 0}\\n' > status.json
"""
ONE = RUN.replace("QUESTIONS", '[{"question": "q"}]')
NONE = RUN.replace("QUESTIONS", "[]")

# bench.sh, run from the job folder as bench<n>/bench.sh: waits for bgo, then writes the result files (or fails, with
# BENCH_FAIL in the job folder)
FAKE_BENCH = """#!/bin/bash
set -eu
B="$(dirname "${BASH_SOURCE[0]}")"
mkdir -p "$B/results" "$B/logs"
echo x >> "$B/launches"
printf '{"phase": "started", "exit_code": null}\\n' > "$B/status.json"
echo '{"event": "generate", "stage": "system_response", "model": "/m/gpt-oss-120b"}' >> "$B/usage.jsonl"
n=0; while [ ! -f bgo ]; do sleep 0.02; n=$((n+1)); [ $n -lt 1000 ] || exit 1; done
if [ -f BENCH_FAIL ]; then
    echo "Traceback (most recent call last):" >> "$B/logs/benchmark.log"
    echo "RuntimeError: the simulated user broke" >> "$B/logs/benchmark.log"
    printf '{"phase": "failed", "exit_code": 1}\\n' > "$B/status.json"
    exit 1
fi
for m in MODELS; do echo '{}' > "$B/results/$m.json"; echo '{}' > "$B/results/${m}_council_tracking.json"; done
printf '{"phase": "finished", "exit_code": 0}\\n' > "$B/status.json"
""".replace("MODELS", " ".join(MODELS))


class Imports:
    """on_finished and on_benchmark: records the calls; raises while `fail` is set."""

    def __init__(self):
        self.generation: list[Path] = []
        self.dialogues: list[Path] = []
        self.fail = False

    def on_finished(self, job: Job, run_dir: Path) -> None:
        assert job.phase is Phase.IMPORTING
        self.generation.append(run_dir)

    def on_benchmark(self, job: Job, bench: Path) -> None:
        assert job.phase is Phase.BENCHMARKING and job.generation_imported
        if self.fail:
            raise RuntimeError("the importer refused the dialogues")
        assert sorted(p.name for p in (bench / "results").iterdir()) == sorted(
            [f"{m}.json" for m in MODELS] + [f"{m}_council_tracking.json" for m in MODELS])
        self.dialogues.append(bench)


@pytest.fixture(autouse=True)
def fake_bench(monkeypatch):
    monkeypatch.setattr(manager_module, "bench_script", lambda job_id, db_ids, attempt, extras=(), council=None: FAKE_BENCH)


def make(tmp_path, imports: Imports, benchmark: bool = True) -> JobManager:
    pod = LocalPod(tmp_path / "home")
    return JobManager(pod, tmp_path / "state", imports.on_finished, pod_home=str(pod.home),
                      on_benchmark=imports.on_benchmark if benchmark else None)


def test_a_job_benchmarks_after_its_generation_and_ends_ready(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    assert job.benchmark
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.BENCHMARKING and j.bench_started is not None)
    assert job.generation_imported and job.bench_attempt == 1 and len(imp.generation) == 1
    d = tmp_path / "home" / job_dir(job)
    assert (d / "bench1" / "bench.sh").read_text() == FAKE_BENCH
    assert 'kind = "benchmark"' in (d / "bench1" / "benchmark.toml").read_text()
    job = tick_until(mgr, job.id, lambda j: j.message.startswith("Benchmark: "))
    assert job.message == "Benchmark: GPT-OSS answers as the system under test"
    (d / "bgo").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert imp.dialogues == [tmp_path / "state" / "jobs" / job.id / "bench1"]
    assert (d / "bench1" / "launches").read_text() == "x\n"
    mgr.tick()
    assert mgr.get(job.id) == job and len(imp.dialogues) == 1


def test_a_generation_without_accepted_questions_ends_ready_without_benchmark(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), NONE)
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert job.generation_imported and job.bench_attempt == 0 and imp.dialogues == []
    assert not (tmp_path / "home" / job_dir(job) / "bench1").exists()


def test_without_on_benchmark_or_with_one_model_a_job_ends_at_its_import(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp, benchmark=False)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    assert not job.benchmark
    assert tick_until(mgr, job.id, lambda j: j.phase is Phase.READY).bench_attempt == 0
    one = make(tmp_path / "one", imp).submit("toy", sqlite_dir, RunSettings.mini_run(single_model=True), ONE)
    assert not one.benchmark  # the simulated user of the benchmark is the council of three


def test_a_failed_benchmark_keeps_the_questions_and_retries_in_a_new_folder(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.bench_started is not None))
    (d / "BENCH_FAIL").write_text("")
    (d / "bgo").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == f"{BENCH_FAILED}: RuntimeError: the simulated user broke"
    assert job.generation_imported and mgr.can_retry_benchmark(job) and mgr.can_retry_import(job)
    (d / "BENCH_FAIL").unlink()
    again = mgr.retry_benchmark(job.id)
    assert again.phase is Phase.BENCHMARKING and again.bench_attempt == 2 and again.bench_started is None
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert len(imp.generation) == 1  # the questions were not imported again
    assert imp.dialogues == [tmp_path / "state" / "jobs" / job.id / "bench2"]


def test_cancel_during_the_benchmark_stops_it_and_a_retry_runs_it_again(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    job = tick_until(mgr, job.id, lambda j: j.bench_started is not None)
    d = tmp_path / "home" / job_dir(job)
    tick_until(mgr, job.id, lambda j: (d / "bench1" / "status.json").is_file())
    cancelled = mgr.cancel(job.id)
    assert cancelled.phase is Phase.CANCELLED and cancelled.generation_imported
    (d / "bgo").write_text("")
    time.sleep(0.3)
    assert json.loads((d / "bench1" / "status.json").read_text())["phase"] == "started"  # killed before its results
    assert mgr.can_retry_benchmark(cancelled)
    mgr.retry_benchmark(job.id)
    assert tick_until(mgr, job.id, lambda j: j.phase is Phase.READY).bench_attempt == 2


def test_a_failed_dialogue_import_is_imported_again_without_a_new_benchmark(tmp_path, sqlite_dir):
    imp = Imports()
    imp.fail = True
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.bench_started is not None))
    (d / "bgo").write_text("")
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == f"{DIALOGUE_IMPORT_FAILED}: the importer refused the dialogues" and job.bench_done
    imp.fail = False
    again = mgr.retry_benchmark(job.id)
    assert again.bench_attempt == 1 and again.bench_done
    tick_until(mgr, job.id, lambda j: j.phase is Phase.READY)
    assert (d / "bench1" / "launches").read_text() == "x\n"  # not run again
    assert len(imp.dialogues) == 1


def test_a_benchmark_without_its_result_files_fails(tmp_path, sqlite_dir, monkeypatch):
    monkeypatch.setattr(manager_module, "bench_script",
                        lambda *a, **kw: FAKE_BENCH.replace(f"for m in {' '.join(MODELS)};", f"for m in {MODELS[0]};"))
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.bench_started is not None))
    (d / "bgo").write_text("")
    assert tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED).message == BENCH_NO_RESULTS


def test_a_restart_during_the_benchmark_does_not_start_it_twice(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    job = tick_until(mgr, job.id, lambda j: j.bench_started is not None)
    d = tmp_path / "home" / job_dir(job)
    # the start's response is lost: the saved job says not started, the pod has the marker
    mgr._update(job.id, bench_started=None)
    again = make(tmp_path, imp)
    tick_until(again, job.id, lambda j: j.bench_started is not None)
    (d / "bgo").write_text("")
    tick_until(again, job.id, lambda j: j.phase is Phase.READY)
    assert (d / "bench1" / "launches").read_text() == "x\n"


def test_accepted_questions(tmp_path):
    assert accepted_questions(tmp_path) == 0
    (tmp_path / "questions").mkdir()
    (tmp_path / "questions" / "questions.json").write_text('[{"a": 1}, {"b": 2}]')
    assert accepted_questions(tmp_path) == 2
    (tmp_path / "questions" / "questions.json").write_text("not json")
    assert accepted_questions(tmp_path) == 0


def test_an_older_jobs_json_loads_without_the_benchmark_fields(tmp_path, sqlite_dir):
    imp = Imports()
    mgr = make(tmp_path, imp)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    state = tmp_path / "state" / "jobs.json"
    data = json.loads(state.read_text())
    for k in ("benchmark", "generation_imported", "bench_attempt", "bench_started", "bench_done"):
        data["jobs"][0].pop(k)
    state.write_text(json.dumps(data))
    old = make(tmp_path, imp).get(job.id)
    assert not old.benchmark and not old.generation_imported and old.bench_attempt == 0


class HeldPod(LocalPod):
    """A LocalPod whose job group looks alive for `held` probes once armed (after the import of the questions: the
    generation's workers outlive its run.sh)."""

    def __init__(self, home, held: int):
        super().__init__(home)
        self.held = held
        self.armed = False
        self.stops = 0

    def running(self, cwd):
        if self.armed and self.held > 0:
            self.held -= 1
            return True
        return super().running(cwd)

    def stop(self, cwd):
        self.stops += 1
        super().stop(cwd)


def held_manager(tmp_path, held: int, clock=None):
    imp = Imports()
    pod = HeldPod(tmp_path / "home", held)
    on_finished = imp.on_finished

    def arm(job, run_dir):
        on_finished(job, run_dir)
        pod.armed = True
    kw = {"clock": clock} if clock else {}
    return JobManager(pod, tmp_path / "state", arm, pod_home=str(pod.home), on_benchmark=imp.on_benchmark, **kw), pod


def test_the_benchmark_waits_for_the_jobs_last_group_before_it_starts(tmp_path, sqlite_dir):
    mgr, pod = held_manager(tmp_path, held=3)
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    job = tick_until(mgr, job.id, lambda j: j.message.endswith("free the GPUs"))
    assert job.bench_started is None and not (tmp_path / "home" / job_dir(job) / "bench1" / "launched").exists()
    stops = pod.stops
    job = tick_until(mgr, job.id, lambda j: j.bench_started is not None)
    assert pod.held == 0 and pod.stops > stops


def test_a_group_that_never_goes_fails_the_benchmark_instead_of_sharing_the_gpus(tmp_path, sqlite_dir):
    now = [1000.0]
    mgr, pod = held_manager(tmp_path, held=10**6, clock=lambda: now[0])
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), ONE)
    tick_until(mgr, job.id, lambda j: j.message.endswith("free the GPUs"))
    now[0] += manager_module.LINGER_MAX_S
    job = tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED)
    assert job.message == manager_module.BENCH_GPUS_HELD and mgr.can_retry_benchmark(job)
    assert not (tmp_path / "home" / job_dir(job) / "bench1" / "launched").exists()


# --- a smaller system under test (gateway --extra-system) ----------------------------------------------------------------

def test_a_smaller_system_joins_the_benchmark_and_its_result_files_are_required(tmp_path, sqlite_dir, monkeypatch):
    seen: list[tuple] = []

    def bench(job_id, db_ids, attempt, extras=(), council=None):
        seen.append(tuple(extras))
        # the fake writes the three models' files only: the job must fail, since the smaller system has none
        return FAKE_BENCH
    monkeypatch.setattr(manager_module, "bench_script", bench)
    imp = Imports()
    mgr = make(tmp_path, imp)
    settings = dataclasses.replace(RunSettings.mini_run(), extra_systems=("Qwen2.5-7B-Instruct",))
    job = mgr.submit("toy", sqlite_dir, settings, ONE)
    assert job.settings["extra_systems"] == ["Qwen2.5-7B-Instruct"]
    d = tmp_path / "home" / job_dir(tick_until(mgr, job.id, lambda j: j.bench_started is not None))
    assert seen == [("Qwen2.5-7B-Instruct",)]
    (d / "bgo").write_text("")
    assert tick_until(mgr, job.id, lambda j: j.phase is Phase.FAILED).message == BENCH_NO_RESULTS
