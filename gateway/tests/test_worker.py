"""The resident ABISS worker (worker.py, worker.sh) and the resident run.sh / bench.sh, against a fake ABISS checkout:
its do_question_generation and do_interaction write what the real ones would, and its ModelVLLM counts the engines that
a warm-up and the jobs start. No GPU, no vLLM."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from abiss_gateway.jobs import MODELS, RunSettings, resident_bench_script, resident_run_script, worker_machine_toml
from abiss_gateway.manager import JobManager, Phase, worker_file
from abiss_gateway.pod import LocalPod

from test_manager import sqlite_dir, tick_until  # noqa: F401 (fixture)

# The fake ABISS: the engines that ModelVLLM starts are counted in engines.log (one line per start), so that a test sees
# whether a job loaded a model again. A model name holding "BOOM" fails its main; SLOW in the argv waits for a file.
FAKE = {
    "models/__init__.py": "",
    "models/model_vllm.py": """
import json, os
_SLEEPING_ENGINES = {}
class _Engine:
    def __init__(self):
        self.users, self.asleep = 0, False
class ModelVLLM:
    def __init__(self, model_name, sampling_kwargs=None, model_kwargs=None, max_batch_size=1, copy_max_tokens=1, sleep_level=None):
        self.key = json.dumps([os.path.realpath(model_name), model_kwargs, sleep_level], sort_keys=True)
        self.name = model_name
    def init(self):
        e = _SLEEPING_ENGINES.get(self.key)
        if e is None:
            e = _SLEEPING_ENGINES[self.key] = _Engine()
            with open(os.environ['FAKE_ENGINES_LOG'], 'a') as f:
                f.write(self.name + '\\n')
            log = os.environ.get('ABISS_USAGE_LOG')
            if log:
                with open(log, 'a') as f:
                    f.write(json.dumps({'event': 'load', 'model': self.name, 'elapsed_s': 1.0}) + '\\n')
        e.users += 1
        e.asleep = False
    def close(self):
        e = _SLEEPING_ENGINES[self.key]
        e.users -= 1
        if e.users == 0:
            e.asleep = True
""",
    "utils/__init__.py": "",
    "utils/model_configs.py": "def load_engine_overrides(path):\n    return {}\n",
    "fakecommon.py": """
import json, os, sys, time, logging
from models.model_vllm import ModelVLLM
def run(argv, kind, models, out):
    logging.getLogger('abiss').info('%s starts', kind)
    print(f'{kind} prints to stdout')
    print(f'{kind} prints to stderr', file=sys.stderr)
    for m in models:
        model = ModelVLLM(m, model_kwargs={'tp': 2, 'gpu': 0.85}, sleep_level=1)
        model.init()
        if any('MIDWAY' in a for a in argv):
            raise RuntimeError(f'{kind} broke with a model awake')
        model.close()
    if 'SLOW' in ' '.join(argv):
        while not os.path.exists(os.environ['FAKE_GO']):
            time.sleep(0.02)
    if any('BOOM' in a for a in argv):
        raise RuntimeError(f'{kind} broke')
    with open(os.environ['ABISS_USAGE_LOG'], 'a') as f:
        f.write(json.dumps({'event': 'end', 'outcome': 'finished'}) + '\\n')
    for o in out:
        os.makedirs(os.path.dirname(o), exist_ok=True)
        with open(o, 'w') as f:
            f.write('[{"question": "q"}]' if o.endswith('questions.json') else '{}')
        if not o.endswith('questions.json'):
            with open(o[:-5] + '_council_tracking.json', 'w') as f:
                f.write('{}')
""",
    "do_question_generation.py": """
import os
from fakecommon import run
MODELS = os.environ['FAKE_MODELS'].split(',')
def main(argv=None):
    out = [argv[argv.index('--output_path') + 1]]
    run(argv, 'generation', MODELS, out)
""",
    "do_interaction.py": """
import argparse, os
from fakecommon import run
def parse_args(argv):
    p = argparse.ArgumentParser()
    for a in ('--machine', '--db_name', '--db_root_path', '--question_path', '--config', '--intermediate_results_folder'):
        p.add_argument(a)
    for a in ('--model_names', '--system_models', '--output_paths', '--db_ids'):
        p.add_argument(a, nargs='+')
    args = p.parse_args(argv)
    args.engine_overrides = None
    args.council_sleep_level = 1
    return args, {}
def engine_kwargs(model_name, args, overrides):
    return {'tp': 2, 'gpu': 0.85}
def main(argv=None):
    args, _ = parse_args(argv)
    run(argv, 'benchmark', args.system_models, args.output_paths)
""",
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A pod home with abiss-live/ABISS-dev (the fake), models/, worker/ (the gateway's files) and an empty env.sh."""
    h = tmp_path / "home"
    abiss = h / "abiss-live" / "ABISS-dev"
    for rel, text in FAKE.items():
        (abiss / rel).parent.mkdir(parents=True, exist_ok=True)
        (abiss / rel).write_text(text)
    for m in MODELS:
        (h / "abiss-live" / "models" / m).mkdir(parents=True)
    w = h / "abiss-live" / "worker"
    w.mkdir(parents=True)
    (w / "worker.py").write_text(worker_file("worker.py"))
    (w / "worker.sh").write_text(worker_file("worker.sh"))
    (w / "machine.toml").write_text(worker_machine_toml(str(h)))
    (h / "abiss-live" / "env.sh").write_text("")
    models = ",".join(str(h / "abiss-live" / "models" / m) for m in MODELS)
    for k, v in {"HOME": str(h), "ABISS_WORKER_PYTHON": sys.executable, "FAKE_ENGINES_LOG": str(tmp_path / "engines.log"),
                 "FAKE_MODELS": models, "FAKE_GO": str(tmp_path / "go"), "ABISS_WORKER_POLL_S": "0.05",
                 "ABISS_WORKER_HEARTBEAT_S": "0.1", "ABISS_WORKER_STOP_GRACE_S": "2"}.items():
        monkeypatch.setenv(k, v)
    yield h
    subprocess.run(["bash", str(w / "worker.sh"), "stop"], capture_output=True)


def wsh(home: Path, *args: str, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(home / "abiss-live" / "worker" / "worker.sh"), *args], capture_output=True,
                          text=True, check=check)


def wait(pred, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def state(home: Path) -> dict:
    try:
        return json.loads((home / "abiss-live" / "worker" / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def engines(tmp_path) -> list[str]:
    p = tmp_path / "engines.log"
    return p.read_text().split() if p.exists() else []


def test_the_worker_warms_the_three_models_once_and_stops(home, tmp_path):
    wsh(home, "start")
    wait(lambda: state(home).get("state") == "ready")
    assert state(home)["engines"] == 3 and len(engines(tmp_path)) == 3
    usage = (home / "abiss-live" / "worker" / "usage.jsonl").read_text().splitlines()
    assert [json.loads(line)["event"] for line in usage] == ["load"] * 3
    assert wsh(home, "running", check=False).returncode == 0
    wsh(home, "start")  # idempotent: the same worker
    assert len(engines(tmp_path)) == 3
    assert "ready" in wsh(home, "status").stdout
    wsh(home, "stop")
    wait(lambda: wsh(home, "running", check=False).returncode != 0)
    assert wsh(home, "status").stdout.strip() == "stopped"


def run_job(home: Path, script: str, job_dir: Path, name="run.sh") -> subprocess.CompletedProcess:
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / name).parent.mkdir(parents=True, exist_ok=True)
    (job_dir / name).write_text(script)
    return subprocess.run(["bash", name], cwd=job_dir, capture_output=True, text=True, timeout=60)


def test_jobs_run_in_the_worker_without_loading_a_model_again(home, tmp_path):
    job = home / "abiss-live" / "jobs" / "j1"
    r = run_job(home, resident_run_script("j1", ["a", "b"], str(home)), job)
    assert r.returncode == 0, r.stderr
    assert json.loads((job / "status.json").read_text()) == {"phase": "finished", "exit_code": 0}
    assert (job / "run" / "questions" / "questions.json").is_file()
    log = (job / "run" / "logs" / "generation.log").read_text()
    assert "generation starts" in log and "prints to stdout" in log and "prints to stderr" in log
    assert '"end"' in (job / "run" / "usage.jsonl").read_text()
    # the benchmark of the same job, and a second job: no engine is started again
    r = run_job(home, resident_bench_script("j1", ["a", "b"], 1, pod_home=str(home)), job, "bench1/bench.sh")
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in (job / "bench1" / "results").iterdir()) == sorted(
        [f"{m}.json" for m in MODELS] + [f"{m}_council_tracking.json" for m in MODELS])
    assert "benchmark starts" in (job / "bench1" / "logs" / "benchmark.log").read_text()
    assert json.loads((job / "bench1" / "status.json").read_text())["phase"] == "finished"
    r = run_job(home, resident_run_script("j2", "c", str(home)), home / "abiss-live" / "jobs" / "j2")
    assert r.returncode == 0, r.stderr
    assert len(engines(tmp_path)) == 3  # the warm-up's three, never again
    assert state(home)["state"] == "ready"


def test_a_failing_job_fails_with_its_traceback_and_the_worker_lives_on(home, tmp_path):
    job = home / "abiss-live" / "jobs" / "j1"
    script = resident_run_script("j1", "BOOM", str(home))
    r = run_job(home, script, job)
    assert r.returncode == 1
    assert json.loads((job / "status.json").read_text()) == {"phase": "failed", "exit_code": 1}
    log = (job / "run" / "logs" / "generation.log").read_text()
    assert "Traceback" in log and "RuntimeError: generation broke" in log
    assert "ABISS: RuntimeError: generation broke" in r.stderr
    assert not any((home / "abiss-live" / "worker" / "cancel").iterdir())
    assert run_job(home, resident_run_script("j2", "ok", str(home)), home / "abiss-live" / "jobs" / "j2").returncode == 0
    assert len(engines(tmp_path)) == 3


def test_a_stopped_job_ends_the_worker_and_the_next_job_starts_it_again(home, tmp_path):
    job = home / "abiss-live" / "jobs" / "j1"
    job.mkdir(parents=True)
    (job / "run.sh").write_text(resident_run_script("j1", "SLOW", str(home)))
    p = subprocess.Popen(["bash", "run.sh"], cwd=job, start_new_session=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE)
    wait(lambda: state(home).get("state") == "busy")
    pid = state(home)["pid"]
    os.killpg(p.pid, 15)
    p.wait(timeout=10)
    assert json.loads((job / "status.json").read_text()) == {"phase": "failed", "exit_code": 143}
    wait(lambda: wsh(home, "running", check=False).returncode != 0)  # the worker ended its group
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    (tmp_path / "go").write_text("")
    r = run_job(home, resident_run_script("j2", "ok", str(home)), home / "abiss-live" / "jobs" / "j2")
    assert r.returncode == 0, r.stderr
    assert len(engines(tmp_path)) == 6  # a new worker, warmed again


def test_while_the_worker_warms_up_run_sh_says_so(home, tmp_path, monkeypatch):
    # a slow warm-up: the fake's model init waits for the go file
    model_vllm = home / "abiss-live" / "ABISS-dev" / "models" / "model_vllm.py"
    model_vllm.write_text(model_vllm.read_text().replace(
        "    def init(self):\n", "    def init(self):\n        import time\n"
        "        while not os.path.exists(os.environ['FAKE_GO']): time.sleep(0.02)\n"))
    job = home / "abiss-live" / "jobs" / "j1"
    job.mkdir(parents=True)
    (job / "run.sh").write_text(resident_run_script("j1", "ok", str(home)))
    p = subprocess.Popen(["bash", "run.sh"], cwd=job, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wait(lambda: (job / "status.json").exists() and json.loads((job / "status.json").read_text()).get("step") == "worker")
    time.sleep(0.5)
    assert json.loads((job / "status.json").read_text()) == {"phase": "started", "exit_code": None, "step": "worker"}
    (tmp_path / "go").write_text("")
    assert p.wait(timeout=30) == 0


def test_a_resident_gateway_job_benchmarks_and_ends_ready(home, tmp_path, sqlite_dir):  # noqa: F811
    imported = []
    pod = LocalPod(home)
    mgr = JobManager(pod, tmp_path / "state", lambda job, run: imported.append(run), pod_home=str(home),
                     on_benchmark=lambda job, bench: imported.append(bench), resident=True)
    shutil.rmtree(home / "abiss-live" / "worker")  # the gateway sends the worker's files itself
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run())
    assert job.resident and job.benchmark and "worker.sh" in job.script
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED), timeout=60)
    assert job.phase is Phase.READY, job.message
    assert [p.name for p in imported] == ["run", "bench1"]
    assert (home / "abiss-live" / "worker" / "worker.py").read_text() == worker_file("worker.py")
    assert len(engines(tmp_path)) == 3


def test_a_job_that_fails_with_a_model_awake_ends_the_worker_and_the_next_job_starts_clean(home, tmp_path):
    job = home / "abiss-live" / "jobs" / "j1"
    r = run_job(home, resident_run_script("j1", "MIDWAY", str(home)), job)
    assert r.returncode == 1
    assert "RuntimeError: generation broke with a model awake" in (job / "run" / "logs" / "generation.log").read_text()
    wait(lambda: wsh(home, "running", check=False).returncode != 0)  # it ended its group after writing the outcome
    assert "awake or in use" in (home / "abiss-live" / "worker" / "logs" / "worker.log").read_text()
    r = run_job(home, resident_run_script("j2", "ok", str(home)), home / "abiss-live" / "jobs" / "j2")
    assert r.returncode == 0, r.stderr
    assert len(engines(tmp_path)) == 6  # a new worker, warmed again: never an engine beside an awake one
