"""The council profiles (gateway --council paper|light, --tensor-parallel): the paper's council stays the default with
the files of before, and the light council changes every file and answer that names the models or their engines."""
import dataclasses
import json
import os
import subprocess
import sys
import tomllib

import pytest

from abiss_gateway import __main__ as main_module
from abiss_gateway import manager as manager_module
from abiss_gateway import worker as worker_module
from abiss_gateway import worker_ctl
from abiss_gateway.jobs import (LIGHT_FAST, LIGHT_NEMOTRON, AWAKE_MODELS, AWAKE_SHARES, BACKEND_SERVER, COUNCIL_SIZE_ERROR, COUNCILS, EXTRA_PAPER_ERROR, LIGHT,
                                LIVE_MODELS, MODELS, PAPER, RunSettings, SettingsError, bench_script, benchmark_toml,
                                council, council_of, engine_overrides_json, machine_toml, protocol_toml,
                                resident_bench_script, run_script, worker_settings)
from abiss_gateway.manager import JobManager, Phase
from abiss_gateway.pod import LocalPod
from abiss_gateway.progress import SHORT_NAMES, benchmark_message
from abiss_gateway.server import create_app

from test_manager import job_dir, sqlite_dir, tick_until  # noqa: F401 (fixture)
from test_server import data_dir, gui_dist, tc  # noqa: F401 (fixtures)
from test_worker import engines, home, state, wait, wsh  # noqa: F401 (fixture)

LIGHT_MODELS = ("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", "Inkling-2-Mini")
LIGHT_SHARES = {"gemma-4-26B-A4B-it": 0.30, "Qwen3.6-35B-A3B-FP8": 0.26, "Inkling-2-Mini": 0.22}


# --- the profiles ---------------------------------------------------------------------------------------------------

def test_the_paper_profile_holds_the_values_of_before_and_the_light_one_its_own():
    assert {k: COUNCILS[k] for k in ("paper", "light", "light-fast", "light-nemotron")} == {
        "paper": PAPER, "light": LIGHT, "light-fast": LIGHT_FAST, "light-nemotron": LIGHT_NEMOTRON}
    assert set(COUNCILS) == {"paper", "light", "light-fast", "light-nemotron", "light-gptoss", "light-fast-q",
                             "light-gptoss-q", "light-mirror"}
    assert (PAPER.models, PAPER.live_models, PAPER.awake, PAPER.awake_shares) == (MODELS, LIVE_MODELS, AWAKE_MODELS,
                                                                                  AWAKE_SHARES)
    assert (PAPER.tensor_parallel_size, PAPER.gpu_share_sleep, PAPER.gpu_share, PAPER.sampling) == (2, 0.85, 0.9,
                                                                                                    "sampling.json")
    assert not PAPER.all_awake and PAPER.extra_systems == ("Qwen2.5-7B-Instruct",)
    assert LIGHT.models == LIGHT_MODELS and LIGHT.awake == LIGHT_MODELS and LIGHT.all_awake
    assert LIGHT.awake_shares == LIGHT_SHARES and LIGHT.tensor_parallel_size == 2
    assert LIGHT.live_models == () and LIGHT.extra_systems == () and LIGHT.sampling == "sampling_light.json"
    assert PAPER.venv == ".venv" and LIGHT.venv == ".venv-light"
    assert {SHORT_NAMES[m] for m in LIGHT_MODELS} == {"Gemma 4", "Qwen3.6", "Inkling 2 Mini"}
    # the three engines awake together, each with its weights (24, 17.5 and 9.5 GiB of 140 per GPU at tensor parallel 2)
    for m, weights in zip(LIGHT_MODELS, (24, 17.5, 9.5)):
        assert LIGHT_SHARES[m] * 140 > weights + 10
    assert sum(LIGHT_SHARES.values()) <= 0.8


def test_the_booth_profile_light_gptoss_q():
    """The council of the booth's runs (5-6 Dec 2026): Gemma 4 and gpt-oss-20b on GPU 1, Qwen3.6 alone on GPU 0."""
    c = council("light-gptoss-q")
    assert c.models == ("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", "gpt-oss-20b") and c.all_awake
    assert c.sampling == "sampling_light.json" and c.venv == ".venv-light"
    assert {m: e["cuda_visible_devices"] for m, e in c.engine_extra.items()} == {
        "gemma-4-26B-A4B-it": "1", "Qwen3.6-35B-A3B-FP8": "0", "gpt-oss-20b": "1"}
    assert SHORT_NAMES["gpt-oss-20b"] == "GPT-OSS-20B"
    # the two GPUs' shares: Qwen3.6 alone on GPU 0, the two others together on GPU 1
    assert c.awake_shares["Qwen3.6-35B-A3B-FP8"] <= 0.9
    assert c.awake_shares["gemma-4-26B-A4B-it"] + c.awake_shares["gpt-oss-20b"] <= 0.9


def test_a_profile_is_chosen_by_name_and_tensor_parallel_4_applies_only_when_given():
    assert council() is PAPER and council("light") is LIGHT
    assert council("light", 4).tensor_parallel_size == 4 and council("light", 4).models == LIGHT_MODELS
    assert council("paper", 2) == PAPER
    with pytest.raises(SettingsError, match="Unknown council"):
        council("heavy")
    with pytest.raises(SettingsError, match="Tensor parallel"):
        council("light", 3)
    assert council_of(LIGHT_MODELS) is LIGHT and council_of(LIGHT_MODELS[:1]) is LIGHT
    assert council_of(MODELS) is PAPER and council_of(["other"]) is None and council_of([]) is None


def test_run_settings_with_the_light_council():
    s = RunSettings.mini_run(council=LIGHT)
    assert s.models == LIGHT_MODELS
    s.validate(council=LIGHT)
    assert RunSettings.mini_run().models == MODELS
    RunSettings.mini_run(single_model=True, council=LIGHT).validate(council=LIGHT)  # one model, in process
    with pytest.raises(SettingsError, match="Unknown model: gpt-oss-120b"):
        RunSettings.mini_run().validate(council=LIGHT)
    with pytest.raises(SettingsError, match="Unknown model: gemma"):
        s.validate()  # the paper's council by default
    with pytest.raises(SettingsError, match=COUNCIL_SIZE_ERROR):
        RunSettings(**{**s.__dict__, "models": LIGHT_MODELS[:2]}).validate(council=LIGHT)
    with pytest.raises(SettingsError, match="Live mode serves the paper's council only"):
        RunSettings.mini_run(single_model=True, council=LIGHT).validate(single_model=True, council=LIGHT)
    with pytest.raises(SettingsError) as e:
        RunSettings(**{**s.__dict__, "extra_systems": ("Qwen2.5-7B-Instruct",)}).validate(council=LIGHT)
    assert str(e.value) == EXTRA_PAPER_ERROR


# --- the files of a job ---------------------------------------------------------------------------------------------

def test_the_protocol_and_the_benchmark_name_the_light_models_and_their_sampling_file():
    doc = tomllib.loads(protocol_toml(RunSettings.mini_run(council=LIGHT), "toy", LIGHT))
    assert doc["protocol"]["model_names"] == list(LIGHT_MODELS)
    assert doc["protocol"]["sampling_overrides"].endswith("/abiss-live/abiss/configs/sampling_light.json")
    bench = tomllib.loads(benchmark_toml(council=LIGHT))
    assert bench["protocol"]["model_names"] == list(LIGHT_MODELS)
    assert bench["protocol"]["sampling_overrides"].endswith("/abiss-live/abiss/configs/sampling_light.json")
    # the paper's keep sampling.json
    assert tomllib.loads(benchmark_toml())["protocol"]["sampling_overrides"].endswith("/configs/sampling.json")
    assert tomllib.loads(protocol_toml(RunSettings.mini_run(), "toy"))["protocol"]["sampling_overrides"].endswith(
        "/configs/sampling.json")


@pytest.mark.parametrize("tp", [None, 4])
def test_the_machine_toml_of_the_light_council(tp):
    c = council("light", tp)
    want = tp or 2
    awake = tomllib.loads(machine_toml("abiss-live/jobs/j1", "/home/x", two_awake=True, council=c))
    for section in ("generation", "benchmark"):
        assert awake[section]["tensor_parallel_size"] == want
        assert awake[section]["engine_overrides"] == "/home/x/abiss-live/worker/engine_overrides.json"
        assert "gpu_memory_utilization" not in awake[section]
    assert awake["generation"]["sleep_level"] == 1 and awake["benchmark"]["council_sleep_level"] == 1
    # without the resident worker: each engine in turn, with the share of a sleeping council
    alone = tomllib.loads(machine_toml("abiss-live/jobs/j1", "/home/x", council=c))
    assert alone["generation"]["gpu_memory_utilization"] == 0.85 and alone["benchmark"]["tensor_parallel_size"] == want
    assert tomllib.loads(machine_toml("j", sleep=False, council=c))["generation"]["gpu_memory_utilization"] == 0.9


def test_the_bench_scripts_of_the_light_council_test_its_three_models():
    for script in (bench_script("j1", "toy", 1, council=LIGHT),
                   resident_bench_script("j1", "toy", 1, pod_home="/home/x", council=LIGHT)):
        for m in LIGHT_MODELS:
            assert f"models/{m}" in script and f"results/{m}.json" in script
        assert not any(m in script for m in MODELS)
    with pytest.raises(SettingsError, match="Unknown model for the benchmark"):
        bench_script("j1", "toy", 1, models=MODELS, council=LIGHT)
    with pytest.raises(SettingsError, match="Unknown smaller system"):
        bench_script("j1", "toy", 1, extras=("Qwen2.5-7B-Instruct",), council=LIGHT)


def test_the_scripts_of_the_light_council_run_abiss_with_its_own_python():
    light = [run_script("j1", "toy", council=LIGHT), run_script("j1", ["a", "b"], council=LIGHT),
             bench_script("j1", "toy", 1, council=LIGHT)]
    for script in light:
        assert '"$ABISS_HOME/.venv-light/bin/python"' in script and "/.venv/" not in script
    for script in (run_script("j1", "toy"), bench_script("j1", "toy", 1)):
        assert '"$ABISS_HOME/.venv/bin/python"' in script and ".venv-light" not in script
    # the live mode is the paper's: its run.sh keeps .venv whatever the profile
    assert '"$ABISS_HOME/.venv/bin/python"' in run_script("j1", "toy", backend=BACKEND_SERVER, model=MODELS[0],
                                                           council=LIGHT)


def test_the_worker_files_of_the_light_council_keep_its_three_models_awake():
    files = dict(worker_settings("/home/x", True, council("light", 4)))
    assert json.loads(files["awake.json"]) == list(LIGHT_MODELS)
    assert json.loads(files["engine_overrides.json"]) == {m: {"gpu_memory_utilization": v} for m, v in
                                                          LIGHT_SHARES.items()}
    assert files["engine_overrides.json"] == engine_overrides_json(LIGHT)
    assert json.loads(files["council.json"]) == {"council": "light", "models": list(LIGHT_MODELS), "extra_models": [],
                                                 "venv": ".venv-light"}
    machine = tomllib.loads(files["machine.toml"])
    assert machine["benchmark"]["tensor_parallel_size"] == 4 and "engine_overrides" in machine["benchmark"]
    paper = dict(worker_settings("/home/x", False))
    assert json.loads(paper["awake.json"]) == [] and json.loads(paper["council.json"])["models"] == list(MODELS)


# --- the manager ----------------------------------------------------------------------------------------------------

RUN = """#!/bin/bash
set -eu
mkdir -p run/logs run/questions run/intermediate/toy
echo '{}' > run/intermediate/toy/intermediate_initial.json
echo '[{"question": "q"}]' > run/questions/questions.json
echo '{"event": "end", "outcome": "finished", "error_type": null}' >> run/usage.jsonl
printf '{"phase": "finished", "exit_code": 0}\\n' > status.json
"""
FAKE_BENCH = """#!/bin/bash
set -eu
B="$(dirname "${BASH_SOURCE[0]}")"
mkdir -p "$B/results"
echo '{"event": "generate", "stage": "system_response", "model": "/m/gemma-4-26B-A4B-it"}' >> "$B/usage.jsonl"
for m in MODELS; do echo '{}' > "$B/results/$m.json"; echo '{}' > "$B/results/${m}_council_tracking.json"; done
printf '{"phase": "finished", "exit_code": 0}\\n' > "$B/status.json"
""".replace("MODELS", " ".join(LIGHT_MODELS))


def test_a_light_job_benchmarks_after_its_generation_with_the_light_council(tmp_path, sqlite_dir, monkeypatch):
    seen = []

    def bench(job_id, db_ids, attempt, extras=(), council=None):
        seen.append(council)
        return FAKE_BENCH
    monkeypatch.setattr(manager_module, "bench_script", bench)
    monkeypatch.setattr(manager_module, "FINISH_WAIT_S", 0)
    dialogues = []
    pod = LocalPod(tmp_path / "home")
    c = council("light", 4)
    mgr = JobManager(pod, tmp_path / "state", lambda job, run: None, pod_home=str(pod.home), council=c,
                     on_benchmark=lambda job, bench: dialogues.append(sorted(p.name for p in (bench / "results").iterdir())))
    with pytest.raises(SettingsError, match="Unknown model"):
        mgr.submit("toy", sqlite_dir, RunSettings.mini_run(), RUN)  # the paper's models
    generated = mgr.generated_script("j1", "toy", RunSettings.mini_run(council=c))
    assert '"$ABISS_HOME/.venv-light/bin/python"' in generated
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(council=c), RUN)
    assert job.benchmark and job.settings["models"] == list(LIGHT_MODELS)
    plain = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(council=c))
    assert plain.script == mgr.generated_script(plain.id, "toy", RunSettings.mini_run(council=c))
    assert not mgr.is_edited(dataclasses.replace(plain, edited=None))  # recognised as generated, with .venv-light
    mgr.cancel(plain.id)
    d = tmp_path / "home" / job_dir(job)
    job = tick_until(mgr, job.id, lambda j: j.phase in (Phase.READY, Phase.FAILED))
    assert job.phase is Phase.READY, job.message
    assert seen == [c] and dialogues == [sorted([f"{m}.json" for m in LIGHT_MODELS] +
                                                [f"{m}_council_tracking.json" for m in LIGHT_MODELS])]
    protocol = tomllib.loads((d / "protocol.toml").read_text())["protocol"]
    assert protocol["model_names"] == list(LIGHT_MODELS) and protocol["sampling_overrides"].endswith("sampling_light.json")
    assert tomllib.loads((d / "machine.toml").read_text())["generation"]["tensor_parallel_size"] == 4
    bench_toml = tomllib.loads((d / "bench1" / "benchmark.toml").read_text())["protocol"]
    assert bench_toml["model_names"] == list(LIGHT_MODELS) and bench_toml["sampling_overrides"].endswith(
        "sampling_light.json")
    assert benchmark_message('{"event": "generate", "stage": "system_response", "model": "/m/gemma-4-26B-A4B-it"}') == \
        "Benchmark: Gemma 4 answers as the system under test"


def test_a_resident_light_gateway_keeps_all_three_awake_without_two_awake(tmp_path, sqlite_dir):
    pod = LocalPod(tmp_path / "home")
    mgr = JobManager(pod, tmp_path / "state", lambda job, run: None, pod_home=str(pod.home), resident=True,
                     council=LIGHT)
    assert mgr.two_awake
    # a run.sh that does nothing: the files are what this test reads
    job = mgr.submit("toy", sqlite_dir, RunSettings.mini_run(council=LIGHT), "#!/bin/bash\nexit 0\n")
    tick_until(mgr, job.id, lambda j: j.started is not None)
    w = tmp_path / "home" / "abiss-live" / "worker"
    assert json.loads((w / "awake.json").read_text()) == list(LIGHT_MODELS)
    assert json.loads((w / "council.json").read_text())["models"] == list(LIGHT_MODELS)
    assert json.loads((w / "engine_overrides.json").read_text())["Inkling-2-Mini"] == {"gpu_memory_utilization": 0.22}
    # the job's engines are those of the warm-up: the same [benchmark] section as the worker's machine.toml
    job_machine = tomllib.loads((tmp_path / "home" / job_dir(job) / "machine.toml").read_text())
    assert job_machine["benchmark"] == tomllib.loads((w / "machine.toml").read_text())["benchmark"]
    assert job_machine["benchmark"]["engine_overrides"].endswith("abiss-live/worker/engine_overrides.json")
    # the paper's council keeps GPT-OSS alone awake, and only with --two-awake
    assert not JobManager(LocalPod(tmp_path / "h2"), tmp_path / "s2", lambda job, run: None, resident=True).two_awake


@pytest.mark.parametrize("name,two_awake", [("paper", False), ("paper", True), ("light", False)])
def test_worker_ctl_sends_the_files_that_the_gateway_sends(tmp_path, name, two_awake):
    c = council(name)
    mgr = JobManager(LocalPod(tmp_path / "a"), tmp_path / "s", lambda job, run: None, pod_home="/home/x", resident=True,
                     two_awake=two_awake, council=c)
    mgr.send_worker()
    worker_ctl.send(LocalPod(tmp_path / "b"), "/home/x", two_awake, c)
    a, b = (tmp_path / p / "abiss-live" / "worker" for p in ("a", "b"))
    assert sorted(p.name for p in a.iterdir()) == sorted(p.name for p in b.iterdir())
    for f in a.iterdir():
        assert f.read_text() == (b / f.name).read_text(), f.name


# --- the HTTP API and the command line ------------------------------------------------------------------------------

def test_the_settings_of_a_light_gateway_offer_its_models_and_no_smaller_system(tmp_path, data_dir, gui_dist):
    app = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "state", pod=LocalPod(tmp_path / "home"),
                     poll_interval=None, council="light", extra_system=True, on_benchmark=lambda job, bench: None)
    s = tc(app).get("/api/settings").json()
    assert s["models"] == list(LIGHT_MODELS) and s["defaults"]["models"] == list(LIGHT_MODELS)
    assert s["extra_systems"] == []
    paper = create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "s2", pod=LocalPod(tmp_path / "h2"),
                       poll_interval=None)
    assert tc(paper).get("/api/settings").json()["models"] == list(MODELS)
    with pytest.raises(SettingsError, match="Unknown council"):
        create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "s3", pod=LocalPod(tmp_path / "h3"),
                   poll_interval=None, council="heavy")
    with pytest.raises(SettingsError, match="Live mode serves the paper's council only"):
        create_app(data_dir=data_dir, gui_dist=gui_dist, state_dir=tmp_path / "s4", pod=LocalPod(tmp_path / "h4"),
                   poll_interval=None, council="light", council_server=True)


@pytest.fixture
def started(monkeypatch):
    """main() without a server: the keyword arguments that it gives create_app."""
    seen = {}
    monkeypatch.setattr(main_module, "create_app", lambda **kw: seen.update(kw) or object())
    monkeypatch.setattr(main_module.uvicorn, "run", lambda *a, **kw: None)
    return seen


def test_the_command_line_selects_the_council_and_refuses_an_unknown_one(tmp_path, started, capsys):
    base = ["--pod", f"local:{tmp_path}", "--state-dir", str(tmp_path / "state"), "--gui-dir", str(tmp_path)]
    main_module.main(base)
    assert started["council"] == "paper" and started["tensor_parallel"] is None
    main_module.main([*base, "--council", "light", "--tensor-parallel", "4", "--resident"])
    assert started["council"] == "light" and started["tensor_parallel"] == 4
    for bad in (["--council", "heavy"], ["--tensor-parallel", "3"]):
        with pytest.raises(SystemExit):
            main_module.main([*base, *bad])
        assert "invalid choice" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="paper's council only"):
        main_module.main([*base, "--council", "light", "--council-server"])
    with pytest.raises(SystemExit, match="--extra-system"):
        main_module.main([*base, "--council", "light", "--extra-system"])


# --- the resident worker --------------------------------------------------------------------------------------------

def test_warm_models_reads_council_json_else_the_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module, "WORKER", tmp_path)
    assert worker_module.warm_models() == (worker_module.MODELS, worker_module.EXTRA_MODELS)
    assert worker_module.MODELS == list(MODELS)  # ABISS_WORKER_MODELS unset: the paper's three
    (tmp_path / "council.json").write_text(dict(worker_settings(council=LIGHT))["council.json"])
    assert worker_module.warm_models() == (list(LIGHT_MODELS), [])
    (tmp_path / "council.json").write_text("not json")
    assert worker_module.warm_models() == (worker_module.MODELS, worker_module.EXTRA_MODELS)


def test_the_worker_warms_the_light_council_and_restarts_when_the_council_changes(home, tmp_path):
    w = home / "abiss-live" / "worker"
    # the smaller system's folder is on the pod: the light council warms it not
    extra = home / "abiss-live" / "models" / "Qwen2.5-7B-Instruct"
    extra.mkdir(parents=True)
    (extra / "config.json").write_text("{}")
    wsh(home, "start")
    wait(lambda: state(home).get("state") == "ready")
    assert state(home)["engines"] == 4  # no council.json: the paper's three and the smaller system
    first = state(home)["pid"]
    (w / "council.json").write_text(dict(worker_settings(str(home), council=LIGHT))["council.json"])
    restart = wsh(home, "start")  # warmed with other models: stopped and started again
    assert "the council or the engine settings of the warm-up changed" in restart.stdout
    wait(lambda: state(home).get("state") == "ready" and state(home).get("pid") != first)
    assert state(home)["engines"] == 3
    assert [e.rsplit("/", 1)[-1] for e in engines(tmp_path)[4:]] == list(LIGHT_MODELS)
    second = state(home)["pid"]
    wsh(home, "start")  # the same files: the same worker
    assert state(home)["pid"] == second and len(engines(tmp_path)) == 7
    subprocess.run(["bash", str(w / "worker.sh"), "stop"], capture_output=True)


def test_the_worker_starts_with_the_python_environment_of_its_council(home, tmp_path, monkeypatch):
    """No ABISS_WORKER_PYTHON: worker.sh takes bin/python of the environment that council.json names. Only .venv-light
    exists here, so a worker that gets ready ran with it."""
    monkeypatch.delenv("ABISS_WORKER_PYTHON")
    light = home / "abiss-live" / ".venv-light" / "bin"
    light.mkdir(parents=True)
    os.symlink(sys.executable, light / "python")
    w = home / "abiss-live" / "worker"
    (w / "council.json").write_text(dict(worker_settings(str(home), council=LIGHT))["council.json"])
    out = wsh(home, "start").stdout
    assert f"Python: {light / 'python'}" in out
    wait(lambda: state(home).get("state") == "ready")
    assert [e.rsplit("/", 1)[-1] for e in engines(tmp_path)] == list(LIGHT_MODELS)
    wsh(home, "stop")
    # a name that is not a plain folder of abiss-live falls back to .venv; no council.json too
    (w / "council.json").write_text(json.dumps({"models": list(LIGHT_MODELS), "venv": "../elsewhere"}, indent=1))
    assert f"Python: {home / 'abiss-live' / '.venv' / 'bin' / 'python'}" in wsh(home, "start").stdout
    wsh(home, "stop")
    (w / "council.json").unlink()
    assert f"Python: {home / 'abiss-live' / '.venv' / 'bin' / 'python'}" in wsh(home, "start").stdout


def test_the_fast_light_profile_pins_each_model_to_a_gpu_with_its_own_speculative_decoding():
    """light-fast: tensor parallel 1, Gemma 4 and Qwen3.6 on GPU 0, Inkling 2 Mini on GPU 1, MTP for the two that have a
    head; engine_overrides.json carries every setting beside the share, and no GPU is given more than 0.95."""
    overrides = json.loads(engine_overrides_json(LIGHT_FAST))
    assert overrides["Inkling-2-Mini"] == {"gpu_memory_utilization": 0.60, "tensor_parallel_size": 1,
                                           "cuda_visible_devices": "1",
                                           "speculative_config": {"method": "dspark", "num_speculative_tokens": 7}}
    assert overrides["Qwen3.6-35B-A3B-FP8"]["speculative_config"]["method"] == "qwen3_next_mtp"
    per_gpu = {}
    for m, o in overrides.items():
        per_gpu[o["cuda_visible_devices"]] = per_gpu.get(o["cuda_visible_devices"], 0) + o["gpu_memory_utilization"]
    assert max(per_gpu.values()) <= 0.95 and LIGHT_FAST.models == LIGHT.models
    assert "tensor_parallel_size = 1" in machine_toml("abiss-live/jobs/x", council=LIGHT_FAST)


def test_the_nemotron_profile_puts_nemotron_lightning_alone_on_gpu_1_with_its_mtp_head():
    """light-nemotron: light-fast with Nemotron 3.5 Lightning in place of Inkling 2 Mini, alone on GPU 1 with its own MTP
    head (three proposed tokens, NVIDIA's recipe); Gemma 4 and Qwen3.6 keep their settings of light-fast."""
    overrides = json.loads(engine_overrides_json(LIGHT_NEMOTRON))
    nemotron = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    assert overrides[nemotron] == {"gpu_memory_utilization": 0.80, "tensor_parallel_size": 1, "cuda_visible_devices": "1",
                                   "speculative_config": {"method": "mtp", "num_speculative_tokens": 3}}
    fast = json.loads(engine_overrides_json(LIGHT_FAST))
    for m in ("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8"):
        assert overrides[m] == fast[m]
    assert "Inkling-2-Mini" not in overrides and set(LIGHT_NEMOTRON.awake) == set(LIGHT_NEMOTRON.models)
