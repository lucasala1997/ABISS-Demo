"""The settings and run.sh of the resident council server (live mode, gateway --council-server), and the in-process
run.sh's exclusion of that server."""
import subprocess
from pathlib import Path

import pytest

from abiss_gateway.jobs import (
    BACKEND_IN_PROCESS, BACKEND_SERVER, MODELS, RunSettings, SettingsError, legacy_run_script, run_script,
)

FIXTURES = Path(__file__).parent / "fixtures"
ONE = RunSettings.mini_run(single_model=True)


def test_the_live_mode_mini_run_has_one_model():
    assert ONE.models == ("gpt-oss-120b",)
    assert ONE.categories == RunSettings.mini_run().categories
    ONE.validate(single_model=True)


def test_the_live_mode_refuses_more_than_one_model_with_a_clear_message():
    with pytest.raises(SettingsError, match="exactly one model"):
        RunSettings.mini_run().validate(single_model=True)
    with pytest.raises(SettingsError, match="Choose at least one model"):
        RunSettings(models=(), categories=ONE.categories, styles=ONE.styles,
                    difficulties=ONE.difficulties).validate(single_model=True)


def test_the_default_mode_keeps_the_three_model_council():
    RunSettings.mini_run().validate()
    assert RunSettings.mini_run().models == MODELS


def test_the_server_run_sh_starts_the_server_then_runs_abiss_against_it():
    s = run_script("j1", "toy", backend=BACKEND_SERVER, model="gpt-oss-120b")
    assert 'bash "$SERVER/serve.sh" start gpt-oss-120b' in s
    assert "--council_backend openai_compatible" in s
    assert '--api_base_url "http://127.0.0.1:$PORT/v1"' in s
    assert "--db_ids toy" in s
    # waits for /v1/models with a timeout of 35 min (a cold first start may hold a ~25 min FlashInfer JIT), and touches
    # last_used
    assert "/v1/models" in s and "ABISS_SERVER_WAIT_S:-2100" in s
    assert "last_used" in s


def test_the_server_run_sh_refuses_an_unknown_model():
    with pytest.raises(SettingsError):
        run_script("j1", "toy", backend=BACKEND_SERVER, model="evil; rm -rf ~")
    with pytest.raises(SettingsError):
        run_script("j1", "toy", backend=BACKEND_SERVER)


@pytest.mark.parametrize("backend", [BACKEND_IN_PROCESS, BACKEND_SERVER])
def test_both_run_sh_are_valid_bash(backend):
    s = run_script("j1", "toy", backend=backend, model="gpt-oss-120b")
    subprocess.run(["bash", "-n"], input=s, text=True, check=True)


def test_the_in_process_run_sh_stops_the_server_first():
    s = run_script("j1", "toy")
    assert "server/run/pid" in s and "serve.sh\" stop" in s
    assert s.index("serve.sh\" stop") < s.index("do_question_generation.py")
    assert "--council_backend" not in s


def test_the_run_sh_of_before_the_live_mode_is_recognised():
    """jobs.json of a gateway before Task 14 holds the old in-process script: a retry must not count it as edited."""
    old = (FIXTURES / "run_sh_before_task14.sh").read_text(encoding="utf-8")
    assert legacy_run_script("20261121-101010-toy", "toy") == old


# --- I2: a time limit around the ABISS call; I9: the ABISS commit of the run --------------------------------

@pytest.mark.parametrize("backend, default", [(BACKEND_IN_PROCESS, 6 * 3600), (BACKEND_SERVER, 30 * 60)])
def test_the_abiss_call_has_a_time_limit_in_run_sh_s_own_process_group(backend, default):
    from abiss_gateway import jobs
    s = run_script("j1", "toy", backend=backend, model="gpt-oss-120b")
    # --foreground: without it timeout(1) moves python to a group of its own, out of reach of Pod.stop
    line = next(l for l in s.splitlines() if "do_question_generation.py" in l)
    assert line.startswith('timeout --foreground -k 60 "${ABISS_JOB_TIMEOUT_S:-' + str(default) + '}" ')
    assert {BACKEND_IN_PROCESS: jobs.IN_PROCESS_TIMEOUT_S, BACKEND_SERVER: jobs.SERVER_TIMEOUT_S}[backend] == default


@pytest.mark.parametrize("backend", [BACKEND_IN_PROCESS, BACKEND_SERVER])
def test_run_sh_records_the_abiss_commit_without_failing_outside_git(backend):
    s = run_script("j1", "toy", backend=backend, model="gpt-oss-120b")
    line = next(l for l in s.splitlines() if "rev-parse HEAD" in l)
    assert 'git -C "$ABISS_HOME/ABISS-dev" rev-parse HEAD > "$RUN/abiss_commit.txt"' in line and "||" in line
    assert s.index("rev-parse HEAD") < s.index("do_question_generation.py")


def test_the_generated_run_sh_of_before_the_time_limit_is_not_taken_for_an_edit(tmp_path):
    from abiss_gateway.manager import Job, JobManager, Phase
    from abiss_gateway.jobs import _in_process_script
    m = JobManager(None, tmp_path, lambda j, r: None)
    old = Job(id="j1", db_id="toy", phase=Phase.FAILED, stage=None, message="", created=0, started=None, finished=None,
              settings={"models": list(MODELS)}, script=_in_process_script("j1", "toy", limits=False), edited=None)
    assert m.is_edited(old) is False


# --- I6: live mode serves the measured models (all three since the pod runs of Qwen3.5 and Nemotron); I10: one model
# or the full council of three ---------------------------------------------------------------------------------------

def test_live_mode_accepts_each_of_the_three_models_and_refuses_a_duplicate():
    from abiss_gateway.jobs import LIVE_MODELS
    assert LIVE_MODELS == MODELS
    for model in MODELS:
        s = RunSettings(models=(model,), categories=ONE.categories, styles=ONE.styles, difficulties=ONE.difficulties)
        s.validate(single_model=True)
        twice = RunSettings(models=(model, model), categories=ONE.categories, styles=ONE.styles,
                            difficulties=ONE.difficulties)
        with pytest.raises(SettingsError):
            twice.validate(single_model=True)
        with pytest.raises(SettingsError, match="twice"):
            twice.validate()
    nope = RunSettings(models=("nope",), categories=ONE.categories, styles=ONE.styles, difficulties=ONE.difficulties)
    with pytest.raises(SettingsError):
        nope.validate(single_model=True)


def test_the_starting_message_says_about_6_min():
    from abiss_gateway.council_server import MESSAGE_STARTING
    assert MESSAGE_STARTING == "Starting the council server (about 6 min when it is not up yet, longer the first time)"


@pytest.mark.parametrize("n, ok", [(1, True), (2, False), (3, True)])
def test_the_in_process_council_is_one_model_or_all_three(n, ok):
    s = RunSettings(models=MODELS[:n], categories=ONE.categories, styles=ONE.styles, difficulties=ONE.difficulties)
    if ok:
        s.validate()
    else:
        with pytest.raises(SettingsError, match="One model or the full council of three"):
            s.validate()
