import json
import subprocess
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from abiss_gateway.jobs import (
    CATEGORIES,
    KINDS,
    MODELS,
    RunSettings,
    SettingsError,
    bench_script,
    benchmark_toml,
    candidate_count,
    machine_toml,
    question_count,
    protocol_toml,
    run_script,
)


FIXTURE = Path(__file__).parent / "fixtures/run_bikeshare/intermediate/bikeshare_toy/intermediate_initial.json"


# The mini run of v3 (21-22 Nov runs, fixtures): four subcategories, Lexical Vagueness the second ambiguous one
MINI_V3 = RunSettings(models=MODELS, categories=("AnswerableWithoutEvidence", "StructureAmbiguityAttachment",
                                                 "LexicalVagueness", "MissingSchemaRelationships"),
                      styles=("formal",), difficulties=("simple",))


def test_mini_run_is_valid_and_writes_12_questions():
    # 3 models x (AnswerableWithoutEvidence 1 + StructureAmbiguityAttachment 2 + MissingSchemaRelationships 1): an
    # ambiguous candidate is a group of two questions, one per meaning; one subcategory of each type
    s = RunSettings.mini_run()
    s.validate()
    assert question_count(s) == 12
    assert {KINDS[c] for c in s.categories} == {"answerable", "ambiguous", "unanswerable"}
    assert question_count(MINI_V3) == 18


def test_mini_run_writes_9_candidates_an_ambiguous_pair_counting_once():
    # what the Results tile counts (one index row per candidate): 3 models x 3 subcategories
    assert candidate_count(RunSettings.mini_run()) == 9
    assert candidate_count(MINI_V3) == 12


def test_question_count_matches_the_first_real_run():
    questions = json.loads(FIXTURE.read_text(encoding="utf-8"))["questions"]
    assert len(questions) == question_count(MINI_V3)
    groups = {(q["generator_model"], q["category"]["name"], q["category"]["subname"]) for q in questions}
    assert len(groups) == candidate_count(MINI_V3)
    per = Counter((q["generator_model"], q["category"]["name"], q["category"]["subname"]) for q in questions)
    for q in questions:
        c = q["category"]
        ambiguous = not c["answerable"] and c["solvable"]
        assert per[(q["generator_model"], c["name"], c["subname"])] == (2 if ambiguous else 1)


def test_kinds_cover_every_category_with_seven_ambiguous():
    assert set(KINDS) == set(CATEGORIES)
    assert sorted(k for k, v in KINDS.items() if v == "ambiguous") == [
        "ConflictingKnowledge", "LexicalVagueness", "MissingUserKnowledge", "SemanticMappingEntityAmbiguity",
        "SemanticMappingLexicalOverlap", "StructureAmbiguityAttachment", "StructureAmbiguityScope"]
    assert sorted(k for k, v in KINDS.items() if v == "answerable") == ["AnswerableWithEvidence", "AnswerableWithoutEvidence"]


def test_question_and_candidate_count_per_kind_samples_and_suffix():
    one = lambda cats, n=1: RunSettings(("gpt-oss-120b",), cats, ("formal",), ("simple",), n_samples=n)
    assert (question_count(one(("ImproperQuestion",))), candidate_count(one(("ImproperQuestion",)))) == (1, 1)
    assert (question_count(one(("StructureAmbiguityScope",))), candidate_count(one(("StructureAmbiguityScope",)))) == (2, 1)
    both = one(("StructureAmbiguityScopeCategory", "AnswerableWithEvidenceCategory"))
    assert (question_count(both), candidate_count(both)) == (3, 2)
    full = RunSettings(("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8"), ("LexicalVagueness",), ("formal", "colloquial"),
                       ("simple", "moderate", "complex"), n_samples=3)
    assert question_count(full) == 2 * 2 * 2 * 3 * 3
    assert candidate_count(full) == 2 * 1 * 2 * 3 * 3


def test_unknown_model_is_refused():
    s = RunSettings(("nope",), ("LexicalVagueness",), ("formal",), ("simple",))
    with pytest.raises(SettingsError, match="model"):
        s.validate()


def test_unknown_category_is_refused():
    s = RunSettings(("gpt-oss-120b",), ("Nope",), ("formal",), ("simple",))
    with pytest.raises(SettingsError, match="category"):
        s.validate()


def test_empty_list_and_bad_n_samples_are_refused():
    base = RunSettings.mini_run()
    with pytest.raises(SettingsError):
        RunSettings((), base.categories, base.styles, base.difficulties).validate()
    with pytest.raises(SettingsError, match="n_samples"):
        RunSettings(base.models, base.categories, base.styles, base.difficulties, n_samples=4).validate()


def test_protocol_toml_parses_and_names_only_this_db():
    doc = tomllib.loads(protocol_toml(RunSettings.mini_run(), "bikeshare_toy"))
    assert doc["kind"] == "generation"
    p = doc["protocol"]
    assert p["db_ids"] == ["bikeshare_toy"]
    assert p["db_name"] == "uploaded"
    assert len(p["categories"]) == 3 and p["model_names"][0] == "gpt-oss-120b"
    assert p["sampling_overrides"] == "/home/abiss-pod/abiss-live/abiss/configs/sampling.json"
    assert "limit_categories" not in p


def test_machine_toml_uses_absolute_paths():
    doc = tomllib.loads(machine_toml("abiss-live/jobs/j1"))
    assert doc["models_dir"] == "/home/abiss-pod/abiss-live/models"
    assert doc["databases"]["uploaded"] == "/home/abiss-pod/abiss-live/jobs/j1/db"
    assert doc["generation"]["tensor_parallel_size"] == 2


def test_machine_toml_sleeps_at_level_1_in_process():
    # The pod container has 512 GiB of RAM since 2 Dec 2026; vLLM sleep level 1 holds ~440 GiB for the three models
    doc = tomllib.loads(machine_toml("abiss-live/jobs/j1"))
    gen, bench = doc["generation"], doc["benchmark"]
    assert gen["sleep_level"] == 1 and gen["gpu_memory_utilization"] == 0.85
    assert bench["council_sleep_level"] == 1 and bench["system_sleep_level"] == 1
    assert bench["gpu_memory_utilization"] == 0.85 and bench["tensor_parallel_size"] == 2


def test_machine_toml_without_sleep_is_the_one_of_before():
    # a council behind the resident server loads no engine: no sleep level, 0.9 of the GPU as before
    gen = tomllib.loads(machine_toml("abiss-live/jobs/j1", sleep=False))["generation"]
    assert "sleep_level" not in gen
    assert gen["gpu_memory_utilization"] == 0.9


def test_benchmark_toml_is_the_papers_protocol_without_balancing():
    p = tomllib.loads(benchmark_toml())
    assert p["kind"] == "benchmark"
    proto = p["protocol"]
    assert proto["db_name"] == "uploaded"
    assert proto["model_names"] == list(MODELS)
    assert proto["max_steps"] == 3 and proto["balanced"] is False
    assert proto["category_uses"] == ["ground_truth", "predicted", "no_category", "no_taxonomy"]
    assert proto["seed"] == 42 and proto["system_max_tokens"] == 8192


def test_bench_script_runs_the_three_systems_in_its_attempt_folder():
    text = bench_script("j1", ["healthtech", "manufacturing"], 2)
    assert 'BENCH="$JOB/bench2"' in text
    assert "do_interaction.py" in text and "do_question_generation.py" not in text
    assert "--db_ids healthtech manufacturing" in text
    assert '--question_path "$JOB/run/questions/questions.json"' in text
    for m in MODELS:
        assert f'"$ABISS_HOME/models/{m}"' in text and f'"$BENCH/results/{m}.json"' in text
    assert 'export ABISS_USAGE_LOG="$BENCH/usage.jsonl"' in text
    assert '> "$BENCH/status.json"' in text
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)


def test_bench_script_refuses_bad_input():
    with pytest.raises(SettingsError):
        bench_script("j1", "db", 0)
    with pytest.raises(SettingsError):
        bench_script("bad id", "db", 1)
    with pytest.raises(SettingsError):
        bench_script("j1", "db", 1, models=("other-model",))


def test_check_id_is_public():
    from abiss_gateway.jobs import check_id
    check_id("job_id", "20261121-153000-toy")
    with pytest.raises(SettingsError):
        check_id("job_id", "bad id")


def test_run_script_passes_db_ids_and_writes_status():
    text = run_script("j1", "bikeshare_toy")
    assert "--db_ids bikeshare_toy" in text
    assert "status.json" in text
    assert "trap" in text


def test_run_script_is_valid_bash():
    text = run_script("j1", "bikeshare_toy")
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)


def test_run_script_refuses_unsafe_ids():
    with pytest.raises(SettingsError):
        run_script("j1", "a; rm -rf ~")


def test_run_script_derives_job_dir_from_its_own_location():
    # An operator can edit the script, and a copy works for any job id: no job id in the paths
    text = run_script("20260101-000000-abc", "bikeshare_toy")
    assert 'JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"' in text
    assert 'jobs/20260101-000000-abc"' not in text
    assert 'JOB="$ABISS_HOME/jobs/' not in text


def test_a_council_with_a_model_twice_is_refused():
    """Fix wave 2, item 3: three entries are not the council of three when one model is named twice."""
    s = RunSettings(("Qwen3.5-122B-A10B-FP8", "Qwen3.5-122B-A10B-FP8", "gpt-oss-120b"), ("LexicalVagueness",),
                    ("formal",), ("simple",))
    with pytest.raises(SettingsError, match="twice"):
        s.validate()
    RunSettings(tuple(reversed(MODELS)), ("LexicalVagueness",), ("formal",), ("simple",)).validate()  # any order


# --- a collection: one job, one ABISS call with every database (notes/runs/exp-resident-multidb) ----------------------

import tomllib as _toml  # noqa: E402

from abiss_gateway import jobs as _jobs  # noqa: E402
from abiss_gateway.jobs import BACKEND_IN_PROCESS, BACKEND_SERVER, job_timeout_s  # noqa: E402

TWO = ["bikeshare_toy", "healthtech_toy"]
MULTIDB = Path(__file__).resolve().parents[2] / "notes" / "runs" / "exp-resident-multidb"


def test_protocol_toml_of_a_collection_names_every_database_as_the_multidb_run():
    p = _toml.loads(protocol_toml(RunSettings.mini_run(), TWO))["protocol"]
    measured = _toml.loads((MULTIDB / "protocol.toml").read_text(encoding="utf-8"))["protocol"]
    assert p["db_ids"] == measured["db_ids"] == TWO


@pytest.mark.parametrize("backend", [BACKEND_IN_PROCESS, BACKEND_SERVER])
def test_run_sh_of_a_collection_calls_abiss_once_with_every_database_and_one_checkpoint_folder(backend):
    text = run_script("j1", TWO, backend=backend, model="gpt-oss-120b")
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    call = text[text.index("do_question_generation.py"):]
    assert "--db_ids bikeshare_toy healthtech_toy \\\n" in call
    # one folder for the call, as ABISS writes it (exp.sh of the measured run): checkpoints of both databases mixed
    assert '--intermediate_results_folder "$RUN/intermediate/" \\\n' in call
    assert '"$RUN/intermediate/bikeshare_toy' not in text and 'mkdir -p "$RUN/logs" "$RUN/questions" "$RUN/intermediate"' in text
    exp = (MULTIDB / "exp.sh").read_text(encoding="utf-8")
    assert '--intermediate_results_folder "$RUN/intermediate/"' in exp and '--db_ids "${DBS[@]}"' in exp


@pytest.mark.parametrize("backend", [BACKEND_IN_PROCESS, BACKEND_SERVER])
def test_run_sh_of_one_database_is_unchanged_by_the_collections(backend):
    assert run_script("j1", ["toy"], backend=backend, model="gpt-oss-120b") == \
        run_script("j1", "toy", backend=backend, model="gpt-oss-120b")
    assert protocol_toml(RunSettings.mini_run(), ["toy"]) == protocol_toml(RunSettings.mini_run(), "toy")


def test_run_sh_of_a_collection_refuses_an_unsafe_database_name():
    with pytest.raises(SettingsError):
        run_script("j1", ["ok", "a; rm -rf ~"])
    with pytest.raises(SettingsError):
        protocol_toml(RunSettings.mini_run(), ["ok", "a b"])


@pytest.mark.parametrize("backend, base", [(BACKEND_IN_PROCESS, 6 * 3600), (BACKEND_SERVER, 30 * 60)])
def test_the_time_limit_grows_with_the_databases_up_to_twice_that_of_one(backend, base):
    """Fix round 1, item 6: the candidate cap is on the whole job, so the limit grows by a third of the base per extra
    database, at most twice the base (live: 30, 40, 50, 60 min; in process: 6, 8, 10, 12 h)."""
    assert [job_timeout_s(backend, n) for n in (1, 2, 3, 4, 11)] == [base, base * 4 // 3, base * 5 // 3, 2 * base,
                                                                      2 * base]
    text = run_script("j1", ["a1", "b2", "c3"], backend=backend, model="gpt-oss-120b")
    line = next(l for l in text.splitlines() if "do_question_generation.py" in l)
    assert line.startswith(f'timeout --foreground -k 60 "${{ABISS_JOB_TIMEOUT_S:-{base * 5 // 3}}}" ')
    assert _jobs.IN_PROCESS_TIMEOUT_S == 6 * 3600 and _jobs.SERVER_TIMEOUT_S == 30 * 60


def test_a_job_that_loads_its_own_models_stops_the_resident_worker_first():
    from abiss_gateway.jobs import BACKEND_SERVER, resident_run_script
    stop = 'bash "$ABISS_HOME/worker/worker.sh" stop'
    in_process = run_script("j1", "db")
    assert stop in in_process and in_process.index(stop) < in_process.index("do_question_generation.py")
    server = run_script("j1", "db", backend=BACKEND_SERVER, model=MODELS[0])
    assert stop in server and server.index(stop) < server.index('serve.sh" start')
    assert stop not in resident_run_script("j1", "db")


def test_two_awake_gives_each_model_its_share_and_every_awake_pair_fits():
    from abiss_gateway.jobs import AWAKE_MODELS, AWAKE_SHARES, engine_overrides_json
    doc = tomllib.loads(machine_toml("abiss-live/jobs/j1", two_awake=True))
    for section in ("generation", "benchmark"):
        assert "gpu_memory_utilization" not in doc[section]  # a run-wide share would replace the per-model ones
        assert doc[section]["engine_overrides"].endswith("abiss-live/worker/engine_overrides.json")
    shares = {m: v["gpu_memory_utilization"] for m, v in json.loads(engine_overrides_json()).items()}
    from abiss_gateway.jobs import EXTRA_SYSTEMS
    assert shares == AWAKE_SHARES and set(shares) == set(MODELS) | set(EXTRA_SYSTEMS)
    for other in MODELS:
        if other not in AWAKE_MODELS:  # the awake one, one other awake, the third asleep (~4 GiB of 140 per GPU)
            assert sum(AWAKE_SHARES[m] for m in AWAKE_MODELS) + AWAKE_SHARES[other] + 4 / 140 <= 0.93
    for other in (*MODELS, *EXTRA_SYSTEMS):
        if other not in AWAKE_MODELS:  # with a smaller system warmed too: one more engine asleep
            assert sum(AWAKE_SHARES[m] for m in AWAKE_MODELS) + AWAKE_SHARES[other] + 2 * 4 / 140 <= 0.95


# --- a smaller system under test (gateway --extra-system) ----------------------------------------------------------------

def test_a_smaller_system_is_a_benchmark_setting_of_the_council_of_three():
    import dataclasses
    from abiss_gateway.jobs import EXTRA_COUNCIL_ERROR, EXTRA_SYSTEMS, resident_bench_script
    base = RunSettings.mini_run()
    assert base.extra_systems == () and EXTRA_SYSTEMS == ("Qwen2.5-7B-Instruct",)
    dataclasses.replace(base, extra_systems=EXTRA_SYSTEMS).validate()
    for bad, msg in (((("Qwen2.5-32B-Instruct",)), "Unknown smaller system"), ((EXTRA_SYSTEMS * 2), "named twice")):
        with pytest.raises(SettingsError, match=msg):
            dataclasses.replace(base, extra_systems=bad).validate()
    with pytest.raises(SettingsError, match=EXTRA_COUNCIL_ERROR):
        dataclasses.replace(RunSettings.mini_run(single_model=True), extra_systems=EXTRA_SYSTEMS).validate()
    with pytest.raises(SettingsError, match=EXTRA_COUNCIL_ERROR):
        dataclasses.replace(RunSettings.mini_run(single_model=True), extra_systems=EXTRA_SYSTEMS).validate(single_model=True)
    # the benchmark runs it after the three models, with its own result file; the council (model_names) stays the three
    text = bench_script("j1", "db", 1, extras=EXTRA_SYSTEMS)
    assert '"$ABISS_HOME/models/Qwen2.5-7B-Instruct"' in text and '"$BENCH/results/Qwen2.5-7B-Instruct.json"' in text
    assert text.index("NVIDIA-Nemotron") < text.index("Qwen2.5-7B-Instruct")
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    resident = resident_bench_script("j1", "db", 1, pod_home="/home/u", extras=EXTRA_SYSTEMS)
    assert "/home/u/abiss-live/models/Qwen2.5-7B-Instruct" in resident
    assert "results/Qwen2.5-7B-Instruct.json" in resident
    with pytest.raises(SettingsError):
        bench_script("j1", "db", 1, extras=("other",))
    assert "Qwen2.5-7B-Instruct" not in benchmark_toml()
