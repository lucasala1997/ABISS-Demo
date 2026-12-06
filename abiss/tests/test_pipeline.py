"""The whole pipeline on the CPU: both entry points run end to end with fake models on a small real database.

do_question_generation.py runs with a council of three fake models over every category of
the taxonomy, then do_interaction.py runs one fake tested system on the kept questions,
balanced, in every category use, and the analysis reads its result. The fakes cooperate
(see tests/helpers/pipeline.py), so every stage, evaluator and record is exercised and the
checks in tests/pipeline_checks.py are not vacuous. The GPU suite runs the same checks on
real models.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pytest

from analysis.results.inputs import load_runs
from analysis.results.tables import build_summary, render_markdown
from benchmarks.run_setup import load_questions
from utils.run_records import tracking_path_for
from dataset_dataclasses.council_tracking import (
    BenchmarkTrackingReport, GenerationTrackingReport, EVENT_GROUP_PARTNER_REMOVED,
)
from categories import get_all_categories
from dataset_dataclasses.benchmark import CategoryUse
from dataset_dataclasses.question import get_all_question_difficulties, get_all_question_styles
from db_datasets.db_dataset import DBDataset
from generators.checkpoint import load_manifest
from tests.helpers.api_server import ChatServer, anthropic_message, completion, openai_response, provider_sdk_or_skip
from tests.helpers.pipeline import (
    PipelineWorld, build_model_folders, build_shop_database, fake_backend, run_entry_point,
)
from tests.pipeline_checks import (
    check_benchmark_outputs, check_generation_outputs,
)
from utils.model_configs import DEFAULT_SAMPLING_OVERRIDES

DB_NAME = "tiny"
# The smallest even cap: two questions, or one ambiguous pair, per category
BALANCE_CAP = 2


@dataclass
class Setup:
    root: Path
    db_root: Path
    council: list[str]
    system: str


@dataclass
class Generated:
    output: str
    folder: str
    world: PipelineWorld


@pytest.fixture(scope="module")
def setup(tmp_path_factory) -> Setup:
    root = tmp_path_factory.mktemp("pipeline")
    *council, system = build_model_folders(root / "models", 4)
    return Setup(root, build_shop_database(root / "databases"), council, system)


def generation_argv(setup: Setup, output: str, folder: str) -> list[str]:
    """One database, one style, one difficulty and every category, with the council writing and validating."""
    return ["--db_name", DB_NAME, "--db_root_path", str(setup.db_root), "--model_names", *setup.council,
            "--styles", get_all_question_styles()[0].value, "--difficulties", get_all_question_difficulties()[0].value,
            "--intermediate_results_folder", folder, "--output_path", output]


@pytest.fixture(scope="module")
def generation(setup: Setup) -> Generated:
    run = Generated(str(setup.root / "questions.json"), str(setup.root / "generation_run"), PipelineWorld())
    run_entry_point("do_question_generation.py", generation_argv(setup, run.output, run.folder),
                    fake_backend(run.world))
    return run


def benchmark_argv(setup: Setup, generation: Generated, output: str, folder: str) -> list[str]:
    """One fake system on the balanced questions, in every category use, with one clarification at most."""
    return ["--db_name", DB_NAME, "--db_root_path", str(setup.db_root), "--question_path", generation.output,
            "--model_names", *setup.council, "--system_models", setup.system, "--output_paths", output,
            "--balanced", "--balance_cap", str(BALANCE_CAP), "--max_steps", "1",
            "--intermediate_results_folder", folder]


@pytest.fixture(scope="module")
def benchmark_result(setup: Setup, generation: Generated) -> str:
    """One system's result file. The system shares the writers' world, so it can give the reference SQL."""
    output = str(setup.root / "system.json")
    run_entry_point("do_interaction.py", benchmark_argv(setup, generation, output, str(setup.root / "benchmark_run")),
                    fake_backend(generation.world))
    return output


@pytest.fixture
def tiny_db(setup: Setup):
    dataset = DBDataset(str(setup.db_root), DB_NAME)
    yield dataset
    dataset.close_connections()


def test_the_generation_output_passes_every_output_check(setup, generation, tiny_db):
    run = check_generation_outputs(generation.output, generation.folder, tiny_db, council=setup.council)
    # The council rejected one meaning of the first ambiguous question (if the taxonomy has one),
    # and its partner left with it
    if generation.world.rejected_meaning is not None:
        assert any(event.event == EVENT_GROUP_PARTNER_REMOVED for stage in run.report.stages for event in stage.events)


def test_every_category_keeps_a_question_when_the_council_accepts_everything(generation):
    """A category added to the taxonomy's registry is included here without any change to this test."""
    kept_classes = {type(q.category).__name__ for q in load_questions(generation.output)}
    assert kept_classes == {type(category).__name__ for category in get_all_categories()}


def test_the_benchmark_passes_its_machine_settings_to_every_engine(setup, generation):
    """--gpu_memory_utilization reaches every engine, and each role gets its own sleep level."""
    seen: list[tuple[str, dict, int | None]] = []
    base = fake_backend(generation.world)

    class Recording(base):  # type: ignore[valid-type, misc]
        def __init__(self, model_name, *args, **kwargs):
            seen.append((model_name, kwargs.get("model_kwargs") or {}, kwargs.get("sleep_level")))
            super().__init__(model_name, *args, **kwargs)

    output = str(setup.root / "machine_settings.json")
    argv = benchmark_argv(setup, generation, output, str(setup.root / "machine_settings_run")) + [
        "--gpu_memory_utilization", "0.85", "--council_sleep_level", "1", "--system_sleep_level", "2"]
    run_entry_point("do_interaction.py", argv, Recording)
    council = [entry for entry in seen if entry[0] in setup.council]
    system = [entry for entry in seen if entry[0] == setup.system]
    assert council and system
    assert all(engine["gpu_memory_utilization"] == 0.85 for _, engine, _ in seen)
    assert {level for _, _, level in council} == {1} and {level for _, _, level in system} == {2}


def test_engine_overrides_reach_the_engines_of_their_models(setup, generation, tmp_path):
    """--engine_overrides gives a model's engine the machine's settings for that model, and no other engine."""
    seen: dict[str, dict] = {}
    base = fake_backend(generation.world)

    class Recording(base):  # type: ignore[valid-type, misc]
        def __init__(self, model_name, *args, **kwargs):
            seen[model_name] = kwargs.get("model_kwargs") or {}
            super().__init__(model_name, *args, **kwargs)

    overrides = tmp_path / "engine_overrides.json"
    overrides.write_text(json.dumps({Path(setup.system).name: {"enforce_eager": True}}))
    output = str(setup.root / "engine_overrides.json")
    run_entry_point("do_interaction.py", benchmark_argv(setup, generation, output, str(setup.root / "engine_overrides_run"))
                    + ["--engine_overrides", str(overrides)], Recording)
    assert seen[setup.system]["enforce_eager"] is True
    assert [seen[model]["enforce_eager"] for model in setup.council] == [False] * len(setup.council)


def test_the_generation_tracking_file_loads_back_whole(generation):
    path = tracking_path_for(generation.output)
    report = GenerationTrackingReport.load(path)
    with open(path, encoding="utf-8") as f:
        assert json.loads(json.dumps(asdict(report))) == json.load(f)
    # Every challenger attempt names a question that a writer answer produced
    written = {qid for answer in report.generation_answers for qid in answer.question_ids}
    challenged = {attempt.question_id for stage in report.stages for attempt in stage.challenger_attempts}
    assert challenged and challenged <= written


def test_the_benchmark_output_passes_every_output_check(benchmark_result):
    [run] = check_benchmark_outputs([benchmark_result])
    conversations = run.results.conversations
    # The run exercises every category use, the drawn answerer, the scoring and the grading
    assert {c.category_use for c in conversations} == set(CategoryUse)
    answered = [votes for votes in run.tracking.relevancy_votes if votes.answer_model is not None]
    assert answered and all(len(votes.answer_order) == len(votes.label_records) == 3
                            and votes.answer_model == votes.answer_order[0] for votes in answered)
    assert any(c.solved for c in conversations) and any(c.explained for c in conversations)


def test_the_benchmark_results_load_in_the_analysis(benchmark_result):
    runs = load_runs([benchmark_result])
    summary = build_summary(runs, [run.system for run in runs])
    assert render_markdown(summary)



def test_the_run_manifests_record_the_resolved_options(setup, generation, benchmark_result):
    """Each attempt records every resolved option and, without --config, no protocol file (utils/run_config.py)."""
    [generation_attempt] = load_manifest(generation.folder)["attempts"]
    assert generation_attempt["run_config"]["protocol_file"] is None
    assert generation_attempt["run_config"]["arguments"]["model_names"] == setup.council
    with open(benchmark_result, encoding="utf-8") as f:
        [benchmark_attempt] = json.load(f)["run_metadata"]["attempts"]
    assert benchmark_attempt["run_config"]["protocol_sha256"] is None
    assert benchmark_attempt["run_config"]["arguments"]["max_steps"] == 1


def test_the_built_in_system_as_a_plug_in_gives_the_same_conversations(setup, generation, benchmark_result):
    """--system_class with SystemLLM runs it behind the gold-free view (agents/plugin.py), with the same outcome."""
    output = str(setup.root / "system_as_plugin.json")
    run_entry_point("do_interaction.py",
                    benchmark_argv(setup, generation, output, str(setup.root / "plugin_run"))
                    + ["--system_class", "agents.system_llm:SystemLLM"],
                    fake_backend(generation.world))
    with open(benchmark_result, encoding="utf-8") as f:
        built_in = json.load(f)
    with open(output, encoding="utf-8") as f:
        plugin = json.load(f)

    def without_times(conversations: list[dict]) -> list[dict]:
        # ex_seconds is a measured time of EX's query, so the two runs differ in it
        return [{**conversation, "ex_seconds": None} for conversation in conversations]

    assert without_times(plugin["conversations"]) == without_times(built_in["conversations"])
    assert plugin["run_metadata"]["system_class"]["spec"] == "agents.system_llm:SystemLLM"
    assert "system_class" not in built_in["run_metadata"]


def _served_system(payload: dict) -> tuple[int, dict]:
    """A server for the tested system: prose for a classification, then the first label in the copy; feedback otherwise."""
    if "response_format" in payload:
        label = payload["response_format"]["json_schema"]["schema"]["properties"]["category"]["enum"][0]
        return 200, completion(json.dumps({"category": label}))
    if "Classify the question now" in payload["messages"][0]["content"]:
        return 200, completion("It looks ambiguous to me.")
    return 200, completion('{"system_sql": null, "system_feedback": "The database cannot answer this."}')


def test_a_system_behind_an_openai_compatible_server_runs_through_the_entry_point(setup, generation, monkeypatch):
    """The council stays on (fake) vLLM, the tested system answers from a local server, and no key is recorded."""
    monkeypatch.setenv("PIPELINE_TEST_KEY", "sk-pipeline-SECRET")
    server = ChatServer(_served_system)
    output = str(setup.root / "served_system.json")
    try:
        run_entry_point("do_interaction.py",
                        benchmark_argv(setup, generation, output, str(setup.root / "served_run"))
                        + ["--system_backend", "openai_compatible", "--api_base_url", server.url,
                           "--api_key_env", "PIPELINE_TEST_KEY"],
                        fake_backend(generation.world))
    finally:
        server.close()
    with open(output, encoding="utf-8") as f:
        text = f.read()
    result = json.loads(text)
    conversations = result["conversations"]
    assert {c["category_use"] for c in conversations} == {use.value for use in CategoryUse}
    assert all(c["predicted_feedback"] == "The database cannot answer this." for c in conversations)
    assert {c["classification_record"]["status"] for c in conversations} == {"copied"}
    assert {c["interactions"][0]["system_response"]["response_record"]["status"] for c in conversations} == {"stated"}
    assert result["run_metadata"]["system_backend"] == {
        "name": "openai_compatible", "base_url": server.url, "token_limit_parameter": "max_tokens",
        "structured_output": "json_schema"}
    assert result["run_metadata"]["attempts"][0]["system_api"]["api_key_env"] == "PIPELINE_TEST_KEY"
    assert "sk-pipeline-SECRET" not in text
    assert all(headers["Authorization"] == "Bearer sk-pipeline-SECRET" for headers in server.headers)


def test_a_systems_own_sampling_file_leaves_the_council_alone(setup, generation, benchmark_result, monkeypatch):
    """--system_sampling_overrides gives the tested system its values, and the council keeps the paper's file."""
    monkeypatch.setenv("PIPELINE_TEST_KEY", "sk-pipeline-SECRET")
    system_file = setup.root / "system_sampling.json"
    system_file.write_text(json.dumps({Path(setup.system).name: {"temperature": 0.3}}), encoding="utf-8")
    server = ChatServer(_served_system)
    output = str(setup.root / "served_system_own_sampling.json")
    try:
        run_entry_point("do_interaction.py",
                        benchmark_argv(setup, generation, output, str(setup.root / "served_own_sampling_run"))
                        + ["--system_backend", "openai_compatible", "--api_base_url", server.url,
                           "--api_key_env", "PIPELINE_TEST_KEY", "--system_sampling_overrides", str(system_file)],
                        fake_backend(generation.world))
    finally:
        server.close()
    with open(output, encoding="utf-8") as f:
        metadata = json.load(f)["run_metadata"]
    with open(benchmark_result, encoding="utf-8") as f:
        default_council = json.load(f)["run_metadata"]["council_sampling"]
    assert metadata["system_sampling"][0]["resolved"]["temperature"] == 0.3
    assert metadata["council_sampling"] == default_council
    attempt = metadata["attempts"][0]
    assert (attempt["sampling_overrides"], attempt["system_sampling_overrides"]) == (DEFAULT_SAMPLING_OVERRIDES,
                                                                                     str(system_file))


def _provider_system(provider: str):
    """A provider for the tested system: the first label of the classification format, feedback otherwise.

    It reads the format from the request's schema, as the provider's structured output would.
    """
    def reply(payload: dict) -> tuple[int, dict]:
        schema = (payload["text"]["format"] if provider == "openai" else payload["output_config"]["format"])["schema"]
        fields = schema["properties"]
        if "category" in fields:
            answer: dict = {"category": fields["category"]["enum"][0]}
        else:
            answer = {name: "The database cannot answer this." if name == "system_feedback" else None for name in fields}
        text = json.dumps(answer)
        return 200, openai_response(text) if provider == "openai" else anthropic_message(text)
    return reply


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_a_system_behind_a_providers_api_runs_through_the_entry_point(setup, generation, monkeypatch, provider):
    """Each answer of the system is one request through the provider's SDK, the run settings record the
    provider, the attempt records the SDK's version, and no key is recorded."""
    sdk = provider_sdk_or_skip(provider)
    monkeypatch.setenv("PIPELINE_TEST_KEY", "sk-provider-SECRET")
    server = ChatServer(_provider_system(provider))
    root = server.url if provider == "openai" else server.root
    output = str(setup.root / f"{provider}_system.json")
    try:
        run_entry_point("do_interaction.py",
                        benchmark_argv(setup, generation, output, str(setup.root / f"{provider}_run"))
                        + ["--system_backend", provider, "--api_base_url", root,
                           "--api_key_env", "PIPELINE_TEST_KEY", "--api_reasoning_effort", "high"],
                        fake_backend(generation.world))
    finally:
        server.close()
    with open(output, encoding="utf-8") as f:
        text = f.read()
    result = json.loads(text)
    conversations = result["conversations"]
    assert {c["category_use"] for c in conversations} == {use.value for use in CategoryUse}
    assert all(c["predicted_feedback"] == "The database cannot answer this." for c in conversations)
    assert {c["classification_record"]["status"] for c in conversations} == {"stated"}
    assert {c["interactions"][0]["system_response"]["response_record"]["status"] for c in conversations} == {"stated"}
    # One request per classification (one per question) and per response (one per conversation): no copy
    assert len(server.requests) == len(conversations) + len(conversations) // len(CategoryUse)
    assert result["run_metadata"]["system_backend"] == {
        "name": provider, "base_url": root,
        "api": "responses" if provider == "openai" else "messages 2026-10-21",
        "output": "strict json_schema, one request per answer", "reasoning": "on", "reasoning_effort": "high",
        "reasoning_summary": "on"}
    assert result["run_metadata"]["system_sampling"][0]["source"] == "provider defaults"
    attempt = result["run_metadata"]["attempts"][0]
    assert attempt["system_api"]["api_key_env"] == "PIPELINE_TEST_KEY"
    # The attempt records the SDK's version among the compared library versions
    assert attempt["library_versions"][provider] == sdk.__version__
    assert "sk-provider-SECRET" not in text
    key_headers = [{name.lower(): value for name, value in headers.items()} for headers in server.headers]
    # Both SDKs send the key as a bearer token
    assert all(headers.get("authorization") == "Bearer sk-provider-SECRET" for headers in key_headers)


def test_two_systems_on_one_model_keep_their_names_and_the_councils_flags(setup, generation):
    """--system_names: two systems on one council model get their own names, while the council flags its
    labels and grades on both by the model. The analysis takes them as two systems and still refuses one name twice."""
    first, second = str(setup.root / "first.json"), str(setup.root / "second.json")
    argv = benchmark_argv(setup, generation, first, str(setup.root / "named_run"))
    # Two systems on the first council model, with two output files; the outputs come after the models
    models_at, outputs_at = argv.index("--system_models"), argv.index("--output_paths")
    argv[outputs_at + 1:outputs_at + 2] = [first, second]
    argv[models_at + 1:models_at + 2] = [setup.council[0]] * 2
    run_entry_point("do_interaction.py", argv + ["--system_names", "first", "second"], fake_backend(generation.world))
    own = Path(setup.council[0]).name
    for path, name in ((first, "first"), (second, "second")):
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
        assert result["agent_name"] == name
        assert result["run_metadata"]["system_agents"] == ["first", "second"]
        with open(tracking_path_for(path), encoding="utf-8") as f:
            tracking = BenchmarkTrackingReport.from_dict(json.load(f))
        votes = [record for votes in tracking.relevancy_votes for record in votes.label_records]
        votes += [vote for graded in tracking.feedback_votes for vote in graded.votes]
        assert votes and all(vote.is_tested_system is (Path(vote.model_name).name == own) for vote in votes)
        assert any(vote.is_tested_system for vote in votes)
    assert [run.system for run in load_runs([first, second])] == ["first", "second"]
    again = setup.root / "first_again.json"
    again.write_text(Path(first).read_text())
    with pytest.raises(ValueError, match="Two runs of first"):
        load_runs([first, str(again)])


def test_a_generation_run_stopped_in_a_stage_resumes_to_the_same_questions(setup, generation):
    world = PipelineWorld(stop_in_stage="information_sufficiency")
    output, folder = str(setup.root / "resumed.json"), str(setup.root / "resumed_run")
    argv = generation_argv(setup, output, folder)
    with pytest.raises(RuntimeError, match="the engine stopped"):
        run_entry_point("do_question_generation.py", argv, fake_backend(world))
    run_entry_point("do_question_generation.py", [*argv, "--resume"], fake_backend(world))
    with open(output, encoding="utf-8") as resumed, open(generation.output, encoding="utf-8") as uninterrupted:
        assert json.load(resumed) == json.load(uninterrupted)
    # The manifest keeps the stopped launch and the resume
    assert len(load_manifest(folder)["attempts"]) == 2


def test_a_generation_run_stopped_in_the_writers_sql_step_keeps_the_written_questions(setup, generation):
    # The written questions have their own checkpoint, so the resume writes only the SQL. The fake
    # writers number every text they write, so a second writing would give other questions
    world = PipelineWorld(stop_in_stage="sql_generation")
    output, folder = str(setup.root / "resumed_in_sql.json"), str(setup.root / "resumed_in_sql_run")
    argv = generation_argv(setup, output, folder)
    with pytest.raises(RuntimeError, match="the engine stopped"):
        run_entry_point("do_question_generation.py", argv, fake_backend(world))
    run_entry_point("do_question_generation.py", [*argv, "--resume"], fake_backend(world))
    with open(output, encoding="utf-8") as resumed, open(generation.output, encoding="utf-8") as uninterrupted:
        assert json.load(resumed) == json.load(uninterrupted)
    # The manifest keeps the stopped launch and the resume
    assert len(load_manifest(folder)["attempts"]) == 2


