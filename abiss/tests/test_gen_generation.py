"""Tests for question generation with fake writers: what each generated question records, the
retry of a writer answer after a model error, the resume of a crashed generation, the prompt of
the SQL step, and the setup checks that refuse a run before any model loads.

The whole run, from the launcher to the files that it writes, is tested in tests/test_pipeline.py.
"""

import logging

import pytest

from categories import get_all_categories
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.answerable_with_evidence import AnswerableWithEvidenceCategory
from categories.category import Category
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from categories.missing_user_knowledge import MissingUserKnowledgeCategory
from dataset_dataclasses.question import Question, QuestionUnanswerable, QuestionStyle, QuestionDifficulty, group_id_of
from db_datasets.db_dataset import DBDataset
from generators.prompts.sql_prompt import SQLGenerationResponse
from generators.generator import Generator, any_required_text_empty, answer_hash
from models.model import Model
from tests.helpers.generation import FakeGeneratorModel, ScriptedModel, sql_answer, write_one_model
from tests.helpers.pipeline import RefusingBackend, run_entry_point
from validators.information_sufficiency import InformationSufficiency

SOLVABLE_CATEGORIES: list[Category] = [category for category in get_all_categories() if category.is_solvable()]


def expected_sql(sql: str, question: Question) -> str:
    """The SQL that FakeGeneratorModel writes for this question: it names the question and its hidden knowledge."""
    texts = [question.question]
    if isinstance(question, QuestionUnanswerable) and question.hidden_knowledge:
        texts.append(question.hidden_knowledge)
    return f"{sql} /* {' | '.join(texts)} */"


class TestGeneratedQuestionRecords:
    """Each generated question records its id, its ambiguity group, its difficulty levels and its writer."""

    def generate(self, db, model: FakeGeneratorModel | None = None) -> list[Question]:
        model = model or FakeGeneratorModel(sql="SELECT name FROM items UNION SELECT name FROM items", n=2)
        generator = Generator(db=db, writer_models=[model], council_models=[], competitor_categories=[], n_samples=2,
                              seed=42, intermediate_results_folder=None)
        categories = [LexicalVaguenessCategory(), MissingUserKnowledgeCategory(),
                      AnswerableWithoutEvidenceCategory(), MissingSchemaEntitiesCategory()]
        questions, _ = write_one_model(generator, model, ["shop"], categories, [QuestionStyle.FORMAL],
                                                    [QuestionDifficulty.SIMPLE])
        return questions

    def test_question_ids_and_ambiguity_groups(self, db):
        """The two meanings of one ambiguous answer share a group id that no other answer has, and
        only they have one. Every question has its own id, and generating the same recipe again,
        as a resume does, gives the same ids although the model writes other texts."""
        model = FakeGeneratorModel(sql="SELECT name FROM items", n=2)
        first, again = self.generate(db, model), self.generate(db, model)
        ids = [q.question_id for q in first]
        assert None not in ids and len(set(ids)) == len(ids)
        assert [q.question_id for q in again] == ids
        assert [q.question for q in again] != [q.question for q in first]

        groups: dict[str, list[Question]] = {}
        for q in first:
            group = group_id_of(q)
            assert (group is not None) == (q.category.is_solvable() and not q.category.is_answerable())
            if group is not None:
                groups.setdefault(group, []).append(q)
        # Two samples each of the two ambiguous categories
        assert len(groups) == 4
        for members in groups.values():
            assert len(members) == 2
            assert members[0].question == members[1].question
            assert members[0].hidden_knowledge != members[1].hidden_knowledge  # type: ignore[union-attr]

    def test_difficulty_labels_and_generator_model(self, db):
        """A solvable question gets the level measured from its SQL, an unanswerable one keeps the
        requested level, and every question keeps the requested level and its writer's folder name."""
        questions = self.generate(db)
        for q in questions:
            assert q.generator_model == "fake-gen"
            assert q.requested_difficulty == QuestionDifficulty.SIMPLE
            if q.category.is_solvable():
                # Measured from the SQL: a set operation is highly complex
                assert q.question_difficulty == QuestionDifficulty.HIGHLY_COMPLEX
            else:
                assert q.question_difficulty == QuestionDifficulty.SIMPLE


class TestGenerationRetries:
    """A writer answer whose copy fails or that has an empty required text is sampled again in its
    own place, so no question is lost or mixed up, and a crashed run resumes model by model."""

    CATEGORIES = [AnswerableWithoutEvidenceCategory(), MissingSchemaEntitiesCategory(), LexicalVaguenessCategory()]

    def generator(self, db, tmp_path, models: list[Model], resume: bool = False, n_samples: int = 1) -> Generator:
        generator = Generator(db=db, writer_models=models, council_models=[], competitor_categories=[], n_samples=n_samples,
                              seed=42, intermediate_results_folder=str(tmp_path / "run"))
        generator.start_run({"test": 1}, resume=resume)
        return generator

    def test_failed_and_empty_answers_are_sampled_again_and_lose_no_question(self, db, tmp_path):
        """The first question request fails its copy once; the first SQL request gives an empty
        SQL, then fails its copy, then answers. Every question survives in its own place, each
        SQL belongs to its own question, each writer answer keeps its tries, and a resume calls
        no model and restores the answers. A retried answer that landed in another place would
        give a question another question's SQL."""
        sql = "SELECT name FROM items"
        model = FakeGeneratorModel(sql=sql, n=1,
                                   first_prompt_tries={"question_generation": ["copy_failed"],
                                                       "sql_generation": ["empty", "copy_failed"]})
        questions, answers = self.generator(db, tmp_path, [model]).generate(
            ["shop"], self.CATEGORIES, [QuestionStyle.FORMAL], [QuestionDifficulty.SIMPLE])
        assert model.retry_indices == {"question_generation": [0, 1], "sql_generation": [0, 1, 2]}
        # Prompt order: the answerable question (its retry wrote "question 4."), the
        # unanswerable question, then both interpretations of the ambiguous question
        assert [(q.category.get_name(), q.question) for q in questions] == [
            (AnswerableWithoutEvidenceCategory().get_name(), "question 4."),
            (MissingSchemaEntitiesCategory().get_name(), "question 2."),
            (LexicalVaguenessCategory().get_name(), "question 3."),
            (LexicalVaguenessCategory().get_name(), "question 3."),
        ]
        assert [q.sql for q in questions] == [expected_sql(sql, questions[0]), None,
                                              expected_sql(sql, questions[2]), expected_sql(sql, questions[3])]
        assert questions[2].sql != questions[3].sql

        # One record per writer answer, in request order: the three question requests, then
        # the SQL of the three solvable questions. Each keeps every try, the empty SQL included,
        # and names the questions built from its answer or the question that its SQL completes.
        ids = [q.question_id for q in questions]
        assert [(a.step, a.question_ids, [t.status for t in a.tries]) for a in answers] == [
            ("question", [ids[0]], ["copy_failed", "accepted"]),
            ("question", [ids[1]], ["accepted"]),
            ("question", [ids[2], ids[3]], ["accepted"]),
            ("sql", [ids[0]], ["empty", "copy_failed", "accepted"]),
            ("sql", [ids[2]], ["accepted"]),
            ("sql", [ids[3]], ["accepted"]),
        ]
        assert answers[3].tries[0].copy == {"sql": ""}

        # A resume loads the checkpoint, calls no model and restores the writer answers
        calls_before = model.calls
        resumed, resumed_answers = self.generator(db, tmp_path, [model], resume=True).generate(
            ["shop"], self.CATEGORIES, [QuestionStyle.FORMAL], [QuestionDifficulty.SIMPLE], resume=True)
        assert model.calls == calls_before
        assert [(q.question, q.sql, q.question_id) for q in resumed] == [(q.question, q.sql, q.question_id)
                                                                         for q in questions]
        assert resumed_answers == answers

    def test_retried_sample_keeps_its_place_and_group_id(self, db, tmp_path):
        """Two samples per prompt, and only sample 1 of the ambiguous prompt fails its copy, so
        only that sample is drawn again. Its interpretations stay in the place of sample 1, with
        the group id of sample 1 and their own SQL. A misplaced answer would pair texts and
        group ids wrongly."""
        sql = "SELECT name FROM items"
        model = FakeGeneratorModel(sql=sql, n=2, first_prompt_tries={"question_generation": ["copy_failed"]},
                                   failing_sample=1)
        categories = [LexicalVaguenessCategory(), AnswerableWithoutEvidenceCategory()]
        questions, _ = self.generator(db, tmp_path, [model], n_samples=2).generate(
            ["shop"], categories, [QuestionStyle.FORMAL], [QuestionDifficulty.SIMPLE])
        assert model.retry_indices["question_generation"] == [0, 1]
        # Counter 2 was the failed sample; its retry wrote "question 5."
        assert [q.question for q in questions] == ["question 1.", "question 1.", "question 5.", "question 5.",
                                                   "question 3.", "question 4."]
        group_ids = ["amb_" + answer_hash(model.model_name, 42, LexicalVaguenessCategory(), "shop",
                                          QuestionStyle.FORMAL, QuestionDifficulty.SIMPLE, sample_index=i)
                     for i in (0, 1)]
        assert [group_id_of(q) for q in questions] == [group_ids[0]] * 2 + [group_ids[1]] * 2 + [None] * 2
        assert all(q.sql == expected_sql(sql, q) for q in questions)

    def test_resume_after_a_crash_redoes_only_the_unfinished_model(self, db, tmp_path):
        first = FakeGeneratorModel(sql="SELECT name FROM items", n=1)
        with pytest.raises(RuntimeError, match="the engine stopped"):
            self.generator(db, tmp_path, [first, FakeGeneratorModel(sql="SELECT 1", n=1, crash=True)]).generate(
                ["shop"], self.CATEGORIES, [QuestionStyle.FORMAL], [QuestionDifficulty.SIMPLE])
        # The resume reuses the first model's checkpoint and generates only with the second model
        calls_before = first.calls
        second = FakeGeneratorModel(sql="SELECT 1", n=1)
        questions, _ = self.generator(db, tmp_path, [first, second], resume=True).generate(
            ["shop"], self.CATEGORIES, [QuestionStyle.FORMAL], [QuestionDifficulty.SIMPLE], resume=True)
        assert first.calls == calls_before and second.calls == 2
        assert len(questions) == 2 * 4

    def test_one_empty_required_text_makes_a_model_error(self):
        """An output with any empty or blank required text is a model error, while an empty
        optional field, the unrelated evidence, is not: it counts as missing."""
        output = AnswerableWithEvidenceCategory.AnswerableWithEvidenceOutput
        assert any_required_text_empty(output(question="Q?", evidence_relevant=" \n"))
        assert any_required_text_empty(output(question="", evidence_relevant="E."))
        assert any_required_text_empty(SQLGenerationResponse(sql=" "))
        assert not any_required_text_empty(output(question="Q?", evidence_relevant="E.", evidence_unrelated=""))


def generate_solvable(db: DBDataset, writer: FakeGeneratorModel, difficulties: list[QuestionDifficulty]) -> list[Question]:
    """One generation run of one writer over every solvable category, one sample per recipe."""
    generator = Generator(db=db, writer_models=[writer], council_models=[], competitor_categories=[], n_samples=1,
                          seed=42, intermediate_results_folder=None)
    questions, _ = write_one_model(generator, writer, ["shop"], SOLVABLE_CATEGORIES, [QuestionStyle.FORMAL],
                                                difficulties)
    return questions


class TestSQLStepPrompt:
    """The SQL step gets no difficulty level, so the writer's SQL prompt is the prompt that
    Stage 6 gives the other council models for the same question and information."""

    def test_writer_prompt_equals_sufficiency_prompt(self, db):
        writer = FakeGeneratorModel(sql="SELECT name FROM items", n=1)
        questions = generate_solvable(db, writer, list(QuestionDifficulty))
        # Every solvable category at every level, and both meanings of each ambiguous pair
        assert {q.requested_difficulty for q in questions} == set(QuestionDifficulty)
        assert {type(q.category) for q in questions} == {type(category) for category in SOLVABLE_CATEGORIES}
        writer_prompts: list[str] = writer.prompts["sql_generation"]
        assert len(writer_prompts) == len(questions)

        # The fake writer gives every question the same SQL, and Stage 6 first removes a pair whose
        # two meanings have equivalent references, so the second meaning gets a narrower reference
        for question in questions:
            if isinstance(question, QuestionUnanswerable) and question.question_id.endswith("_1"):
                question.sql = "SELECT name FROM items WHERE price > 5"
        challenger = ScriptedModel("m2", sql_answer("SELECT 1"))
        InformationSufficiency(db, [challenger]).validate(questions)
        # The texts are unique, so the stage asks every question once, in the same order
        assert challenger.calls == [writer_prompts]

    def test_the_requested_level_reaches_the_question_prompt(self, db):
        """Two fresh writers write the same texts, so only the requested level differs between the
        two runs, and the question prompts must differ by it."""
        simple_writer = FakeGeneratorModel(sql="SELECT name FROM items", n=1)
        complex_writer = FakeGeneratorModel(sql="SELECT name FROM items", n=1)
        simple = generate_solvable(db, simple_writer, [QuestionDifficulty.SIMPLE])
        highly_complex = generate_solvable(db, complex_writer, [QuestionDifficulty.HIGHLY_COMPLEX])

        assert [q.question for q in simple] == [q.question for q in highly_complex]
        simple_requests: list[str] = simple_writer.prompts["question_generation"]
        complex_requests: list[str] = complex_writer.prompts["question_generation"]
        assert len(simple_requests) == len(complex_requests) == len(SOLVABLE_CATEGORIES)
        assert all(a != b for a, b in zip(simple_requests, complex_requests))


class TestRunSetup:
    """A generation run refuses a setup that cannot work, before any model loads."""

    @pytest.mark.parametrize("model_names", [[], ["/models/alpha", "/models/alpha/"], ["gpt-oss-120b"]],
                             ids=["none", "repeated", "bare-name"])
    def test_a_council_without_models_or_with_a_repeated_model_is_refused(self, model_names, tmp_path):
        """The parser refuses a run without --model_names, a model path given twice, which would write
        every question twice under the same ids, and a bare name that is no local folder and no hub id;
        no model is built and nothing is written."""
        with pytest.raises(SystemExit):
            run_entry_point("do_question_generation.py",
                            ["--db_name", "bird_dev", "--db_root_path", str(tmp_path / "none"),
                             "--output_path", str(tmp_path / "out.json"),
                             *(["--model_names", *model_names] if model_names else [])],
                            RefusingBackend)
        assert not (tmp_path / "out.json").exists()

    def test_the_request_limit_reaches_every_council_engine(self, db, tmp_path):
        """--max_num_seqs sets the request limit of every council model's vLLM engine."""
        class Stop(Exception):
            pass

        engine_settings: list[dict] = []

        class RecordingBackend:
            def __init__(self, *args, model_kwargs=None, **kwargs):
                engine_settings.append(model_kwargs)
                raise Stop()

        with pytest.raises(Stop):
            run_entry_point("do_question_generation.py",
                            ["--db_name", "test", "--db_root_path", db.db_root_path, "--max_num_seqs", "64",
                             "--model_names", "/models/gpt-oss-120b", "/models/Qwen3.5-122B-A10B-FP8",
                             "--output_path", str(tmp_path / "out.json")],
                            RecordingBackend)
        assert engine_settings and all(settings["max_num_seqs"] == 64 for settings in engine_settings)

    def test_a_run_without_checkpoints_or_over_an_existing_output_warns(self, db, tmp_path, caplog):
        """A run without an intermediate folder cannot resume, and a new run replaces an existing question
        file at its end, so both say so at the start. A resume into its own output does not."""
        class Stop(Exception):
            pass

        class StoppingBackend:
            def __init__(self, *args, **kwargs):
                raise Stop()

        output = tmp_path / "out.json"
        output.write_text("[]", encoding="utf-8")
        argv = ["--db_name", "test", "--db_root_path", db.db_root_path, "--model_names", "/models/gpt-oss-120b",
                "--output_path", str(output)]
        with caplog.at_level(logging.WARNING), pytest.raises(Stop):
            run_entry_point("do_question_generation.py", argv, StoppingBackend)
        assert "No --intermediate_results_folder" in caplog.text and "replaces it" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING), pytest.raises(Stop):
            run_entry_point("do_question_generation.py",
                            [*argv, "--intermediate_results_folder", str(tmp_path / "run"), "--resume"], StoppingBackend)
        assert "No --intermediate_results_folder" not in caplog.text and "replaces it" not in caplog.text

    def test_a_database_root_without_databases_is_refused(self, db, tmp_path):
        """A root in another layout, here a database file not named after its folder, holds no
        database, so the run stops and names the root instead of generating nothing."""
        import tests.helpers.fake_vllm  # noqa: F401  (the launcher imports the vLLM adapter)
        from do_question_generation import get_categories_styles_difficulties_dbids

        root = tmp_path / "other_layout"
        (root / "shop").mkdir(parents=True)
        (root / "shop" / "data.sqlite").touch()
        with pytest.raises(ValueError) as error:
            get_categories_styles_difficulties_dbids(None, None, None, None, DBDataset(str(root), "test"))
        assert str(root) in str(error.value)
        # The usual layout gives its databases
        assert get_categories_styles_difficulties_dbids(None, None, None, None, db)[3] == ["shop"]


def test_a_refused_setting_ends_the_attempt_in_the_usage_log(db, tmp_path, monkeypatch):
    # The usage log records how each attempt ended, so the checks that run before any
    # model loads must sit inside the run-end record
    import json
    from utils.run_records import USAGE_LOG_ENV_VAR

    path = tmp_path / "usage.jsonl"
    monkeypatch.setenv(USAGE_LOG_ENV_VAR, str(path))
    with pytest.raises(ValueError, match="NoSuchCategory"):
        run_entry_point("do_question_generation.py",
                        ["--db_name", "test", "--db_root_path", db.db_root_path,
                         "--model_names", "/models/a", "/models/b", "/models/c",
                         "--categories", "NoSuchCategory", "--output_path", str(tmp_path / "out.json")],
                        RefusingBackend)
    last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    assert (last["event"], last["outcome"], last["error_type"]) == ("end", "stopped", "ValueError")


def _council_argv(root, db_root, models, output, folder) -> list[str]:
    """One database, one style, one difficulty and two categories, with three council models."""
    from dataset_dataclasses.question import get_all_question_difficulties, get_all_question_styles
    return ["--db_name", "tiny", "--db_root_path", str(db_root), "--model_names", *models,
            "--categories", "AnswerableWithoutEvidenceCategory", "LexicalVaguenessCategory",
            "--styles", get_all_question_styles()[0].value, "--difficulties", get_all_question_difficulties()[0].value,
            "--intermediate_results_folder", str(folder), "--output_path", str(output)]


def test_a_council_behind_an_api_writes_the_questions_and_its_run_settings_name_the_backend(tmp_path, monkeypatch):
    # Every council model, writer and validator, is built on the API backend with its sampling values,
    # the writers with n samples; the run settings record the backend, the attempt the key's variable
    # only, and a resume on another backend is refused
    import json
    import models.api_backends
    from generators.checkpoint import load_manifest
    from tests.helpers.pipeline import PipelineWorld, build_model_folders, build_shop_database, fake_backend

    council = build_model_folders(tmp_path / "models", 3)
    db_root = build_shop_database(tmp_path / "databases")
    world = PipelineWorld()
    built: list[tuple[str, str, dict]] = []

    def api_model(backend, model_name, config, reasoning, sampling_kwargs, copy_max_tokens):
        built.append((backend, model_name, dict(sampling_kwargs)))
        return fake_backend(world)(model_name, sampling_kwargs=sampling_kwargs)

    monkeypatch.setattr(models.api_backends, "make_api_model", api_model)
    monkeypatch.setenv("COUNCIL_TEST_KEY", "sk-council-SECRET")
    output, folder = tmp_path / "questions.json", tmp_path / "run"
    api = ["--council_backend", "openai_compatible", "--api_base_url", "http://localhost:9/v1",
           "--api_key_env", "COUNCIL_TEST_KEY"]
    run_entry_point("do_question_generation.py", _council_argv(tmp_path, db_root, council, output, folder)
                    + api + ["--n_samples", "2"], RefusingBackend)

    assert json.loads(output.read_text(encoding="utf-8"))
    assert [(backend, name) for backend, name, _ in built] == [("openai_compatible", name) for name in council * 2]
    assert [sampling.get("n") for _, _, sampling in built] == [2, 2, 2, None, None, None]
    assert all(sampling["seed"] == 42 for _, _, sampling in built)
    manifest = load_manifest(str(folder))
    assert manifest["settings"]["decoding"]["council_backend"] == {
        "name": "openai_compatible", "base_url": "http://localhost:9/v1", "token_limit_parameter": "max_tokens",
        "structured_output": "json_schema"}
    [attempt] = manifest["attempts"]
    assert attempt["council_api"]["api_key_env"] == "COUNCIL_TEST_KEY" and "engine_kwargs" not in attempt
    assert "sk-council-SECRET" not in (folder / "generation_manifest.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="settings"):
        run_entry_point("do_question_generation.py", _council_argv(tmp_path, db_root, council, output, folder)
                        + ["--n_samples", "2", "--resume"], fake_backend(world))


@pytest.mark.parametrize("options, message", [
    (["--council_backend", "openai"], "requires --api_key_env"),
    (["--api_timeout", "5"], "needs an API backend (--council_backend)"),
    (["--council_backend", "openai_compatible", "--api_base_url", "http://localhost:9/v1",
      "--tensor_parallel_size", "2"], "--tensor_parallel_size needs --council_backend vllm"),
])
def test_council_backend_options_without_effect_are_refused(options, message, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_entry_point("do_question_generation.py",
                        ["--db_root_path", str(tmp_path), "--model_names", "/models/a", *options], RefusingBackend)
    assert message in capsys.readouterr().err
