"""Tests for the validation pipeline of generation and its checkpoints, with a fake council: the
order of the stages, which questions each stage checks, the two meanings of an ambiguous question
kept or removed together across the stages, the run folder and its checkpoint files, and resumes.

Each stage's own rules are tested in tests/test_val_rules.py, tests/test_val_council.py and
tests/test_val_challengers.py, and the whole run from the launcher in tests/test_pipeline.py.
"""
from dataclasses import asdict
import logging

import pytest

from categories import get_all_categories
from categories.answerable import AnswerableWithoutEvidenceCategory
from categories.lexical_vagueness import LexicalVaguenessCategory
from categories.missing_schema_entities import MissingSchemaEntitiesCategory
from dataset_dataclasses.council_tracking import (
    AnswerTryRecord, ModelVote, QuestionVotes, AttemptJudgment, ChallengerAttemptRecord,
    EVENT_GROUP_PARTNER_REMOVED, EVENT_REFERENCE_NOT_REACHED, EVENT_SAME_RESULTS, StageEvent, StageResult,
)
from dataset_dataclasses.question import Question, QuestionUnanswerable, QuestionStyle, QuestionDifficulty
from generators.checkpoint import load_checkpoint, load_manifest, prepare_run_folder, save_checkpoint
from generators.generator import Generator
from tests.helpers.generation import OUTSIDE_WRITER, ScriptedCouncil
from validators.information_sufficiency import InformationSufficiency

SUFFICIENCY = InformationSufficiency.stage_name


class TestRunCheckpoints:
    """The run folder records the settings, and each checkpoint holds questions and records together."""

    def test_resume_requires_the_same_settings(self, tmp_path):
        folder = str(tmp_path / "run")
        prepare_run_folder(folder, {"seed": 42, "models": ["a"]}, resume=True)
        prepare_run_folder(folder, {"seed": 42, "models": ["a"]}, resume=True)
        with pytest.raises(ValueError, match="seed"):
            prepare_run_folder(folder, {"seed": 43, "models": ["a"]}, resume=True)
        with pytest.raises(ValueError, match="already holds"):
            prepare_run_folder(folder, {"seed": 42, "models": ["a"]}, resume=False)

    def test_a_resume_of_a_folder_without_a_run_says_that_it_starts_over(self, tmp_path, caplog):
        """--resume on a folder without a run, such as a mistyped one, starts a new run, so the run says so."""
        folder = str(tmp_path / "run")
        with caplog.at_level(logging.WARNING, logger="generators.checkpoint"):
            prepare_run_folder(folder, {"seed": 42}, resume=True)
        assert "starts from the beginning" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="generators.checkpoint"):
            prepare_run_folder(folder, {"seed": 42}, resume=True)
        assert "starts from the beginning" not in caplog.text

    def test_a_resume_with_other_code_warns_and_keeps_both_attempts(self, tmp_path, caplog):
        """A resume whose code, libraries or SQLite differ from the previous attempt's says so, as the benchmark
        does; a resume in the same environment says nothing of the kind."""
        folder = str(tmp_path / "run")
        first = {"git": {"commit": "abc", "diff_sha256": "d0"}, "library_versions": {"vllm": "0.32.0"},
                 "sqlite_version": "3.45.0", "gpus": ["4 x H100"]}
        prepare_run_folder(folder, {"seed": 42}, resume=False, attempt_info=first)
        with caplog.at_level(logging.WARNING, logger="utils.run_records"):
            prepare_run_folder(folder, {"seed": 42}, resume=True, attempt_info={**first, "gpus": ["2 x H200"]})
        assert "environment changed" not in caplog.text
        with caplog.at_level(logging.WARNING, logger="utils.run_records"):
            prepare_run_folder(folder, {"seed": 42}, resume=True,
                               attempt_info={**first, "git": {"commit": "def", "diff_sha256": "d0"}})
        assert "environment changed" in caplog.text and "'abc'" in caplog.text and "gpus" not in caplog.text
        assert len(load_manifest(folder)["attempts"]) == 3

    def test_checkpoint_round_trip(self, tmp_path):
        folder = str(tmp_path / "run")
        prepare_run_folder(folder, {"seed": 42}, resume=False)
        q = QuestionUnanswerable(db_id="shop", question="Q?", evidence=None, sql="SELECT 1",
                                 category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                 question_difficulty=QuestionDifficulty.MODERATE, hidden_knowledge="h",
                                 is_solvable=True, ambiguity_group_id="amb_1",
                                 requested_difficulty=QuestionDifficulty.SIMPLE, generator_model="m",
                                 question_id="q_1_0")
        tries = [AnswerTryRecord(retry_index=0, status="copy_failed", copy=None, free_answer="x", forced_closure=True),
                 AnswerTryRecord(retry_index=1, status="accepted", copy={"sql": "SELECT 1"}, free_answer="SELECT 1",
                                 forced_closure=False)]
        stage = StageResult(
            stage_name="unsolvability_verification", validities=[True],
            question_votes=[QuestionVotes(0, "Q?", [ModelVote("m", False, wrote_question=True)], True,
                                          question_id="q_1_0")],
            events=[StageEvent.for_question(EVENT_GROUP_PARTNER_REMOVED, q, detail="x")],
            attempt_judgments=[AttemptJudgment(0, "q_1_0", "Q?", "m", "SELECT 1", [ModelVote("j", False, tries=tries)],
                                               False)],
            challenger_attempts=[ChallengerAttemptRecord(0, "q_1_0", "m", "SELECT 1", None, 1, tries)],
        )
        save_checkpoint(folder, "after_x", [q], [stage])
        questions, tracking, _ = load_checkpoint(folder, "after_x")
        assert questions[0].ambiguity_group_id == "amb_1" and questions[0].generator_model == "m"
        assert questions[0].requested_difficulty == QuestionDifficulty.SIMPLE
        assert tracking == [stage]

    def test_vote_record_round_trip_and_an_incomplete_record_is_refused(self):
        """A full vote record loads back equal, and a record without one of its fields is refused
        instead of loading with a guessed value."""
        vote = ModelVote(model_name="m1", vote=1, competitor="Conflicting Knowledge", own_category_first=False,
                         wrote_question=True, confirmed_competitor=True,
                         confirmation_tries=[AnswerTryRecord(0, "accepted", {"answer": "B"}, "B", False)])
        assert ModelVote.from_dict(asdict(vote)) == vote
        incomplete = asdict(vote)
        del incomplete["wrote_question"]
        with pytest.raises(KeyError):
            ModelVote.from_dict(incomplete)


def interpretation(sql: str, hidden: str, group: str, text: str) -> QuestionUnanswerable:
    return QuestionUnanswerable(db_id="shop", question=text, evidence=None, sql=sql,
                                category=LexicalVaguenessCategory(), question_style=QuestionStyle.FORMAL,
                                question_difficulty=QuestionDifficulty.SIMPLE, hidden_knowledge=hidden,
                                is_solvable=True, ambiguity_group_id=group, generator_model=OUTSIDE_WRITER)


def answerable(text: str, sql: str) -> Question:
    return Question(db_id="shop", question=text, evidence=None, sql=sql,
                    category=AnswerableWithoutEvidenceCategory(), question_style=QuestionStyle.FORMAL,
                    question_difficulty=QuestionDifficulty.SIMPLE, generator_model=OUTSIDE_WRITER)


def candidates() -> list[Question]:
    """Candidates that ScriptedCouncil keeps or removes at known stages."""
    return [
        interpretation("SELECT name FROM items WHERE price > 5", "Above 5.", "g_ok", "Expensive items?"),
        interpretation("SELECT name FROM items WHERE price > 8", "Above 8.", "g_ok", "Expensive items?"),
        # One interpretation has a broken reference SQL, so Stage 2 removes it and its partner
        interpretation("SELECT nope FROM items", "Cheap means below 5.", "g_bad", "Cheap items?"),
        interpretation("SELECT name FROM items WHERE price < 8", "Below 8.", "g_bad", "Cheap items?"),
        # Both interpretations give the same rows, so Stage 2 removes the group before any model is asked
        interpretation("SELECT name FROM items WHERE price > 6", "Above 6.", "g_same", "Pricey items?"),
        interpretation("SELECT name FROM items WHERE price >= 7", "At least 7.", "g_same", "Pricey items?"),
        # A copy of the output template, which the placeholder check removes
        answerable("<...>", "SELECT name FROM items"),
        answerable("List the item names.", "SELECT name FROM items"),
        # The council does not reach this reference, so Stage 6 removes it
        answerable("Show the item prices.", "SELECT price FROM items"),
        QuestionUnanswerable(db_id="shop", question="What colour is each item?", evidence=None, sql=None,
                             category=MissingSchemaEntitiesCategory(), question_style=QuestionStyle.FORMAL,
                             question_difficulty=QuestionDifficulty.SIMPLE,
                             hidden_knowledge="The table has no colour column.", is_solvable=False,
                             generator_model=OUTSIDE_WRITER),
    ]


KEPT: list[str] = ["Expensive items?", "Expensive items?", "List the item names.", "What colour is each item?"]


class StageRecordingCouncil(ScriptedCouncil):
    """ScriptedCouncil that records the stage of each call and can stop in one stage, as a crashed engine does."""

    def __init__(self, stop_in: str | None = None):
        super().__init__()
        self.stop_in = stop_in
        self.stages: list[str | None] = []

    def answer_batch(self, prompts, constraints, retry_index=0, sample_index=None):
        self.stages.append(self._log_tag)
        if self._log_tag == self.stop_in:
            raise RuntimeError("the engine stopped")
        return super().answer_batch(prompts, constraints, retry_index, sample_index)


class TestValidationPipeline:
    """One pass through every stage, and a resume after a crash inside a stage."""

    def generator(self, db, tmp_path, council: ScriptedCouncil, resume: bool = False) -> Generator:
        generator = Generator(db=db, writer_models=[], council_models=[council], competitor_categories=get_all_categories(),
                              n_samples=1, seed=42, intermediate_results_folder=str(tmp_path / "run"))
        generator.start_run({"test": 1}, resume=resume)
        return generator

    def test_validation_keeps_or_removes_pairs_together(self, db, tmp_path):
        kept, report = self.generator(db, tmp_path, ScriptedCouncil()).validate(candidates())
        assert sorted(q.question for q in kept) == KEPT
        stages = {stage.stage_name: stage for stage in report.stages}
        assert report.stages[0].stage_name == "placeholder_check"
        assert stages["placeholder_check"].validities.count(False) == 1
        # The partner of the interpretation that Stage 2 removed goes with it
        partner_events = [e for e in stages["sql_executability"].events if e.event == EVENT_GROUP_PARTNER_REMOVED]
        assert [e.ambiguity_group_id for e in partner_events] == ["g_bad"]
        # Stage 2 also removes the pair whose meanings give the same rows, with one event per meaning
        same_events = [e for e in stages["sql_executability"].events if e.event == EVENT_SAME_RESULTS]
        assert [e.ambiguity_group_id for e in same_events] == ["g_same", "g_same"]

        # Stage 6 runs after the earlier steps and right before Stage 7, and checks every solvable
        # question left, not the unanswerable one
        names = [stage.stage_name for stage in report.stages]
        assert names[names.index(SUFFICIENCY) - 1] in {"gt_satisfaction", "evidence_necessity"}
        assert names.index("unsolvability_verification") == names.index(SUFFICIENCY) + 1
        sufficiency = stages[SUFFICIENCY]
        assert [qv.question_text for qv in sufficiency.question_votes] == [
            "Expensive items?", "Expensive items?", "List the item names.", "Show the item prices."]
        assert sufficiency.validities == [True, True, True, False]
        assert [(e.event, e.question_text) for e in sufficiency.events] == [
            (EVENT_REFERENCE_NOT_REACHED, "Show the item prices.")]

    def test_a_resume_with_a_gap_in_the_checkpoints_is_refused(self, db, tmp_path):
        """Every step writes its checkpoint, so a later checkpoint without an earlier one means that the
        steps changed since the run started (here: as if Stage 4 had been added), and a resume would skip it."""
        self.generator(db, tmp_path, ScriptedCouncil()).validate(candidates())
        (tmp_path / "run" / "intermediate_after_gt_satisfaction.json").unlink()
        with pytest.raises(ValueError, match="after_gt_satisfaction"):
            self.generator(db, tmp_path, ScriptedCouncil(), resume=True).validate(candidates(), resume=True)

    def test_a_resume_within_a_stage_repeats_only_that_stage(self, db, tmp_path):
        stopping = StageRecordingCouncil(stop_in=SUFFICIENCY)
        with pytest.raises(RuntimeError, match="the engine stopped"):
            self.generator(db, tmp_path, stopping).validate(candidates())
        assert "gt_satisfaction" in stopping.stages and stopping.stages[-1] == SUFFICIENCY

        council = StageRecordingCouncil()
        kept, report = self.generator(db, tmp_path, council, resume=True).validate(candidates(), resume=True)
        # The resume starts from the checkpoint before the stage: no earlier stage calls a model again
        assert council.stages[0] == SUFFICIENCY
        assert not {"category_conformance", "gt_satisfaction"} & set(council.stages)
        assert sorted(q.question for q in kept) == KEPT
        names = [stage.stage_name for stage in report.stages]
        assert names.count(SUFFICIENCY) == 1 and "gt_satisfaction" in names
