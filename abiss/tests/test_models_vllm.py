"""Tests of the vLLM adapter (models/model_vllm.py) with a fake engine: the two-step call, the stated answer, the retry seeds, the length check, the usage log, the trace log, the token counts and the sleep levels.

Every request is answered in two steps: a free answer with the model's own sampling, then a
greedy copy of that answer into the request's JSON format, which continues the same tokens.
A finished free answer that ends with a JSON object that fits the format is the answer, and
no copy runs for it. tests/test_stated_answer.py tests that rule on exact texts; this file
tests what the adapter does with it.

The fake engine (tests/helpers/fake_vllm.py) records every request: the free requests that
LLM.chat receives and the token prompts of the copies that LLM.generate receives. It returns
scripted outputs, whose token IDs end with the end-of-turn token after a normal end, as
vLLM's do (vLLM v0.32.0 keeps the stop token in token_ids). The last class reads the
reasoning markers and end-of-turn tokens from real tokenizer files, offline.
"""
import types
from typing import ClassVar, Union

import pytest
from pydantic import BaseModel, RootModel

# Imported before models.model_vllm: it registers a stub vllm package when vLLM is not installed
from tests.helpers.fake_vllm import (  # noqa: F401  (fixtures are used by name)
    AnswerSchema, _FakeLLM, _WordTokenizer, _plain_tokenizer, _records, _thinking_tokenizer, make_model, trace_log,
    usage_log)
import models.model_vllm as model_vllm  # noqa: E402
from agents.prompts.system_response_prompt import SQLAction, SystemAction  # noqa: E402
from dataset_dataclasses.council_tracking import answer_try_records  # noqa: E402
from models.model import TokenCounts  # noqa: E402
from models.model_vllm import ModelVLLM, ReasoningMarkers, read_end_of_turn_ids, read_reasoning_markers  # noqa: E402


class _SQLAnswer(BaseModel):
    sql: str


class _QuestionAnswer(BaseModel):
    question: str


class _OneAction(RootModel[Union[_SQLAnswer, _QuestionAnswer]]):
    """A constraint whose answer takes one of two forms, as the tested systems' one-action format does."""


def _harmony_tokenizer() -> _WordTokenizer:
    """Like GPT-OSS: Harmony special tokens, no <think> markers."""
    return _WordTokenizer(["<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|return|>"],
                          "<|return|>", "<|start|>assistant")


class TestContinuation:
    def test_normal_end_drops_the_end_of_turn_token_and_adds_a_newline(self, make_model):
        # Prose does not fit the format, so the answer goes to the copy
        free_text = "The user wants x. </think> The answer is x"
        model, llm = make_model([(free_text + " <eos>", "stop")], [('{"answer":"x"}', "stop")])

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        expected = llm.free_prompt_ids() + llm._encode(free_text) + llm._encode("\n")
        assert llm.generate_calls[0]["prompts"] == [expected]
        assert answer.status == "copied" and answer.response == AnswerSchema(answer="x")
        assert answer.free_answer == "The answer is x" and answer.forced_closure is False

    def test_end_of_turn_token_of_the_engines_generation_config_is_dropped(self, make_model):
        # Gemma-3-like folder without generation_config.json: vLLM builds its generation
        # config from config.json and stops on <end_of_turn>, which the tokenizer does not name
        tokenizer = _plain_tokenizer()
        end_of_turn = tokenizer.encode("<end_of_turn>")[0]
        model, llm = make_model([("x <end_of_turn>", "stop")], [('{"answer":"x"}', "stop")],
                                tokenizer=tokenizer, generation_config={"eos_token_id": [tokenizer.eos_token_id, end_of_turn]})

        model.answer_batch(["question"], [AnswerSchema])

        assert llm.generate_calls[0]["prompts"] == [llm.free_prompt_ids() + llm._encode("x") + llm._encode("\n")]

    def test_budget_cut_inside_reasoning_is_closed_and_goes_straight_to_the_copy(self, make_model, usage_log):
        # A draft JSON inside the reasoning is not an answer
        free_text = 'The user wants a count. Draft {"answer": "draft"} but'
        model, llm = make_model([(free_text, "length")], [('{"answer":"draft"}', "stop")])

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        expected = llm.free_prompt_ids() + llm._encode(free_text) + llm._encode("</think>") + llm._encode("\n")
        assert llm.generate_calls[0]["prompts"] == [expected]
        assert answer.forced_closure is True and answer.free_answer is None
        assert answer.status == "copied"
        assert _records(usage_log, "free")[0]["forced_closures"] == 1

    def test_cut_after_the_reasoning_goes_to_the_copy_as_it_is(self, make_model):
        # A cut answer may stop before a revision, so even a JSON that fits goes to the copy
        free_text = 'Thinking done. </think> So : {"answer":"y"}'
        model, llm = make_model([(free_text, "length")], [('{"answer":"y"}', "stop")])

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        assert llm.generate_calls[0]["prompts"] == [llm.free_prompt_ids() + llm._encode(free_text) + llm._encode("\n")]
        assert answer.forced_closure is False and answer.free_answer == 'So : {"answer":"y"}'
        assert (answer.status, answer.response) == ("copied", AnswerSchema(answer="y"))

    def test_model_without_reasoning_markers_never_closes_reasoning(self, make_model):
        # '<think>' is several tokens for this tokenizer, so the model has no reasoning to close.
        # Its output was cut, so even a JSON that fits goes to the copy
        free_text = 'Let me <think> about it . So : {"answer":"y"}'
        model, llm = make_model([(free_text, "length")], [('{"answer":"y"}', "stop")], tokenizer=_plain_tokenizer())

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        assert model.reasoning_markers is None
        assert llm.generate_calls[0]["prompts"] == [llm.free_prompt_ids() + llm._encode(free_text) + llm._encode("\n")]
        assert answer.forced_closure is False and answer.free_answer == 'Let me < think > about it . So : {"answer":"y"}'
        assert answer.status == "copied"

    @pytest.mark.parametrize("final_header", ["<|channel|>final<|message|>",
                                              "<|channel|>final <|constrain|>json<|message|>"])
    def test_gpt_oss_override_continues_after_the_final_channel(self, make_model, final_header):
        final_text = ("<|channel|>analysis<|message|>Count rows. <|end|><|start|>assistant"
                      + final_header + "Use the count")
        model, llm = make_model([(final_text + " <|return|>", "stop")], [('{"answer":"x"}', "stop")],
                                tokenizer=_harmony_tokenizer(), folder="gpt-oss-120b")

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        assert llm.generate_calls[0]["prompts"] == [llm.free_prompt_ids() + llm._encode(final_text) + llm._encode("\n")]
        assert answer.forced_closure is False and answer.free_answer == "Use the count"

    def test_gpt_oss_override_closes_an_analysis_cut_by_the_budget(self, make_model):
        analysis_text = "<|channel|>analysis<|message|>Count the rows and"
        model, llm = make_model([(analysis_text, "length")], [('{"answer":"x"}', "stop")],
                                tokenizer=_harmony_tokenizer(), folder="gpt-oss-120b")

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        closure = llm._encode("<|end|><|start|>assistant<|channel|>final<|message|>")
        assert llm.generate_calls[0]["prompts"] == [llm.free_prompt_ids() + llm._encode(analysis_text) + closure
                                                    + llm._encode("\n")]
        assert answer.forced_closure is True and answer.free_answer is None


class TestCopy:
    def test_copy_is_greedy_and_constrained_by_each_requests_schema(self, make_model):
        free_script = [("x </think> SELECT 1 <eos>", "stop"), ("y </think> Which year? <eos>", "stop")]
        copy_script = [('{"answer":"one"}', "stop"), ('{"question":"Which year?"}', "stop")]
        model, llm = make_model(free_script, copy_script, copy_max_tokens=30)

        answers = model.answer_batch(["first", "second"], [AnswerSchema, _OneAction])

        free_params = llm.chat_calls[0]["sampling_params"].kwargs
        assert free_params == {"n": 1, "max_tokens": 10, "temperature": 0.6, "top_k": 20, "seed": 42}
        copy_params = [params.kwargs for params in llm.generate_calls[0]["sampling_params"]]
        for params, constraint in zip(copy_params, [AnswerSchema, _OneAction]):
            structured = params.pop("structured_outputs").kwargs
            assert params == {"n": 1, "temperature": 0.0, "max_tokens": 30}
            # Compact JSON is an engine setting in vLLM v0.32.0 (utils.model_configs.get_engine_kwargs)
            assert structured == {"json": constraint.model_json_schema()}
        # A RootModel over a union validates into the matching form
        assert answers[1].response.root == _QuestionAnswer(question="Which year?")  # type: ignore[union-attr]

    def test_copy_uses_a_constraints_own_grammar(self, make_model):
        """A constraint with COPY_GRAMMAR is copied under that grammar, every other one under its schema."""
        class _GrammarAnswer(BaseModel):
            answer: str
            COPY_GRAMMAR: ClassVar[str] = 'root ::= "{\\"answer\\":\\"one\\"}"'

        free_script = [("x </think> one <eos>", "stop"), ("y </think> one <eos>", "stop")]
        copy_script = [('{"answer":"one"}', "stop"), ('{"answer":"one"}', "stop")]
        model, llm = make_model(free_script, copy_script, copy_max_tokens=30)

        answers = model.answer_batch(["first", "second"], [AnswerSchema, _GrammarAnswer])

        structured = [params.kwargs["structured_outputs"].kwargs for params in llm.generate_calls[0]["sampling_params"]]
        assert structured == [{"json": AnswerSchema.model_json_schema()}, {"grammar": _GrammarAnswer.COPY_GRAMMAR}]
        assert answers[1].response == _GrammarAnswer(answer="one")

    def test_copy_is_parsed_as_it_is(self, make_model):
        # Removing comment-like text from the JSON before parsing it would corrupt SQL such as
        # '/*premium*/' inside a string
        copy_text = '{"sql":"SELECT \'/*premium*/\' AS label"}'
        model, _ = make_model([("x </think> ok <eos>", "stop")], [(copy_text, "stop")])

        [answer] = model.answer_batch(["question"], [_SQLAnswer])

        assert answer.response == _SQLAnswer(sql="SELECT '/*premium*/' AS label")

    @pytest.mark.parametrize("copy_text, finish_reason", [
        ('{"answer":"cut', "length"),   # the copy ran out of its allowance
        ('{"other":"x"}', "stop"),      # valid JSON that the constraint rejects
    ])
    def test_failed_copy_gives_no_response(self, make_model, usage_log, copy_text, finish_reason):
        model, _ = make_model([("x </think> stated <eos>", "stop")], [(copy_text, finish_reason)])

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        assert answer.response is None and answer.status == "copy_failed"
        assert answer.free_answer == "stated"
        assert _records(usage_log, "copy")[0]["failed_copies"] == 1


class TestStatedAnswer:
    """A finished free answer that ends with a JSON object that fits the format is the answer, and no copy runs for it."""

    @pytest.mark.parametrize("tokenizer, free_text", [
        (_thinking_tokenizer, 'x </think> Let me think step by step . The user wants y . {"answer":"y"}'),
        (_plain_tokenizer, 'Let me think step by step . The user wants y . {"answer":"y"}'),
    ])
    def test_a_stated_answer_that_fits_needs_no_copy(self, make_model, usage_log, trace_log, tokenizer, free_text):
        # Prose before the JSON is allowed, for a model with reasoning markers and for one without
        model, llm = make_model([(free_text + " <eos>", "stop")], [], tokenizer=tokenizer())

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        assert llm.generate_calls == []
        assert (answer.status, answer.response, answer.copy_text) == ("stated", AnswerSchema(answer="y"), None)
        # The record keeps the whole visible answer, prose included
        assert answer.free_answer == 'Let me think step by step . The user wants y . {"answer":"y"}'
        assert answer.tokens is not None
        assert (answer.tokens.copy_input_tokens, answer.tokens.copy_cached_input_tokens,
                answer.tokens.copy_output_tokens) == (0, None, 0)
        copy_record = _records(usage_log, "copy")[0]
        assert (copy_record["requests"], copy_record["stated_answers"], copy_record["failed_copies"]) == (0, 1, 0)
        [line] = _records(trace_log)
        assert (line["copy_status"], line["copy_text"], line["copy_finish_reason"]) == ("stated", None, None)
        assert (line["trace_id"], line["free_answer"]) == (answer.trace_id, answer.free_answer)

    def test_a_left_out_field_that_allows_only_null_counts_as_null(self, make_model, usage_log):
        # Some tested systems state only the field of the action that they take
        model, llm = make_model([('x </think> {"system_sql":"SELECT 1"} <eos>', "stop")], [])

        [answer] = model.answer_batch(["question"], [SystemAction])

        assert llm.generate_calls == [] and answer.status == "stated"
        assert answer.response.root == SQLAction(system_question=None, system_sql="SELECT 1",  # type: ignore[union-attr]
                                                 system_feedback=None)
        copy_record = _records(usage_log, "copy")[0]
        assert (copy_record["stated_answers"], copy_record["stated_left_out_nulls"]) == (1, 1)

    @pytest.mark.parametrize("cut_first", [True, False])
    def test_each_answer_of_a_batch_uses_its_own_finish_reason(self, make_model, cut_first):
        cut_text = 'a </think> So : {"answer":"1"}'
        cut, finished = (cut_text, "length"), ('b </think> So : {"answer":"2"} <eos>', "stop")
        model, llm = make_model([cut, finished] if cut_first else [finished, cut], [('{"answer":"1"}', "stop")])

        answers = model.answer_batch(["first", "second"], [AnswerSchema, AnswerSchema])

        cut_idx = 0 if cut_first else 1
        assert answers[cut_idx].status == "copied"
        assert (answers[1 - cut_idx].status, answers[1 - cut_idx].response) == ("stated", AnswerSchema(answer="2"))
        # One copy, which continues the cut answer's own request
        assert llm.generate_calls[0]["prompts"] == [
            llm.free_prompt_ids(0, cut_idx) + llm._encode(cut_text) + llm._encode("\n")]

    @pytest.mark.parametrize("cut_sample", [0, 1])
    def test_each_sample_uses_its_own_finish_reason(self, make_model, cut_sample):
        cut_text = 'a </think> So : {"answer":"1"}'
        cut, finished = (cut_text, "length"), ('b </think> So : {"answer":"2"} <eos>', "stop")
        free_script = [cut, finished] if cut_sample == 0 else [finished, cut]
        model, llm = make_model(free_script, [('{"answer":"1"}', "stop")], n=2)

        answers = model.answer_batch(["question"], [AnswerSchema])

        assert answers[cut_sample].status == "copied"
        assert (answers[1 - cut_sample].status, answers[1 - cut_sample].response) == ("stated", AnswerSchema(answer="2"))
        # One copy, which continues the cut sample's own output
        assert llm.generate_calls[0]["prompts"] == [llm.free_prompt_ids() + llm._encode(cut_text) + llm._encode("\n")]

    def test_try_records_keep_the_answer_path(self, make_model):
        # A failed copy is sampled again, and the retry states a fitting answer
        free_script = [("a </think> prose <eos>", "stop"), ('b </think> {"answer":"y"} <eos>', "stop")]
        model, _ = make_model(free_script, [('{"other":"x"}', "stop")])

        [result] = model.generate_batch_with_retries(["question"], [AnswerSchema])
        records = answer_try_records(result)

        assert [(r.status, r.answer_path) for r in records] == [("copy_failed", "copy_failed"), ("accepted", "stated")]
        assert records[1].copy == {"answer": "y"}


class TestRetries:
    def test_failed_copy_is_sampled_again_with_the_next_seed(self, make_model, usage_log):
        # The copy of the second prompt does not validate, so only that prompt is sent again,
        # with retry index 1 and the base seed + 1, and both tries come back
        free_script = [("a </think> one <eos>", "stop"), ("b </think> two <eos>", "stop"),
                       ("c </think> three <eos>", "stop")]
        copy_script = [('{"answer":"1"}', "stop"), ('{"other":"x"}', "stop"), ('{"answer":"3"}', "stop")]
        model, llm = make_model(free_script, copy_script)

        results = model.generate_batch_with_retries(["first", "second"], [AnswerSchema, AnswerSchema])

        assert llm.chat_calls[1]["messages"] == [[{"role": "user", "content": "second"}]]
        assert [(r["retry_index"], r["seed"]) for r in _records(usage_log, "free")] == [(0, 42), (1, 43)]
        assert [[t.status for t in result.tries] for result in results] == [["accepted"], ["copy_failed", "accepted"]]
        assert results[1].tries[0].answer.free_answer == "two" and results[1].response == AnswerSchema(answer="3")
        # The model keeps its base seed for the next call
        assert model.sampling_kwargs["seed"] == 42  # type: ignore[index]

    def test_multi_sample_retry_redraws_only_the_failed_sample_and_traces_every_try(self, make_model, trace_log):
        # Two samples per prompt take the seeds 42 and 43. The copy of sample 1 is cut, so
        # sample 1 alone is drawn again, with the seed 42 + 1 * 2 + 1 = 45 that no sample used
        free_script = [("a </think> one <eos>", "stop"), ("b </think> two <eos>", "stop"),
                       ("c </think> three <eos>", "stop")]
        copy_script = [('{"answer":"1"}', "stop"), ('{"answer":"cut', "length"), ('{"answer":"3"}', "stop")]
        model, llm = make_model(free_script, copy_script, n=2)

        results = model.generate_batch_with_retries(["question"], [AnswerSchema])

        first_params, retry_params = (call["sampling_params"].kwargs for call in llm.chat_calls)
        assert (first_params["n"], first_params["seed"]) == (2, 42)
        assert (retry_params["n"], retry_params["seed"]) == (1, 45)
        assert [[t.status for t in result.tries] for result in results] == [["accepted"], ["copy_failed", "accepted"]]
        assert results[1].response == AnswerSchema(answer="3")

        # Every try writes one trace line, the failed copy included, and its answer points to it
        lines = _records(trace_log)
        answers = [answer_try.answer for result in results for answer_try in result.tries]
        assert [line["trace_id"] for line in lines] == [answer.trace_id for answer in answers]
        assert len({answer.trace_id for answer in answers} - {None}) == 3
        # The free output keeps its reasoning marker and end-of-turn token, and the copy is
        # kept as the engine wrote it, also when it failed
        assert [(line["free_output"], line["free_answer"], line["copy_text"], line["copy_status"])
                for line in lines] == [
            ("a </think> one <eos>", "one", '{"answer":"1"}', "copied"),
            ("b </think> two <eos>", "two", '{"answer":"cut', "copy_failed"),
            ("c </think> three <eos>", "three", '{"answer":"3"}', "copied"),
        ]
        # Each line names its try, its sample and the seed that drew it, so that it can be drawn again
        assert [(line["retry_index"], line["sample_index"], line["seed"]) for line in lines] == \
            [(0, 0, 42), (0, 1, 43), (1, 1, 45)]
        assert [answer.copy_text for answer in answers] == ['{"answer":"1"}', '{"answer":"cut', '{"answer":"3"}']


class TestLengthCheck:
    """A copy request without room for its whole allowance raises before its call is sent."""

    def test_copy_without_room_for_its_allowance_raises(self, make_model, usage_log, trace_log):
        # The first answer is stated, so it needs no copy. The copy prompt of the second
        # (6 + 3 + 1 tokens) fits the context, but not with its 20-token allowance, so the run
        # stops instead of the copy being cut
        free_script = [('x </think> {"answer":"y"} <eos>', "stop"), ("x </think> ok <eos>", "stop")]
        model, llm = make_model(free_script, [], max_model_len=25, copy_max_tokens=20)

        with pytest.raises(ValueError, match=r"1 of 1 copy requests.*cannot run"):
            model.answer_batch(["a short prompt", "a short prompt"], [AnswerSchema, AnswerSchema])

        assert len(llm.chat_calls) == 1 and llm.generate_calls == []
        # The free step already ran, so its usage record is still written for the cost estimate
        assert [r["requests"] for r in _records(usage_log, "free")] == [2]
        copy_record = _records(usage_log, "copy")[0]
        assert (copy_record["requests"], copy_record["stated_answers"]) == (0, 1)
        # Both free outputs, reasoning included, still reach the trace log. The stated answer's
        # line says that it needed no copy and keeps its counts; the other has no copy
        first, second = _records(trace_log)
        assert (first["copy_status"], first["tokens"]["copy_input_tokens"]) == ("stated", 0)
        assert "</think>" in second["free_output"]
        assert (second["copy_status"], second["copy_text"], second["tokens"]) == ("not_run", None, None)


class TestUsageLog:
    def test_one_record_for_the_free_call_and_one_for_the_copy(self, make_model, usage_log):
        free_script = [("a </think> one <eos>", "stop"), ("b c d", "length")]
        model, _ = make_model(free_script, [('{"answer":"1"}', "stop"), ('{"answer":"2"}', "stop")])
        with model.log_tag("user_label"):
            model.answer_batch(["first", "second"], [AnswerSchema, AnswerSchema])

        free, copy = _records(usage_log, "free")[0], _records(usage_log, "copy")[0]
        assert (free["stage"], free["requests"]) == ("user_label", 2)
        assert free["output_lengths"] == [4, 3] and free["output_tokens"] == 7
        assert free["finish_reasons"] == {"stop": 1, "length": 1} and free["forced_closures"] == 1
        assert (copy["stage"], copy["requests"], copy["failed_copies"]) == ("user_label", 2, 0)
        assert copy["input_tokens"] == copy["cached_input_tokens"] + 2

    def test_an_output_that_ends_its_turn_inside_its_reasoning_is_closed_like_a_budget_cut(self, make_model,
                                                                                           usage_log):
        # The first output ends its turn before its budget, the second is cut by the budget.
        # Both are closed before the copy, and the usage record counts the early one apart
        free_script = [("still thinking <eos>", "stop"), ("cut by the budget", "length")]
        model, llm = make_model(free_script, [('{"answer":"1"}', "stop"), ('{"answer":"2"}', "stop")])

        answers = model.answer_batch(["first", "second"], [AnswerSchema, AnswerSchema])

        closure = llm._encode("</think>") + llm._encode("\n")
        assert llm.generate_calls[0]["prompts"] == [
            llm.free_prompt_ids(0, 0) + llm._encode("still thinking") + closure,
            llm.free_prompt_ids(0, 1) + llm._encode("cut by the budget") + closure,
        ]
        assert [(a.forced_closure, a.free_answer, a.status) for a in answers] == [(True, None, "copied")] * 2
        free = _records(usage_log, "free")[0]
        assert (free["forced_closures"], free["early_closures"]) == (2, 1)


class TestTraceLog:
    def test_without_a_trace_log_no_answer_points_to_a_line(self, make_model):
        model, _ = make_model([("x </think> stated <eos>", "stop")], [('{"other":"x"}', "stop")])

        [answer] = model.answer_batch(["question"], [AnswerSchema])

        assert answer.trace_id is None
        # The answer still keeps its copy's text, which the stop message of a council call shows
        assert (answer.status, answer.copy_text) == ("copy_failed", '{"other":"x"}')


class TestTokenCounts:
    def test_each_answer_counts_its_own_free_step_and_copy(self, make_model):
        # Council batches mix several systems, so each answer keeps its own counts. Two prompts
        # of different lengths go in separate chunks, so a count taken from the wrong prompt,
        # sample or chunk would show. Answer i belongs to prompt i // n. The two samples of a
        # prompt share its free request, so both repeat its input counts. The fake engine
        # reports no cached free tokens and all but one copy token as cached.
        free_script = [("a </think> one <eos>", "stop"), ("b c </think> two <eos>", "stop"),
                       ("d e f </think> three <eos>", "stop"), ("g </think> four <eos>", "stop")]
        copy_script = [('{"answer":"1"}', "stop"), ('{"answer": "2"}', "stop"),
                       ('{"answer":  "3"}', "stop"), ('{"answer":"4" }', "stop")]
        model, llm = make_model(free_script, copy_script, n=2)
        model.max_batch_size = 1

        answers = model.answer_batch(["short", "a much longer prompt"], [AnswerSchema, AnswerSchema])

        prompts = [len(llm.free_prompt_ids(call)) for call in (0, 1)]
        assert prompts[0] != prompts[1]

        def counts(prompt: int, free_output: int, copy_output: int) -> TokenCounts:
            # A copy request holds the free prompt, the free output without its end-of-turn token and a newline
            return TokenCounts(free_input_tokens=prompt, free_cached_input_tokens=0, free_output_tokens=free_output,
                               copy_input_tokens=prompt + free_output, copy_cached_input_tokens=prompt + free_output - 1,
                               copy_output_tokens=copy_output)

        assert [answer.free_answer for answer in answers] == ["one", "two", "three", "four"]
        assert [answer.response.answer for answer in answers] == ["1", "2", "3", "4"]  # type: ignore[union-attr]
        assert [answer.tokens for answer in answers] == [
            counts(prompts[0], 4, 1), counts(prompts[0], 5, 2), counts(prompts[1], 6, 2), counts(prompts[1], 4, 2)]


class TestSetup:
    def test_budget_and_seed_are_required(self):
        # vLLM's default budget is 16 tokens, and a run without a seed cannot be redrawn
        with pytest.raises(ValueError, match="max_tokens and seed"):
            ModelVLLM("fake/model", sampling_kwargs={"temperature": 0.6})


class _SleepingEngine(_FakeLLM):
    """A fake engine that records its engine settings and every sleep, wake-up, reload and shutdown, in order."""

    def __init__(self, engine_kwargs: dict):
        super().__init__(_plain_tokenizer(), 500, [], [])
        self.engine_kwargs = engine_kwargs
        self.events: list[tuple] = []
        self.llm_engine.engine_core = types.SimpleNamespace(shutdown=lambda: self.events.append(("shutdown",)))

    def sleep(self, level):
        self.events.append(("sleep", level))

    def wake_up(self, tags=None):
        self.events.append(("wake_up", tags))
        return True

    def collective_rpc(self, method, *args, **kwargs):
        self.events.append(("rpc", method))
        return []


class TestSleepLevels:
    """Engines kept between uses with vLLM's sleep mode, on fake engines."""

    @pytest.fixture
    def engines(self, monkeypatch) -> list[_SleepingEngine]:
        """Every engine that the adapter starts, in order. The registry of sleeping engines starts and ends empty."""
        started: list[_SleepingEngine] = []

        def start(**kwargs):
            started.append(_SleepingEngine(kwargs))
            return started[-1]

        monkeypatch.setattr(model_vllm, "LLM", start)
        # No GPU here: the shutdown path frees CUDA memory
        monkeypatch.setattr(model_vllm.torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(model_vllm.torch.cuda, "reset_peak_memory_stats", lambda: None)
        model_vllm._SLEEPING_ENGINES.clear()
        yield started
        model_vllm._SLEEPING_ENGINES.clear()

    @staticmethod
    def _model(sleep_level, *, max_tokens: int = 10, engine: dict | None = None,
               name: str = "fake/model") -> ModelVLLM:
        return ModelVLLM(name, sampling_kwargs={"max_tokens": max_tokens, "seed": 42},
                         model_kwargs=engine if engine is not None else {"tensor_parallel_size": 2},
                         sleep_level=sleep_level)

    def test_without_a_sleep_level_close_shuts_the_engine_down_and_init_starts_a_new_one(self, engines):
        model = self._model(None)
        model.init()
        model.close()
        model.init()
        assert len(engines) == 2
        assert engines[0].events == [("shutdown",)] and engines[1].events == []
        assert all("enable_sleep_mode" not in engine.engine_kwargs for engine in engines)

    def test_level_1_close_puts_the_engine_to_sleep_and_init_wakes_the_same_engine(self, engines):
        model = self._model(1)
        model.init()
        model.close()
        model.init()
        assert len(engines) == 1 and engines[0].engine_kwargs["enable_sleep_mode"] is True
        assert engines[0].events == [("sleep", 1), ("wake_up", None)]
        assert model.model is engines[0]

    def test_level_2_wakes_the_weights_reloads_them_and_then_wakes_the_rest(self, engines):
        # Level 2 discarded the weights, so they are read again before the KV cache and the graphs wake
        model = self._model(2)
        model.init()
        model.close()
        model.init()
        assert engines[0].events == [("sleep", 2), ("wake_up", ["weights"]), ("rpc", "reload_weights"),
                                     ("wake_up", None)]

    def test_instances_with_equal_model_settings_and_level_share_one_engine(self, engines):
        # A writer and a validator of one model differ only in their sampling, which the engine does not hold
        writer, validator = self._model(1, max_tokens=10), self._model(1, max_tokens=20)
        writer.init()
        validator.init()
        writer.close()
        assert engines[0].events == []  # the validator still uses the engine
        validator.close()
        assert engines[0].events == [("sleep", 1)]
        writer.init()
        assert len(engines) == 1 and writer.model is engines[0]
        assert engines[0].events == [("sleep", 1), ("wake_up", None)]

    def test_two_spellings_of_one_model_folder_share_one_engine(self, engines, tmp_path):
        # A council path from the machine file and a system path that a launcher built with a doubled slash
        folder = tmp_path / "models" / "m"
        folder.mkdir(parents=True)
        council = self._model(1, name=str(folder))
        system = self._model(1, name=f"{tmp_path}/models//m")
        council.init()
        council.close()
        system.init()
        assert len(engines) == 1 and system.model is engines[0]

    @pytest.mark.parametrize("other", [
        {"level": 2, "engine": None},
        {"level": 1, "engine": {"tensor_parallel_size": 1}},
    ], ids=["other-level", "other-engine-settings"])
    def test_a_different_level_or_engine_setting_gets_its_own_engine(self, engines, other):
        first, second = self._model(1), self._model(other["level"], engine=other["engine"])
        first.init()
        first.close()
        second.init()
        assert len(engines) == 2 and second.model is engines[1]

    def test_each_load_sleep_and_wake_up_is_in_the_usage_log(self, engines, usage_log):
        model = self._model(1)
        with model.log_tag("gt_satisfaction"):
            model.init()
            model.close()
            model.init()
        records = [record for record in _records(usage_log) if "event" in record]
        assert [record["event"] for record in records] == ["load", "sleep", "wake"]
        assert all(record["sleep_level"] == 1 and record["model"] == "fake/model"
                   and record["stage"] == "gt_satisfaction" for record in records)
        assert all(isinstance(record["elapsed_s"], float) for record in records)

    def test_an_unknown_sleep_level_is_refused(self):
        with pytest.raises(ValueError, match="sleep level"):
            self._model(3)

    def test_the_kept_engines_are_shut_down_when_the_process_ends(self, engines):
        sleeping, awake = self._model(1), self._model(2)
        sleeping.init()
        sleeping.close()
        awake.init()
        model_vllm.shutdown_sleeping_engines()
        assert [engine.events[-1] for engine in engines] == [("shutdown",), ("shutdown",)]
        assert model_vllm._SLEEPING_ENGINES == {}


class _BracketTokenizer:
    """Encodes "[THINK]" and "[/THINK]" as one token each, and every other character as its code point."""
    eos_token_id = None
    _SPECIAL = {"[THINK]": 1001, "[/THINK]": 1002}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._SPECIAL[text]] if text in self._SPECIAL else [ord(character) for character in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        names = {token_id: text for text, token_id in self._SPECIAL.items()}
        return "".join(names.get(token_id, chr(token_id)) for token_id in token_ids)


def test_a_model_with_its_own_marker_pair_reads_it_from_the_table(monkeypatch):
    """A model whose paired reasoning markers are not <think> and </think> needs only an entry in the table."""
    monkeypatch.setitem(model_vllm.MODEL_REASONING_MARKERS, "Bracket-Model", ("[THINK]", "[/THINK]"))
    assert read_reasoning_markers(_BracketTokenizer(), "/models/Bracket-Model") == ReasoningMarkers(
        open_id=1001, answer_header=(1002,), header_end=None, closure=(1002,))
    # A model without an entry keeps <think> and </think>, which this tokenizer splits into characters
    assert read_reasoning_markers(_BracketTokenizer(), "/models/Other-Model") is None


def _local_snapshot(repo_id: str) -> str:
    """Return the local folder of a cached Hugging Face model, or skip the test."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return huggingface_hub.snapshot_download(repo_id, local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip(f"{repo_id} is not in the local Hugging Face cache")


def _local_tokenizer(path: str):
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)


def _vllm_generation_config(path: str) -> dict:
    """Build the generation config as vLLM v0.32.0 does (vllm/transformers_utils/config.py:1212-1238).

    It reads generation_config.json, or builds the config from config.json when the
    file is missing, and returns the non-default values (ModelConfig.try_get_generation_config).
    """
    transformers = pytest.importorskip("transformers")
    try:
        config = transformers.GenerationConfig.from_pretrained(path)
    except OSError:
        config = transformers.GenerationConfig.from_model_config(transformers.AutoConfig.from_pretrained(path))
    return config.to_diff_dict()


@pytest.mark.model_files
class TestRealTokenizerFiles:
    """Reasoning markers and end-of-turn tokens read from real tokenizer files in the local Hugging Face cache, offline.

    Each test skips when its model's files are not in the cache.
    """

    def test_qwen35_markers_come_from_its_tokenizer(self, make_model):
        path = _local_snapshot("Qwen/Qwen3.5-9B")
        tokenizer = _local_tokenizer(path)
        think, end_think = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
        assert read_reasoning_markers(tokenizer, path) == ReasoningMarkers(
            open_id=think, answer_header=(end_think,), header_end=None, closure=(end_think,))

        # The template opens the reasoning in the prompt. The local folder has no
        # generation_config.json, so vLLM stops on the eos of config.json, <|endoftext|>, and
        # on the tokenizer's eos, <|im_end|>. Both answers are prose, so both go to the copy
        answer_text = "The user wants x.\n</think>\n\nThe answer is x."
        cut_text = "The user wants x, so I will count"
        model, llm = make_model([(answer_text + "<|endoftext|>", "stop"), (cut_text, "length")],
                                [('{"answer":"x"}', "stop"), ('{"answer":"x"}', "stop")],
                                tokenizer=tokenizer, folder="Qwen3.5-9B",
                                generation_config=_vllm_generation_config(path))
        answers = model.answer_batch(["first", "second"], [AnswerSchema, AnswerSchema])

        assert model.end_of_turn_ids == set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))

        newline = llm._encode("\n")
        assert llm.generate_calls[0]["prompts"] == [
            llm.free_prompt_ids(0, 0) + llm._encode(answer_text) + newline,
            llm.free_prompt_ids(0, 1) + llm._encode(cut_text) + [end_think] + newline,
        ]
        assert [(a.forced_closure, a.free_answer) for a in answers] == [(False, "The answer is x."), (True, None)]

    def test_end_of_turn_tokens_of_a_model_without_reasoning(self):
        # Qwen2.5 family, like three tested systems: eos_token_id is a list in generation_config.json
        path = _local_snapshot("Qwen/Qwen2.5-VL-7B-Instruct")
        tokenizer = _local_tokenizer(path)
        assert read_reasoning_markers(tokenizer, path) is None
        assert read_end_of_turn_ids(tokenizer, _vllm_generation_config(path)) == set(
            tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
