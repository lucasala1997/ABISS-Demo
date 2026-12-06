# The demo's copy of ABISS

This folder is a copy of ABISS, the code of the paper "ABISS: Evaluating Text-to-SQL Systems Through Agent Interaction".
The original code and data are at https://github.com/giosullutrone/ABISS-Evaluating-Text-to-SQL-Systems-Through-Agent-Interaction; this copy keeps its MIT License (`LICENSE`).

It is the ABISS code of 20 Nov 2026 (commit `dc6ab2f`) plus the demo's changes below, up to commit `1239276`, the code
that the demo's booth runs; the rest of the tree is unchanged, except `.gitignore`, which re-includes the tracked files
that its patterns would drop. The commit hashes are those of the development history,
which this repository does not hold: they name the changes, one line each.

## The demo's changes, in order

1. `22945c3` (2026-12-04): Engine entries and reasoning formats of the booth council's models (gemma-4-26B-A4B-it, Qwen3.6-35B-A3B-FP8, gpt-oss-20b), their sampling values in `configs/sampling_light.json` (taken from each model's `generation_config.json`), and `scripts/preflight_models.py`, a CPU check of a council before a run.
2. `6f5db1a` (2026-12-04): Engine entry and reasoning format of Inkling-2-Mini, tried in place of gpt-oss-20b.
3. `22f9646` (2026-12-04): `do_question_generation.py`: `--gpu_memory_utilization` no longer defaults to 0.9 for every engine, so that the per-model GPU shares of `--engine_overrides` apply, as in `do_interaction.py` (an engine without a share keeps 0.9).
4. `ea44582` (2026-12-04): The council's models are asked at once, one thread per model, when every model's engine stays loaded (`ABISS_PARALLEL_MODELS=1`; off by default).
5. `697301d` (2026-12-04): An `--engine_overrides` entry may pin a model's engine to some GPUs (`cuda_visible_devices`).
6. `db2d3a6` (2026-12-04): Validation stages 3 to 10 run at once on the same candidates, and their concurrent calls to one engine are merged into one batch (`ABISS_PARALLEL_STAGES=1`; off by default); then each stage is taken in the paper's order, on the candidates that the stages before it kept.
7. `78f8ed6` (2026-12-04): The merge window applies only while stages run at once; tests that replay the pipeline's candidates, also without question ids.
8. `f77ac57` (2026-12-04): Merge of the parallel-stages work into the booth line.
9. `422c6ba` (2026-12-04): The benchmark overlaps its phases (`ABISS_PARALLEL_BENCH=1`; off by default): each system classifies while it answers the first step, and a conversation's feedback is graded as soon as the conversation ends.
10. `8e67c84` (2026-12-04): Tests of the overlapped benchmark; the feedback graders stay loaded while it runs.
11. `dbd3bde` (2026-12-04): With stages at once, each stage's result is taken as soon as that stage and the stages before it have ended, so that decisions reach the demo stage by stage.
12. `169df8c` (2026-12-04): Engine entry and sampling values of NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, another candidate model.
13. `1239276` (2026-12-05): The gpt-oss-20b entries again (as in the first change): the council of the booth's runs is Gemma 4, Qwen3.6 and gpt-oss-20b.

## What they change and what they do not

- **No prompt and no decision rule changed.** No prompt text changed (in `db_datasets/sql_schema_prompts.py` only the
  SQLite connection may now be used from several threads). In `validators/` the stages only declare whether
  their verdict on a candidate depends on that candidate alone (`independent_questions`), and call their models through
  `models.parallel.map_models`; vote counting, thresholds and the order of the stages are the original ones. The
  simulated user, the feedback grading and the benchmark's protocol are unchanged too.
- **Off by default.** The three switches `ABISS_PARALLEL_MODELS`, `ABISS_PARALLEL_STAGES` and `ABISS_PARALLEL_BENCH` are
  unset by default, and then every model and every stage runs in turn as in the original code. The one default that
  changed is `--gpu_memory_utilization` of `do_question_generation.py`: no run-wide value (it was 0.9), so each engine
  takes its share from `--engine_overrides` or its own setting, which is 0.9.
- **When the switches are on,** each request keeps its prompt, its sampling values and its seed, and the stages'
  results are restricted to the candidates that the earlier stages kept, as the sequential order would give them.
  The GPUs then see other batches, and batched GPU kernels are not bit-for-bit reproducible across batch compositions,
  so sampled answers can differ from a sequential run, as they do whenever the batching changes. In the demo's
  measurements, the outcomes of the parallel configurations stayed within the run-to-run variation of the sequential
  one.
- **Other models.** The new entries in `utils/model_configs.py` and `configs/sampling_light.json` are for the booth's
  smaller council (Gemma 4 26B-A4B, Qwen3.6-35B-A3B and gpt-oss-20b) and for two candidates that were tried
  (Inkling 2 Mini, Nemotron 3.5 Lightning). The paper's models keep their entries and `configs/sampling.json`. A council
  of other models takes other decisions: the booth's uploads are judged by the smaller council, not by the paper's.
