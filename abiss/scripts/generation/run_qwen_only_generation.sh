#!/bin/bash
# Qwen-only generation of ABISS-BIRD, for the comparison with the three-model council:
# Qwen3.5-122B-A10B-FP8 alone writes the candidates and alone validates them. It writes
# three samples per recipe, so that it gets as many candidates as the three models
# together get with one sample each: 5,148 candidates.
# With one model, the writer is the only voter, so its votes count (counted_votes in
# validators/validator.py): Qwen3.5 judges its own questions, and Stage 6 accepts Qwen3.5
# reaching its own reference. The main run, with three models, leaves the writer's vote out.
# The protocol is in configs/paper/generation_bird_qwen_only.toml.
#
# Usage. Set CUDA_VISIBLE_DEVICES to the GPUs of this launch, then run:
#   PYTHON=<python> MACHINE=<machine file> RUN_DIR=<run folder> bash scripts/generation/run_qwen_only_generation.sh
# To continue a launch that stopped, run it again with RESUME=1 and the same RUN_DIR.
#
# If a subcategory ends below the target size, the size per subcategory of
# the three-model BIRD set, the benchmark's balancing lowers every subcategory to it, so the
# whole Qwen-only set shrinks. Do not pass --limit_categories: it would shrink the competitor
# set of Stage 9.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

run_generation bird_dev_qwen_only generation_bird_qwen_only "$@" || exit 1
echo "Qwen-only generation finished. Questions are in ${RUN_DIR}/questions."
