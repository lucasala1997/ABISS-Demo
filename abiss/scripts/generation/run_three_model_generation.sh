#!/bin/bash
# Main generation of ABISS-BIRD and ABISS-Spider with the three-model council
# (gpt-oss-120b, Qwen3.5-122B-A10B-FP8, NVIDIA-Nemotron-3-Super-120B-A12B-FP8).
# Each model writes one sample per recipe (subcategory, style, difficulty, database):
# 1,716 prompts per model and dataset. The same three models validate the candidates.
# The protocol is in configs/paper/generation_bird.toml and generation_spider.toml.
#
# Usage. Set CUDA_VISIBLE_DEVICES to the GPUs of this launch, then run:
#   PYTHON=<python> MACHINE=<machine file> RUN_DIR=<run folder> bash scripts/generation/run_three_model_generation.sh
# To continue a launch that stopped, run it again with RESUME=1 and the same RUN_DIR.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

run_generation bird_dev_three_models generation_bird "$@" || exit 1
run_generation spider_test_three_models generation_spider "$@" || exit 1
echo "Three-model generation finished. Questions are in ${RUN_DIR}/questions."
