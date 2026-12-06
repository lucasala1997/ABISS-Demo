#!/bin/bash
# Full benchmark: the nine tested systems on BIRD and Spider, with the three-model council as
# simulated user and as feedback graders. The protocol is in configs/paper/benchmark_bird.toml
# and benchmark_spider.toml. One launch runs one group of systems on BIRD, then on Spider:
#
#   big    gpt-oss-120b, Qwen3.5-122B-A10B-FP8, NVIDIA-Nemotron-3-Super-120B-A12B-FP8
#   small  Qwen2.5-32B-Instruct, Qwen2.5-Coder-32B-Instruct, gemma-3-27b-it,
#          Mistral-Small-3.2-24B-Instruct-2506, Qwen2.5-7B-Instruct
#   ninth  Qwen3.8-Flash-Next-FP8, the held-out model, which runs alone because it needs
#          more GPU memory (about 180 GB in FP8)
#
# CONDITION chooses the condition:
#
#   main    (default) up to three clarification questions, in all four category-use modes
#   floor   no clarification question: each system answers at once, in all four modes
#   oracle  one completed clarification turn whose answer is the meaning's hidden knowledge,
#           then the final turn, in Ground Truth mode; no simulated user is called. It
#           measures each system's SQL once it knows the intended meaning. Run it on the
#           question files of the main run, so that the balancing draws the same set.
#
# Usage. Set CUDA_VISIBLE_DEVICES to the GPUs of this launch, then run:
#   PYTHON=<python> MACHINE=<machine file> MODELS_DIR=<model folder> RUN_DIR=<run folder> \
#       GENERATION_RUN_DIR=<generation run folder> bash scripts/benchmark/run_full_benchmark.sh big
# To continue a launch that stopped, run it again with RESUME=1 and the same RUN_DIR.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

GROUP="${1:-}"
case "${GROUP}" in
    big) SYSTEMS=(gpt-oss-120b Qwen3.5-122B-A10B-FP8 NVIDIA-Nemotron-3-Super-120B-A12B-FP8) ;;
    small) SYSTEMS=(Qwen2.5-32B-Instruct Qwen2.5-Coder-32B-Instruct gemma-3-27b-it
                    Mistral-Small-3.2-24B-Instruct-2506 Qwen2.5-7B-Instruct) ;;
    ninth) SYSTEMS=(Qwen3.8-Flash-Next-FP8) ;;
    *) echo "Usage: $0 big|small|ninth [ARGUMENTS FOR do_interaction.py...]" >&2; exit 1 ;;
esac
shift

case "${CONDITION:=main}" in
    main) CONDITION_ARGS=() ;;
    floor) CONDITION_ARGS=(--max_steps 0) ;;
    oracle) CONDITION_ARGS=(--oracle_knowledge --max_steps 1 --category_uses ground_truth) ;;
    *) echo "CONDITION must be main, floor or oracle, not ${CONDITION}" >&2; exit 1 ;;
esac
# The files of the main condition keep the names of the paper's runs
SUFFIX="$([ "${CONDITION}" = "main" ] || echo "_${CONDITION}")"

for DB_NAME in bird_dev spider_test; do
    if [ "${DB_NAME}" = "bird_dev" ]; then
        PRESET=benchmark_bird
        QUESTIONS="${BIRD_QUESTIONS}"
    else
        PRESET=benchmark_spider
        QUESTIONS="${SPIDER_QUESTIONS}"
    fi
    SYSTEM_PATHS=()
    OUTPUT_PATHS=()
    for MODEL in "${SYSTEMS[@]}"; do
        SYSTEM_PATHS+=("${MODELS_DIR}/${MODEL}")
        OUTPUT_PATHS+=("${RUN_DIR}/results/${DB_NAME}${SUFFIX}_sys_${MODEL}.json")
    done
    finished "${OUTPUT_PATHS[@]}" && continue
    run_benchmark "${DB_NAME}_${GROUP}${SUFFIX}" "${PRESET}" \
        --question_path "${QUESTIONS}" \
        --system_models "${SYSTEM_PATHS[@]}" \
        --output_paths "${OUTPUT_PATHS[@]}" \
        ${CONDITION_ARGS[@]+"${CONDITION_ARGS[@]}"} "$@" || exit 1
done
echo "Benchmark (${CONDITION}) of the ${GROUP} systems finished. Results are in ${RUN_DIR}/results."
