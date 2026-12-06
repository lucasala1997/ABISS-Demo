#!/bin/bash
# Qwen-only benchmark: GPT-OSS, Qwen3.5 and Nemotron as tested systems on the Qwen-only BIRD
# set, in all four category-use modes, with the protocol of configs/paper/benchmark_bird.toml.
# USER_COUNCIL chooses the simulated user:
#
#   qwen   (default) Qwen3.5 alone simulates the user, and the three-model council grades the
#          feedback. The benchmark counts every council member in every step, so Qwen3.5 also
#          labels and answers its own system's conversations, and its labels and grades there
#          carry the is_tested_system flag.
#   three  the three-model council simulates the user, as in the main benchmark. Against the
#          main benchmark this changes the data; against the qwen user it changes the user.
#
# The set is balanced by subcategory, with the two meanings of each ambiguous question drawn
# as one pair, and then capped, so that it has the size of the three-model BIRD set. Set
# QWEN_ONLY_CAP to the number of questions per subcategory of that set, an even number; its
# benchmark run prints it as "N per group" in the line that starts with "Balanced". Balancing
# lowers every subcategory to the smallest one, so a subcategory that falls short of the cap
# shrinks the whole set.
#
# Usage. Set CUDA_VISIBLE_DEVICES to the GPUs of this launch, then run:
#   PYTHON=<python> MACHINE=<machine file> MODELS_DIR=<model folder> RUN_DIR=<run folder> \
#       GENERATION_RUN_DIR=<generation run folder> QWEN_ONLY_CAP=<n> bash scripts/benchmark/run_qwen_only_benchmark.sh
# To continue a launch that stopped, run it again with RESUME=1 and the same RUN_DIR.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${QWEN_ONLY_CAP:?Set QWEN_ONLY_CAP to the questions per subcategory of the three-model BIRD set}"

COUNCIL_PATHS=()
for MODEL in "${COUNCIL[@]}"; do
    COUNCIL_PATHS+=("${MODELS_DIR}/${MODEL}")
done
case "${USER_COUNCIL:=qwen}" in
    qwen) NAME=qwen_only_bird_dev
          USER_ARGS=(--model_names "${MODELS_DIR}/Qwen3.5-122B-A10B-FP8" --feedback_models "${COUNCIL_PATHS[@]}") ;;
    three) NAME=qwen_only_data_council_user_bird_dev
           USER_ARGS=() ;;
    *) echo "USER_COUNCIL must be qwen or three, not ${USER_COUNCIL}" >&2; exit 1 ;;
esac

OUTPUT_PATHS=()
for MODEL in "${COUNCIL[@]}"; do
    OUTPUT_PATHS+=("${RUN_DIR}/results/${NAME}_sys_${MODEL}.json")
done
# One or more question files, listed in QWEN_ONLY_QUESTIONS
read -ra QUESTION_FILES <<< "${QWEN_ONLY_QUESTIONS}"
finished "${OUTPUT_PATHS[@]}" && exit 0
run_benchmark "${NAME}" benchmark_bird \
    --question_path "${QUESTION_FILES[@]}" \
    --balance_cap "${QWEN_ONLY_CAP}" \
    --system_models "${COUNCIL_PATHS[@]}" \
    --output_paths "${OUTPUT_PATHS[@]}" \
    ${USER_ARGS[@]+"${USER_ARGS[@]}"} "$@" || exit 1
echo "Qwen-only benchmark (${USER_COUNCIL} user) finished. Results are in ${RUN_DIR}/results."
