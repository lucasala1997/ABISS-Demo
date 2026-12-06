#!/bin/bash
# Shared part of the launchers in scripts/generation/ and scripts/benchmark/, which source it
# through their own common.sh. Set in the environment:
#
#   PYTHON    the Python of the pinned environment
#   MACHINE   your machine file, with the model folder and the database roots
#             (copy configs/machine.example.toml and replace every __SET_ME__)
#   RUN_DIR   the folder of this run: intermediate/, logs/, usage/ and traces/, and the outputs
#   RESUME=1  continue a run that stopped, from its last checkpoint. Without it, a run
#             refuses an intermediate folder that already holds a run.

set -u -o pipefail
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${PYTHON:?Set PYTHON to the Python of the pinned environment}"
: "${MACHINE:?Set MACHINE to your machine file (see configs/machine.example.toml)}"
: "${RUN_DIR:?Set RUN_DIR to the folder of this run}"

# vLLM environment of the paper's runs (docs/REPRODUCIBILITY.md explains each variable):
# both pipelines run the same FP8 kernels, without DeepGEMM; the allocator setting reduces
# memory fragmentation; the timeout gives a long batch time to finish.
export PYTORCH_ALLOC_CONF=expandable_segments:True
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0

# run_entry_point SCRIPT NAME PRESET [ARGUMENTS...]
# Run SCRIPT (do_question_generation.py or do_interaction.py) with configs/paper/PRESET.toml
# and the machine file. Its checkpoints go to ${RUN_DIR}/intermediate/NAME, its usage and trace
# logs to ${RUN_DIR}/usage/NAME.jsonl and ${RUN_DIR}/traces/NAME.jsonl, and its output is
# appended to ${RUN_DIR}/logs/NAME.log. The arguments go on to SCRIPT.
run_entry_point() {
    local script="$1" name="$2" preset="$3"
    shift 3
    local resume=()
    if [ "${RESUME:-0}" = "1" ]; then
        resume=(--resume)
    fi
    mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/usage" "${RUN_DIR}/traces"
    # Token and time records of every model call
    export ABISS_USAGE_LOG="${RUN_DIR}/usage/${name}.jsonl"
    # The whole free output, reasoning included, and the copy of every answer of every model
    # call, one JSON line each, which the records point to by trace id. It may reach
    # gigabytes for a full run.
    export ABISS_TRACE_LOG="${RUN_DIR}/traces/${name}.jsonl"

    echo "[$(date)] ${name}: started"
    "${PYTHON}" "${CODE_DIR}/${script}" \
        --config "${CODE_DIR}/configs/paper/${preset}.toml" \
        --machine "${MACHINE}" \
        --intermediate_results_folder "${RUN_DIR}/intermediate/${name}" \
        ${resume[@]+"${resume[@]}"} "$@" 2>&1 | tee -a "${RUN_DIR}/logs/${name}.log"
    local exit_code=${PIPESTATUS[0]}
    if [ "${exit_code}" -ne 0 ]; then
        echo "${name}: stopped with exit code ${exit_code}. Read ${RUN_DIR}/logs/${name}.log, then continue with RESUME=1." >&2
        return 1
    fi
    echo "[$(date)] ${name}: finished"
}
