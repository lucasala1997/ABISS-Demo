#!/bin/bash
# Shared part of the benchmark launchers, which source this file. It needs PYTHON, MACHINE and
# RUN_DIR, and RESUME=1 to continue a run (see ../common.sh), and also
#
#   MODELS_DIR  the model folder of the machine file, for the paths of the tested systems
#
# With RESUME=1 a run whose result and tracking files all exist is skipped. Without it, a run
# refuses result files that already exist.
#
# The question files are those that the generation launchers write into their run folder,
# GENERATION_RUN_DIR, unless BIRD_QUESTIONS, SPIDER_QUESTIONS or QWEN_ONLY_QUESTIONS name
# others. QWEN_ONLY_QUESTIONS may list several files separated by spaces, which the benchmark
# merges before balancing. Set GENERATION_RUN_DIR unless these variables name every question
# file that the launcher reads: run_full_benchmark.sh reads BIRD_QUESTIONS and
# SPIDER_QUESTIONS, and run_qwen_only_benchmark.sh reads QWEN_ONLY_QUESTIONS. Nothing here
# checks GENERATION_RUN_DIR, so without it the run stops later, when it loads the questions.
#
# The arguments of a launcher go on to do_interaction.py, where they replace the values of
# the preset and of the machine file, for example --council_sleep_level 1.

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
: "${MODELS_DIR:?Set MODELS_DIR to the model folder of your machine file}"
GENERATED="${GENERATION_RUN_DIR:-}/questions"
BIRD_QUESTIONS="${BIRD_QUESTIONS:-${GENERATED}/bird_dev_three_models.json}"
SPIDER_QUESTIONS="${SPIDER_QUESTIONS:-${GENERATED}/spider_test_three_models.json}"
QWEN_ONLY_QUESTIONS="${QWEN_ONLY_QUESTIONS:-${GENERATED}/bird_dev_qwen_only.json}"
# The three-model council of the paper's runs
COUNCIL=(gpt-oss-120b Qwen3.5-122B-A10B-FP8 NVIDIA-Nemotron-3-Super-120B-A12B-FP8)

# finished RESULT_FILE...
# With RESUME=1, true when every result file and its council tracking file exist: an earlier
# launch finished the run, so the launcher skips it.
finished() {
    [ "${RESUME:-0}" = "1" ] || return 1
    local result
    for result in "$@"; do
        [ -e "${result}" ] && [ -e "${result%.json}_council_tracking.json" ] || return 1
    done
    echo "[$(date)] Every result and tracking file exists from an earlier launch, so the run is skipped: $*"
}

# run_benchmark NAME PRESET [ARGUMENTS...]
# Run do_interaction.py with configs/paper/PRESET.toml (see run_entry_point in ../common.sh).
# The result files go to ${RUN_DIR}/results, where the launchers name them.
run_benchmark() {
    local name="$1" preset="$2"
    shift 2
    mkdir -p "${RUN_DIR}/results"
    run_entry_point do_interaction.py "${name}" "${preset}" "$@"
}
