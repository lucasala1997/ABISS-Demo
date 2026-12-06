#!/bin/bash
# Shared part of the generation launchers, which source this file. It needs PYTHON, MACHINE and
# RUN_DIR, and RESUME=1 to continue a run (see ../common.sh). The arguments of a launcher go on
# to do_question_generation.py, where they replace the values of the preset and of the machine
# file, for example --sleep_level 1.

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# run_generation NAME PRESET [ARGUMENTS...]
# Run do_question_generation.py with configs/paper/PRESET.toml. The questions go to
# ${RUN_DIR}/questions/NAME.json, with the council tracking next to them. A run that stopped on
# an over-long prompt continues with RESUME=1 after MAX_MODEL_LEN in utils/model_configs.py is
# raised. In a git checkout, that resume warns that the code changed.
run_generation() {
    local name="$1" preset="$2"
    shift 2
    mkdir -p "${RUN_DIR}/questions"
    run_entry_point do_question_generation.py "${name}" "${preset}" \
        --output_path "${RUN_DIR}/questions/${name}.json" "$@"
}
