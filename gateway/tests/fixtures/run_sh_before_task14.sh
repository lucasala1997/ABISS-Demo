#!/bin/bash
# ABISS demo job 20261121-101010-toy: generation on the uploaded database toy
set -euo pipefail
ABISS_HOME="$HOME/abiss-live"
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$JOB/run"
mkdir -p "$RUN/logs" "$RUN/questions" "$RUN/intermediate/toy"

status() { printf '{"phase": "%s", "exit_code": %s}\n' "$1" "$2" > "$JOB/status.json"; }
on_exit() {
    code=$?
    if [ "$code" -eq 0 ]; then status finished 0; else status failed "$code"; fi
}
# A signal is a failure: in the EXIT trap after SIGTERM, $? is that of the last command that succeeded
on_signal() {
    trap - EXIT
    status failed "$((128 + $1))"
    exit "$((128 + $1))"
}
trap on_exit EXIT
trap 'on_signal 1' HUP
trap 'on_signal 2' INT
trap 'on_signal 15' TERM
status started null

source "$ABISS_HOME/env.sh"
export ABISS_USAGE_LOG="$RUN/usage.jsonl"
export ABISS_TRACE_LOG="$RUN/traces.jsonl"

cd "$ABISS_HOME/ABISS-dev"
"$ABISS_HOME/.venv/bin/python" do_question_generation.py \
    --config "$JOB/protocol.toml" \
    --machine "$JOB/machine.toml" \
    --db_ids toy \
    --intermediate_results_folder "$RUN/intermediate/toy/" \
    --output_path "$RUN/questions/questions.json" \
    > "$RUN/logs/generation.log" 2>&1
