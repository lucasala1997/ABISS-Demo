#!/bin/bash
# Experiment: ABISS generation (--council_backend openai_compatible) against the resident server of serve.sh.
# Adapted from notes/runs/exp-resident-qwen35/exp.sh: the server is already up (`serve.sh start gpt-oss-120b`) and stays
# up after the generation. Not a gateway job. The databases are those of protocol.toml (db_ids), given again as
# --db_ids; the checkpoints of the call go to one folder, run/intermediate/ (ABISS has one folder per call).
# usage: exp.sh <model> <deadline_epoch> <db_id> [<db_id> ...]
set -uo pipefail
ABISS_HOME="$HOME/abiss-live"
SERVER="$ABISS_HOME/server"
JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$JOB/run"
PORT=8011
MODEL="$1"
DEADLINE_EPOCH="$2"
shift 2
DBS=("$@")
mkdir -p "$RUN/logs" "$RUN/questions" "$RUN/intermediate"
TL="$RUN/timeline.txt"
mark() { echo "$1 $(date -u +%FT%T.%3NZ) $(date +%s.%N)" >> "$TL"; }
used() { local tmp="$SERVER/last_used.$$.$RANDOM"; date +%s > "$tmp" && mv -f "$tmp" "$SERVER/last_used"; }
trap 'used; mark "exit"' EXIT
trap 'exit 143' TERM INT HUP
# keep the watchdog away while the run lasts (as the gateway's run.sh does)
( while :; do used; sleep 60; done ) > /dev/null 2>&1 &
HB=$!
trap 'kill $HB 2>/dev/null; used; mark "exit"' EXIT
source "$ABISS_HOME/env.sh"
export ABISS_USAGE_LOG="$RUN/usage.jsonl"
export ABISS_TRACE_LOG="$RUN/traces.jsonl"
mark wait_server
until curl -sf "http://127.0.0.1:$PORT/v1/models" > "$RUN/models.json" 2>/dev/null; do
    if ! bash "$SERVER/serve.sh" running "$MODEL"; then mark server_not_running; exit 1; fi
    if [ "$(date +%s)" -ge "$DEADLINE_EPOCH" ]; then mark deadline_before_ready; exit 1; fi
    sleep 5
done
mark server_ready
git -C "$ABISS_HOME/ABISS-dev" rev-parse HEAD > "$RUN/abiss_commit.txt" 2> /dev/null || true
cd "$ABISS_HOME/ABISS-dev"
left=$(( DEADLINE_EPOCH - $(date +%s) ))
mark generation_start
timeout --signal=TERM --kill-after=30 "$left" "$ABISS_HOME/.venv/bin/python" do_question_generation.py \
    --config "$JOB/protocol.toml" \
    --machine "$JOB/machine.toml" \
    --db_ids "${DBS[@]}" \
    --intermediate_results_folder "$RUN/intermediate/" \
    --output_path "$RUN/questions/questions.json" \
    --council_backend openai_compatible --api_base_url "http://127.0.0.1:$PORT/v1" \
    > "$RUN/logs/generation.log" 2>&1
rc=$?
mark "generation_end_rc=$rc"
exit $rc
