#!/bin/bash
# The resident ABISS worker of the demo (gateway --resident): see worker.py beside it.
#
# The gateway uploads this file to abiss-live/worker/worker.sh on the pod; a job's run.sh and bench.sh call it.
#
#   worker.sh start     the worker, detached in its own session (its group holds the vLLM engines), under a hard cap of
#                       ABISS_WORKER_MAX_S (default 12 h); idempotent: a running worker is reused. Stops the resident
#                       council server first (it holds the GPUs). Returns at once: the worker loads the three models
#                       (state.json "warming", about 17 min), then takes the requests.
#   worker.sh stop      SIGTERM to the worker's group, SIGKILL after ABISS_WORKER_STOP_GRACE_S (default 30 s)
#   worker.sh running   exit 0 while the worker's group is alive
#   worker.sh status    one line: warming / ready / busy <job> / stopped
#
# Files in abiss-live/worker: run/pid (the group's leader, as Pod.stop and Pod.running read <cwd>/run/pid), state.json,
# heartbeat, requests/, done/, cancel/, logs/worker.log (worker.py's docstring).
#
# One compound command, read before it runs: the gateway may replace this file while a job's run.sh runs it.
{
set -uo pipefail
ABISS_HOME="${ABISS_HOME:-$HOME/abiss-live}"
WORKER="$ABISS_HOME/worker"
PID_FILE="$WORKER/run/pid"
MAX_S="${ABISS_WORKER_MAX_S:-43200}"
STOP_GRACE_S="${ABISS_WORKER_STOP_GRACE_S:-30}"
PYTHON="${ABISS_WORKER_PYTHON:-$ABISS_HOME/.venv/bin/python}"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) worker.sh: $*"; }

group_alive() {
    local pgid
    pgid="$(cat "$PID_FILE" 2> /dev/null)" || return 1
    case "$pgid" in ''|*[!0-9]*) return 1 ;; esac
    if [ -d /proc/self ]; then
        local stat rest state pgrp
        for stat in /proc/[0-9]*/stat; do
            read -r rest < "$stat" 2> /dev/null || continue
            rest="${rest##*) }"
            state="${rest%% *}"
            rest="${rest#* }"
            rest="${rest#* }"
            pgrp="${rest%% *}"
            if [ "$pgrp" = "$pgid" ] && [ "$state" != Z ]; then return 0; fi
        done
        return 1
    fi
    ps -A -o pgid=,stat= | awk -v g="$pgid" '$1 == g && $2 !~ /^Z/ { found = 1 } END { exit !found }'
}

stop_worker() {
    local pgid i
    pgid="$(cat "$PID_FILE" 2> /dev/null)" || return 0
    if [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2> /dev/null; then
        log "stopping the worker (group $pgid)"
        for ((i = 0; i < STOP_GRACE_S * 10; i++)); do
            group_alive || break
            sleep 0.1
        done
        kill -KILL -- "-$pgid" 2> /dev/null || true
    fi
    rm -f "$PID_FILE" "$WORKER/state.json"
}

start_worker() {
    mkdir -p "$WORKER/run" "$WORKER/logs" "$WORKER/requests" "$WORKER/done" "$WORKER/cancel"
    if group_alive; then
        return 0
    fi
    rm -f "$PID_FILE" "$WORKER/state.json"
    # The council server of the live mode holds the GPUs: stop it first
    if [ -f "$ABISS_HOME/server/run/pid" ] && [ -f "$ABISS_HOME/server/serve.sh" ]; then
        log "stopping the resident council server: the worker loads the three models"
        bash "$ABISS_HOME/server/serve.sh" stop
    fi
    log "starting the worker"
    (
        # shellcheck disable=SC1091
        [ -f "$ABISS_HOME/env.sh" ] && source "$ABISS_HOME/env.sh"
        cd "$WORKER" || exit 1
        if command -v setsid > /dev/null 2>&1; then
            exec setsid timeout -k 60 "$MAX_S" "$PYTHON" "$WORKER/worker.py" >> "$WORKER/logs/worker.log" 2>&1 < /dev/null
        fi
        exec python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
            "$PYTHON" "$WORKER/worker.py" >> "$WORKER/logs/worker.log" 2>&1 < /dev/null
    ) &
    echo "$!" > "$PID_FILE"
}

case "${1:-}" in
    start) start_worker ;;
    stop) stop_worker ;;
    running) group_alive ;;
    status)
        if group_alive; then
            state="$(cat "$WORKER/state.json" 2> /dev/null || echo '{}')"
            echo "running $state"
        else
            echo "stopped"
        fi ;;
    *) echo "usage: worker.sh start|stop|running|status" >&2; exit 2 ;;
esac
exit $?
}
