#!/bin/bash
# Resident council server of the ABISS demo (live mode, gateway --council-server).
#
# The gateway uploads this file to abiss-live/server/serve.sh on the pod; a job's run.sh calls it.
#
#   serve.sh start <model>    a `vllm serve` of abiss-live/models/<model>, detached in its own session, bound to
#                             127.0.0.1 only; idempotent: up with the same model -> reused, up with another one ->
#                             stopped first. Starts the watchdog. Returns at once: the caller waits for /v1/models.
#   serve.sh stop             stops the watchdog and the server (SIGTERM to each group, SIGKILL after 30 s)
#   serve.sh running [model]  exit 0 while the server's group is alive (and serves that model)
#   serve.sh status           one line: running <model> on <port>, idle <s> s / stopped
#
# Files in abiss-live/server: run/pid (leader of the server's group, as Pod.stop and Pod.running read <cwd>/run/pid),
# watchdog.pid, model, port, started (epoch s), last_used (epoch s, written by the jobs' run.sh), logs/.
#
# Watchdog (on the pod: it needs neither the gateway nor the bridge): every ABISS_SERVER_POLL_S it stops the server
# when last_used is older than ABISS_SERVER_IDLE_S (default 900 s: other people need the GPUs) or the server is older
# than ABISS_SERVER_MAX_S (default 36000 s = 10 h); it ends when the server's group is gone.
#
# The whole script is one compound command, read before it runs: the gateway may replace this file while a watchdog
# runs it, and bash would otherwise read the new bytes at its old offset.
{
set -uo pipefail
ABISS_HOME="${ABISS_HOME:-$HOME/abiss-live}"
SERVER="$ABISS_HOME/server"
PORT="${ABISS_SERVER_PORT:-8011}"
IDLE_S="${ABISS_SERVER_IDLE_S:-900}"
MAX_S="${ABISS_SERVER_MAX_S:-36000}"
# The hard cap of the server's own lifetime (timeout around vllm serve), whatever happens to the watchdog
HARD_S="${ABISS_SERVER_HARD_S:-$MAX_S}"
POLL_S="${ABISS_SERVER_POLL_S:-15}"
STOP_GRACE_S="${ABISS_SERVER_STOP_GRACE_S:-30}"
PID_FILE="$SERVER/run/pid"
WATCH_FILE="$SERVER/watchdog.pid"
SELF="$SERVER/serve.sh"
PROC="${ABISS_SERVER_PROC:-/proc}"  # the tests point it at a fake /proc

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) serve.sh: $*"; }

# An epoch in a file, through a temp file and mv: a reader never sees it empty or half written
write_epoch() {  # <file>
    local tmp="$1.$$.$RANDOM"
    date +%s > "$tmp" && mv -f "$tmp" "$1"
}

# Every group started here, appended: a handle on the GPUs that survives whatever happens to the pid files
record_pgid() {  # <what> <pgid>
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $1 pgid $2" >> "$SERVER/logs/pgids.log"
}

# Whether kill -0 still reaches the group (also when only zombies are left in it)
group_answers() {  # <pid file>
    local pgid
    pgid="$(cat "$1" 2> /dev/null)" || return 1
    case "$pgid" in ''|*[!0-9]*) return 1 ;; esac
    kill -0 -- "-$pgid" 2> /dev/null
}

# The vLLM flags of each model: the recipe measured on the pod for gpt-oss-120b (notes/runs/exp-resident-0550/exp.sh),
# and MODEL_ENGINE_SETTINGS of ABISS utils/model_configs.py translated to `vllm serve` flags for the two others
model_flags() {
    case "$1" in
        gpt-oss-120b)
            FLAGS=(--enable-expert-parallel --max-num-seqs 1024) ;;
        Qwen3.5-122B-A10B-FP8)
            FLAGS=(--enable-expert-parallel --limit-mm-per-prompt '{"image": 0, "video": 0}'
                   --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}') ;;
        NVIDIA-Nemotron-3-Super-120B-A12B-FP8)
            FLAGS=(--enable-expert-parallel --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float32
                   --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}') ;;
        *) return 1 ;;
    esac
}

# A new session (so a new process group) for the command, which keeps its pid: setsid where it exists (the pod),
# else Python's os.setsid (macOS, the tests)
detach() {
    if command -v setsid > /dev/null 2>&1; then
        exec setsid "$@"
    fi
    exec python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}

# Whether the group has a member that is not a zombie (a zombie that nobody reaps still answers kill -0); as
# pod._group_alive: /proc where it exists (the pod), else ps (macOS)
group_alive() {  # <pid file>
    local pgid stat rest state pgrp
    pgid="$(cat "$1" 2> /dev/null)" || return 1
    case "$pgid" in ''|*[!0-9]*) return 1 ;; esac
    kill -0 -- "-$pgid" 2> /dev/null || return 1
    if [ -d "$PROC/self" ]; then
        for stat in "$PROC"/[0-9]*/stat; do
            read -r rest < "$stat" 2> /dev/null || continue
            # after "pid (comm) ": state ppid pgrp ...; parameter expansion only (no here-string, no temp file)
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

stop_group() {  # <pid file>
    local pgid i
    pgid="$(cat "$1" 2> /dev/null)" || return 0
    if [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2> /dev/null; then
        for ((i = 0; i < STOP_GRACE_S * 10; i++)); do
            group_alive "$1" || break
            sleep 0.1
        done
        kill -KILL -- "-$pgid" 2> /dev/null || true
    fi
    rm -f "$1"
}

stop_server() {
    if group_alive "$PID_FILE"; then log "stopping the server of $(cat "$SERVER/model" 2> /dev/null): $1"; fi
    # the model file goes first: a start in the meantime must not reuse a server that is stopping
    rm -f "$SERVER/model"
    stop_group "$PID_FILE"
    rm -f "$SERVER/port" "$SERVER/started"
}

file_epoch() {  # <file> <fallback>
    local v
    v="$(cat "$1" 2> /dev/null)" || v=""
    case "$v" in ''|*[!0-9]*) echo "$2" ;; *) echo "$v" ;; esac
}

watch() {
    local now started last last_good=""
    while sleep "$POLL_S"; do
        if ! group_alive "$PID_FILE"; then
            if group_answers "$PID_FILE"; then
                # no live member by the scan, yet kill -0 reaches the group: zombies, or a scan that is wrong on
                # this kernel. Keep run/pid and keep watching: the idle and age limits still stop it
                if [ -z "${warned:-}" ]; then
                    log "the server's group answers kill -0 but the scan finds no live member: run/pid is kept"
                    warned=1
                fi
            else
                log "the server's group is gone: the watchdog ends"
                rm -f "$PID_FILE" "$SERVER/model" "$SERVER/port" "$SERVER/started" "$WATCH_FILE"
                exit 0
            fi
        fi
        now="$(date +%s)"
        started="$(file_epoch "$SERVER/started" "$now")"
        # empty, missing or unreadable (a writer in the middle of a job's write): the last value read, never now for
        # ever (a last_used that stays missing would keep the server up to its maximum age); the start time before any
        last="$(file_epoch "$SERVER/last_used" "${last_good:-$started}")"
        last_good="$last"
        if [ $((now - last)) -ge "$IDLE_S" ]; then
            stop_server "no job for $((now - last)) s (idle limit $IDLE_S s)"
        elif [ $((now - started)) -ge "$MAX_S" ]; then
            stop_server "up for $((now - started)) s (maximum $MAX_S s)"
        else
            continue
        fi
        rm -f "$WATCH_FILE"
        exit 0
    done
}

start_watchdog() {
    if group_alive "$WATCH_FILE"; then return 0; fi
    (detach bash "$SELF" _watch) >> "$SERVER/logs/watchdog.log" 2>&1 < /dev/null &
    echo "$!" > "$WATCH_FILE"
    record_pgid watchdog "$!"
}

cmd_stop() {
    stop_group "$WATCH_FILE"
    stop_server "${1:-stop requested}"
}

# The models whose `vllm serve` recipe was run on the pod (jobs.LIVE_MODELS: notes/runs/exp-resident-0550, -qwen35,
# -nemotron); any other would need ABISS_SERVER_UNMEASURED_MODELS=1
MEASURED_MODELS=" gpt-oss-120b Qwen3.5-122B-A10B-FP8 NVIDIA-Nemotron-3-Super-120B-A12B-FP8 "

cmd_start() {
    local model="$1" current
    if ! model_flags "$model"; then
        echo "serve.sh: unknown model $model" >&2
        return 2
    fi
    if [[ "$MEASURED_MODELS" != *" $model "* ]] && [ "${ABISS_SERVER_UNMEASURED_MODELS:-}" != 1 ]; then
        echo "serve.sh: the vllm serve flags of $model were not measured on the pod; set ABISS_SERVER_UNMEASURED_MODELS=1 to try them" >&2
        return 2
    fi
    mkdir -p "$SERVER/run" "$SERVER/logs"
    write_epoch "$SERVER/last_used"
    if group_alive "$PID_FILE"; then
        current="$(cat "$SERVER/model" 2> /dev/null)"
        if [ "$current" = "$model" ]; then
            log "reusing the server of $model on port $(cat "$SERVER/port" 2> /dev/null)"
            start_watchdog
            return 0
        fi
        cmd_stop "another model is asked for: $model"
    elif group_answers "$PID_FILE"; then
        # no live member by the scan, yet kill -0 reaches the group (zombies, or a scan that is wrong on this kernel):
        # as the watchdog, never drop run/pid of such a group; stop it (TERM, then KILL) before a new server starts
        log "the old server's group answers kill -0 but the scan finds no live member: stopping it before the start"
        cmd_stop "a start found the old group still answering kill -0"
    else
        stop_group "$WATCH_FILE"
        rm -f "$PID_FILE" "$SERVER/model" "$SERVER/port" "$SERVER/started"
    fi
    if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/"; then
        echo "serve.sh: port $PORT is taken by another process" >&2
        return 1
    fi
    echo "$model" > "$SERVER/model"
    echo "$PORT" > "$SERVER/port"
    date +%s > "$SERVER/started"
    log "starting the server of $model on 127.0.0.1:$PORT"
    # From the launch until run/pid and the watchdog exist, a signal to this script waits (it is handled after),
    # so the server never runs without its handles. A caught signal, not trap '': an ignored SIGTERM would be
    # inherited by vLLM, which could then be stopped only by SIGKILL
    local interrupted=""
    trap 'interrupted=143' TERM
    trap 'interrupted=130' INT
    trap 'interrupted=129' HUP
    (detach timeout -k 60 "$HARD_S" vllm serve "$ABISS_HOME/models/$model" --host 127.0.0.1 --port "$PORT" \
        --served-model-name "$ABISS_HOME/models/$model" "$model" \
        --tensor-parallel-size 2 --gpu-memory-utilization 0.85 \
        --max-model-len 32768 --max-num-batched-tokens 8192 --enable-prefix-caching \
        "${FLAGS[@]}") > "$SERVER/logs/server.log" 2>&1 < /dev/null &
    echo "$!" > "$PID_FILE"
    record_pgid "server $model" "$!"
    start_watchdog
    trap - TERM INT HUP
    if [ -n "$interrupted" ]; then
        log "interrupted while starting: the server keeps its handles (run/pid, watchdog)"
        exit "$interrupted"
    fi
}

cmd_running() {
    group_alive "$PID_FILE" || return 1
    [ -z "${1:-}" ] || [ "$(cat "$SERVER/model" 2> /dev/null)" = "$1" ]
}

cmd_status() {
    local now
    if group_alive "$PID_FILE"; then
        now="$(date +%s)"
        echo "running $(cat "$SERVER/model" 2> /dev/null) on port $(cat "$SERVER/port" 2> /dev/null)," \
            "idle $((now - $(file_epoch "$SERVER/last_used" "$now"))) s"
    else
        echo "stopped"
    fi
}

case "${1:-}" in
    start) [ $# -eq 2 ] || { echo "usage: serve.sh start <model>" >&2; exit 2; }; cmd_start "$2"; exit $? ;;
    stop) cmd_stop; exit 0 ;;
    running) cmd_running "${2:-}"; exit $? ;;
    status) cmd_status; exit 0 ;;
    _watch) watch; exit 0 ;;
    *) echo "usage: serve.sh start <model> | stop | running [model] | status" >&2; exit 2 ;;
esac
}
