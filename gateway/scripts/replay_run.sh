#!/bin/bash
# Replay pod: a run.sh for rehearsals and tests without GPUs.
#
# Paste it as the job's run.sh in operator mode (GUI opened with ?operator=1, gateway started with --operator). Instead
# of running ABISS it replays a finished run folder (FIXTURE, e.g. gateway/tests/fixtures/run_bikeshare, a real run on
# bikeshare_toy) into the job's run/ folder, a step every STEP_S seconds, in the order ABISS writes it: the usage log of
# the writers (one step per model load) and their checkpoints, then intermediate_initial.json and, stage by stage, the
# usage events and the checkpoint intermediate_after_<stage>.json, then the questions, traces, logs and the usage log's
# end event. The gateway's progress parser therefore sees the run advance as on the pod, and the import that follows is
# the real one.
#
# The protocol is that of jobs.run_script: status.json "started" at once, then "finished"/0 when the script ends well,
# "failed"/<code> when it does not (also after HUP, INT, TERM); the gateway records run/pid and stops the group.
#
# The uploaded database must have the name of the fixture's database (bikeshare_toy for run_bikeshare). Its SQLite file
# may differ (an upload of the CSV export is converted by the gateway): the replay writes the hashes of the job's
# database into the run's manifests, as ABISS would have recorded them for it, so that the importer accepts the run.
# A collection (a job with several databases, e.g. a .zip of bikeshare_toy and healthtech_toy for run_resident_multidb):
# the fixture is a run of one ABISS call on every database, whose checkpoints are all in intermediate/ (one mixed tree),
# and each database of the job must be one of the fixture's.
#
# FAIL non-empty: after the writers, the run fails with "RuntimeError: <FAIL>" (the failure path of the GUI).
# PACE non-empty: the replay follows the recorded run's own clock instead of STEP_S: each line of the usage log is
# written after the time that separates it from the line before in the fixture, times PACE (1: the pace of the run as
# it was recorded), and the checkpoints come with the lines, as above. LEAD_S: seconds before status.json says
# "started" (the gateway shows "Starting the run"); TAIL_S: seconds after the last file, before the script ends (the
# gateway still shows the last stage). Both are 0 by default; with them a replay can also have the waits of a real job
# around ABISS (run.sh starting up, the end of its process group).
# Each setting can be edited below or set in the environment of the gateway (local pods only).
set -euo pipefail
FIXTURE="${REPLAY_FIXTURE:-$HOME/abiss-live/replay/run_bikeshare}"
STEP_S="${REPLAY_STEP_S:-3}"
FAIL="${REPLAY_FAIL:-}"
PACE="${REPLAY_PACE:-}"
LEAD_S="${REPLAY_LEAD_S:-0}"
TAIL_S="${REPLAY_TAIL_S:-0}"

JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$JOB/run"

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
sleep "$LEAD_S"
status started null

LOG="$RUN/logs/generation.log"
mkdir -p "$RUN/logs" "$RUN/questions"
die() { echo "RuntimeError: $1" >> "$LOG"; exit 1; }

# The job's databases: the folders in $JOB/db (one, or those of a collection)
DBS=()
for d in "$JOB"/db/*/; do
    [ -d "$d" ] || continue
    DBS+=("$(basename "$d")")
done
[ "${#DBS[@]}" -gt 0 ] || die "the job has no database"
DB="${DBS[0]}"
[ -f "$FIXTURE/usage.jsonl" ] || die "no run to replay at FIXTURE (set FIXTURE in run.sh)"
if [ "${#DBS[@]}" -eq 1 ]; then
    SRC="$FIXTURE/intermediate/$DB"
    [ -d "$SRC" ] || die "the replayed run is not a run on $DB (upload the database under the fixture's name)"
    OUT="$RUN/intermediate/$DB"
else
    # one ABISS call on every database: one folder of checkpoints, as the run.sh of a collection asks
    SRC="$FIXTURE/intermediate"
    [ -f "$SRC/generation_manifest.json" ] || die "the replayed run is not a run on several databases (set FIXTURE to one, e.g. run_resident_multidb)"
    for db in "${DBS[@]}"; do
        grep -q "\"$db\"" "$SRC/generation_manifest.json" || die "the replayed run is not a run on $db (upload the databases under the fixture's names)"
    done
    OUT="$RUN/intermediate"
fi
mkdir -p "$OUT"

pause() { [ -n "$PACE" ] || sleep "$STEP_S"; }
# a file appears whole: copied beside it, then renamed
put() { cp "$1" "$2.part" && mv "$2.part" "$2"; }

# abiss/generators/generator.py: the validation steps in order (0: the placeholder check before Stage 1)
STAGES=(placeholder_check duplicate_removal sql_executability category_conformance gt_satisfaction evidence_necessity
        information_sufficiency unsolvability_verification feedback_quality_check category_consistency style_conformance)
stage_of() {  # the number of a validation stage tag (sub-rounds included), -1 for any other tag
    local name="${1%_challenger}" i
    name="${name%_confirmation}"
    for i in "${!STAGES[@]}"; do
        if [ "${STAGES[$i]}" = "$name" ]; then echo "$i"; return; fi
    done
    echo -1
}

# cur: the step running, -1 while the writers write; finish() ends it and the next one starts
cur=-1
finish() {
    if [ "$cur" -lt 0 ]; then
        for f in "$SRC"/intermediate_gen_*.json; do
            if [ -f "$f" ]; then put "$f" "$OUT/$(basename "$f")"; fi
        done
        [ -z "$FAIL" ] || die "$FAIL"
        put "$SRC/intermediate_initial.json" "$OUT/intermediate_initial.json"
    else
        pause
        f="$SRC/intermediate_after_${STAGES[$cur]}.json"
        if [ -f "$f" ]; then put "$f" "$OUT/$(basename "$f")"; fi
    fi
    cur=$((cur + 1))
}
advance_to() { while [ "$cur" -lt "$1" ]; do finish; done; }

PY="$HOME/abiss-live/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

# PACE: the wait before each line of the usage log (the gap to the line before in the fixture, times PACE), one per
# line; a line without a time waits 0
if [ -n "$PACE" ]; then
    "$PY" - "$FIXTURE/usage.jsonl" "$PACE" > "$JOB/replay_waits" <<'EOF'
import json, sys
from datetime import datetime

lines = open(sys.argv[1], encoding="utf-8").read().split("\n")
if lines and lines[-1] == "":
    lines.pop()
pace, prev = float(sys.argv[2]), None
for line in lines:
    try:
        t = datetime.fromisoformat(json.loads(line)["time"]).timestamp()
    except (ValueError, KeyError, TypeError):
        t = None
    print(f"{max(0.0, (t - prev) * pace):.3f}" if t is not None and prev is not None else "0")
    prev = t if t is not None else prev
EOF
    exec 3< "$JOB/replay_waits"
fi

stage_re='"stage": *"([A-Za-z_]+)"'
load_re='"event": *"load"'
end_re='"event": *"end"'
while IFS= read -r line || [ -n "$line" ]; do
    if [ -n "$PACE" ]; then
        IFS= read -r gap <&3 || gap=0
        sleep "$gap"
    fi
    if [[ $line =~ $end_re ]]; then
        advance_to "${#STAGES[@]}"
    elif [[ $line =~ $stage_re ]]; then
        n="$(stage_of "${BASH_REMATCH[1]}")"
        if [ "$n" -ge 0 ]; then
            advance_to "$n"
        elif [ "$cur" -lt 0 ] && [[ $line =~ $load_re ]]; then
            pause  # a writer's model loads
        fi
    fi
    printf '%s\n' "$line" >> "$RUN/usage.jsonl"
done < "$FIXTURE/usage.jsonl"
advance_to "${#STAGES[@]}"

for f in "$SRC"/*.json; do
    if [ -f "$f" ] && [ ! -e "$OUT/$(basename "$f")" ]; then put "$f" "$OUT/$(basename "$f")"; fi
done
for f in "$FIXTURE"/questions/*.json; do put "$f" "$RUN/questions/$(basename "$f")"; done
if [ -f "$FIXTURE/traces.jsonl" ]; then put "$FIXTURE/traces.jsonl" "$RUN/traces.jsonl"; fi
if [ -f "$FIXTURE/logs/generation.log" ]; then cat "$FIXTURE/logs/generation.log" >> "$LOG"; fi

# The hashes of the job's databases in the run's manifests (as ABISS writes them: the SQLite file, and the description
# CSVs by name, null without any)
"$PY" - "$RUN" "$JOB/db" "$OUT/generation_manifest.json" "${DBS[@]}" <<'EOF'
import hashlib, json, sys
from pathlib import Path

run, root, manifest, dbs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]


def hashes(db):
    folder = root / db
    sqlite = hashlib.sha256((folder / f"{db}.sqlite").read_bytes()).hexdigest()
    desc_dir = folder / "database_description"
    csvs = sorted(p for p in desc_dir.iterdir() if p.name.endswith(".csv")) if desc_dir.is_dir() else []
    desc = None
    if csvs:
        h = hashlib.sha256()
        for p in csvs:
            h.update(p.name.encode()); h.update(b"\0"); h.update(p.read_bytes()); h.update(b"\0")
        desc = h.hexdigest()
    return sqlite, desc


of = {db: hashes(db) for db in dbs}


def patch(x):
    if isinstance(x, dict):
        for db, (sqlite, desc) in of.items():
            if isinstance(x.get("database_sha256"), dict) and db in x["database_sha256"]:
                x["database_sha256"][db] = sqlite
            if isinstance(x.get("column_descriptions_sha256"), dict) and db in x["column_descriptions_sha256"]:
                x["column_descriptions_sha256"][db] = desc
        for v in x.values():
            patch(v)
    elif isinstance(x, list):
        for v in x:
            patch(v)

for f in [*sorted((run / "questions").glob("*.json")), manifest]:
    if f.is_file():
        data = json.loads(f.read_text(encoding="utf-8"))
        patch(data)
        tmp = f.with_name(f.name + ".part")
        tmp.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
EOF

sleep "$TAIL_S"
