"""Run settings of an uploaded database, turned into the files of a pod job."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Sequence

POD_HOME = "/home/luca-sala"

MODELS = ("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8")
# The models of the live mode (resident council server): each has a `vllm serve` recipe (serve.sh) measured on the pod,
# bikeshare_toy with the mini settings (server start with warm caches / generation / candidates written and kept):
# gpt-oss-120b 322 s / 64 s / 4 and 3 (notes/runs/exp-resident-0550), Qwen3.5-122B-A10B-FP8 381 s / 131 s / 4 and 2
# (notes/runs/exp-resident-qwen35), NVIDIA-Nemotron-3-Super-120B-A12B-FP8 370 s / 40 s / 4 and 2
# (notes/runs/exp-resident-nemotron). A cold first start may add a one-off FlashInfer JIT of about 25 min
LIVE_MODELS = MODELS
CATEGORIES = (
    "AnswerableWithoutEvidence", "AnswerableWithEvidence", "ConflictingKnowledge", "ImproperQuestion",
    "LexicalVagueness", "MissingExternalKnowledge", "MissingSchemaEntities", "MissingSchemaRelationships",
    "MissingUserKnowledge", "SemanticMappingEntityAmbiguity", "SemanticMappingLexicalOverlap",
    "StructureAmbiguityAttachment", "StructureAmbiguityScope",
)
# The kind of every category (abiss/categories: answerable = is_answerable; ambiguous = not answerable
# but solvable; unanswerable = neither)
KINDS = {
    "AnswerableWithoutEvidence": "answerable", "AnswerableWithEvidence": "answerable",
    "ConflictingKnowledge": "ambiguous", "LexicalVagueness": "ambiguous", "MissingUserKnowledge": "ambiguous",
    "SemanticMappingEntityAmbiguity": "ambiguous", "SemanticMappingLexicalOverlap": "ambiguous",
    "StructureAmbiguityAttachment": "ambiguous", "StructureAmbiguityScope": "ambiguous",
    "ImproperQuestion": "unanswerable", "MissingExternalKnowledge": "unanswerable",
    "MissingSchemaEntities": "unanswerable", "MissingSchemaRelationships": "unanswerable",
}
# An ambiguous category writes a group of questions per candidate, one per meaning
# (EXPECTED_GROUP_SIZE in abiss/dataset_dataclasses/question.py)
GROUP_SIZE = 2
N_SAMPLES_RANGE = (1, 3)
STYLES = ("formal", "colloquial", "interrogative")
DIFFICULTIES = ("simple", "moderate", "complex", "highly_complex")
# The four category modes of the benchmark, as do_interaction.py names them (Ground Truth, Predicted, Taxonomy-Only,
# Taxonomy-Free)
CATEGORY_USES = ("ground_truth", "predicted", "no_category", "no_taxonomy")

_SAFE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
# The id in the demo data of a database of an uploaded collection: <collection>.<db>. Its name stays <db> (the menu shows
# <collection> › <db>, as BIRD › financial); a cleaned name never holds the separator, so an uploaded financial never
# meets BIRD's financial, nor a database of another collection (apply.ts COLLECTION_SEP). On the pod and in the
# downloads the database keeps its own name: ABISS reads <root>/<db>/<db>.sqlite
COLLECTION_SEP = "."


def member_id(collection: str, db: str) -> str:
    return f"{collection}{COLLECTION_SEP}{db}"


class SettingsError(ValueError):
    pass


# How a job's council runs. In-process: ABISS loads each model in its own vLLM engine, stage after stage (the paper's
# three-model council). Server (gateway --council-server, the live mode): one model behind a resident `vllm serve` on
# the pod (abiss-live/server/serve.sh), which ABISS reaches with --council_backend openai_compatible; that model
# writes and is the only judge
BACKEND_IN_PROCESS = "in_process"
BACKEND_SERVER = "council_server"
BACKEND_LABELS = {
    BACKEND_IN_PROCESS: "in-process vLLM council (each model in its own engine)",
    BACKEND_SERVER: "one-model council behind a resident vLLM server (openai_compatible)",
}
SINGLE_MODEL_ERROR = ("Live mode (resident council server): choose exactly one model; it writes the questions and "
                      "is the only judge (the paper's council has three)")
LIVE_MODEL_ERROR = f"Live mode serves {', '.join(LIVE_MODELS)} only (the models measured behind the server)"
# A two-model council was never run: the importer recomputes every decision and refuses a run where one differs
COUNCIL_SIZE_ERROR = "One model or the full council of three"


@dataclass(frozen=True)
class RunSettings:
    models: tuple[str, ...]
    categories: tuple[str, ...]
    styles: tuple[str, ...]
    difficulties: tuple[str, ...]
    n_samples: int = 1
    seed: int = 42

    @staticmethod
    def mini_run(single_model: bool = False) -> "RunSettings":
        """single_model: the live mode's mini run, with the first model only."""
        return RunSettings(
            models=MODELS[:1] if single_model else MODELS,
            categories=("AnswerableWithoutEvidence", "StructureAmbiguityAttachment",
                        "LexicalVagueness", "MissingSchemaRelationships"),
            styles=("formal",),
            difficulties=("simple",),
        )

    def validate(self, single_model: bool = False) -> None:
        """single_model: the live mode (resident council server), which serves exactly one model."""
        for label, values, allowed in (
            ("model", self.models, MODELS),
            ("category", self.categories, CATEGORIES),
            ("style", self.styles, STYLES),
            ("difficulty", self.difficulties, DIFFICULTIES),
        ):
            if not values:
                raise SettingsError(f"Choose at least one {label}")
            for v in values:
                # A category may carry the optional "Category" suffix
                name = v.removesuffix("Category") if label == "category" else v
                if name not in allowed:
                    raise SettingsError(f"Unknown {label}: {v}")
        lo, hi = N_SAMPLES_RANGE
        if not lo <= self.n_samples <= hi:
            raise SettingsError(f"n_samples must be between {lo} and {hi}")
        if single_model and len(self.models) != 1:
            raise SettingsError(SINGLE_MODEL_ERROR)
        if single_model and self.models[0] not in LIVE_MODELS:
            raise SettingsError(LIVE_MODEL_ERROR)
        twice = sorted({m for m in self.models if self.models.count(m) > 1})
        if twice:
            raise SettingsError(f"A model is named twice: {', '.join(twice)} (one model or the full council of three)")
        if len(self.models) not in (1, len(MODELS)):
            raise SettingsError(COUNCIL_SIZE_ERROR)


def question_count(s: RunSettings) -> int:
    """The questions the writers write, before validation: an ambiguous category writes GROUP_SIZE per candidate."""
    per_cell = sum(GROUP_SIZE if KINDS[c.removesuffix("Category")] == "ambiguous" else 1 for c in s.categories)
    return len(s.models) * per_cell * len(s.styles) * len(s.difficulties) * s.n_samples


def candidate_count(s: RunSettings) -> int:
    """The candidates the writers write, before validation: an ambiguous pair (its two readings) counts once, as in the
    demo's question index and the "candidates written" of the Results screen."""
    return len(s.models) * len(s.categories) * len(s.styles) * len(s.difficulties) * s.n_samples


def check_id(kind: str, value: str) -> None:
    if not _SAFE_ID.fullmatch(value):
        raise SettingsError(f"Invalid {kind}: {value!r}")


def db_list(db_ids: str | Sequence[str]) -> list[str]:
    """The databases of a job: one name (a single upload), or the names of a collection; each a safe id."""
    ids = [db_ids] if isinstance(db_ids, str) else list(db_ids)
    if not ids:
        raise SettingsError("A job needs at least one database")
    for i in ids:
        check_id("db_id", i)
    return ids


def protocol_toml(s: RunSettings, db_id: str | Sequence[str]) -> str:
    """db_id: the database, or the databases of a collection (one ABISS call with all of them)."""
    ids = db_list(db_id)
    s.validate()
    arr = lambda xs: json.dumps(list(xs))  # JSON strings and arrays are valid TOML
    return "\n".join([
        'kind = "generation"',
        'description = "ABISS demo run on an uploaded database"',
        "",
        "[protocol]",
        'db_name = "uploaded"',
        f"db_ids = {arr(ids)}",
        f"model_names = {arr(s.models)}",
        f"n_samples = {s.n_samples}",
        f"styles = {arr(s.styles)}",
        f"difficulties = {arr(s.difficulties)}",
        f"categories = {arr(s.categories)}",
        f"seed = {s.seed}",
        "generator_max_tokens = 8192",
        "validator_max_tokens = 8192",
        "copy_max_tokens = 2048",
        f"sampling_overrides = {json.dumps(f'{POD_HOME}/abiss-live/ABISS-dev/configs/sampling.json')}",
        "",
    ])


def machine_toml(job_dir: str, pod_home: str = POD_HOME, sleep: bool = True) -> str:
    """job_dir is relative to the pod home, e.g. abiss-live/jobs/<job_id>. sleep: vLLM sleep level 1 for every engine (the
    in-process council; a council behind the resident server loads no engine): a model that sleeps keeps its weights in
    pinned host memory, so its next use wakes it in seconds instead of loading it again (~4 min each). The three models
    hold about 440 GiB of host memory asleep (ABISS docs/REPRODUCIBILITY.md): the pod's container has 512 GiB since
    2 Dec 2026 (256 GiB before, when no sleep level was set). Measured on DataHealth_DBs: notes/runs/sleep1-datahealth."""
    gpu = "gpu_memory_utilization = 0.85" if sleep else "gpu_memory_utilization = 0.9"
    lines = [
        f"models_dir = {json.dumps(f'{pod_home}/abiss-live/models')}",
        "",
        "[databases]",
        f"uploaded = {json.dumps(f'{pod_home}/{job_dir}/db')}",
        "",
        "[generation]",
        "tensor_parallel_size = 2",
        # with a sleep level, a GPU share below 0.9 leaves room for the sleeping engines (a few GiB each on every GPU)
        gpu,
        *(["sleep_level = 1"] if sleep else []),
        "verbose = true",
        "",
        "[benchmark]",
        "tensor_parallel_size = 2",
        gpu,
        # the three systems under test are the council's own models: equal levels share one engine per model
        *(["council_sleep_level = 1", "system_sleep_level = 1"] if sleep else []),
        "system_max_batch_size = 1024",
        "council_max_batch_size = 1024",
        "user_chunk_size = 1024",
        "verbose = true",
        "",
    ]
    return "\n".join(lines)


def benchmark_toml(models: Sequence[str] = MODELS) -> str:
    """The protocol of the benchmark of a job: ABISS configs/paper/benchmark_*.toml (the paper's three-model simulated
    user, the four category uses, three clarification turns, the same budgets and seed), on the uploaded databases and
    without the balancing of the paper's pool (every accepted question of the upload is benchmarked)."""
    arr = lambda xs: json.dumps(list(xs))  # JSON strings and arrays are valid TOML
    return "\n".join([
        'kind = "benchmark"',
        'description = "ABISS demo benchmark on an uploaded database: three-model simulated user, all four category uses"',
        "",
        "[protocol]",
        'db_name = "uploaded"',
        f"model_names = {arr(models)}",
        "max_steps = 3",
        "balanced = false",
        f"category_uses = {arr(CATEGORY_USES)}",
        "system_max_tokens = 8192",
        "council_max_tokens = 8192",
        "copy_max_tokens = 2048",
        "seed = 42",
        f"sampling_overrides = {json.dumps(f'{POD_HOME}/abiss-live/ABISS-dev/configs/sampling.json')}",
        "",
    ])


# The resident ABISS worker (--resident) holds the GPUs and ~440 GiB of pinned host memory: a job that loads its own
# models, or the council server, stops it first
_STOP_WORKER = """# The resident ABISS worker holds the GPUs and the pinned host memory: stop it first
if [ -f "$ABISS_HOME/worker/run/pid" ] && [ -f "$ABISS_HOME/worker/worker.sh" ]; then
    echo "Stopping the resident ABISS worker: this job loads its own models"
    bash "$ABISS_HOME/worker/worker.sh" stop
fi
"""

# The in-process run.sh stops the resident council server first (it holds the GPUs that ABISS's engines need).
# Kept as one block: legacy_run_script is the in-process run.sh without it, byte for byte the script of before
_EXCLUSION = """
# The resident council server of the live mode holds the GPUs: stop it first (serve.sh stop also ends its watchdog)
if [ -f "$ABISS_HOME/server/run/pid" ]; then
    echo "Stopping the resident council server: this job loads its own models"
    bash "$ABISS_HOME/server/serve.sh" stop
fi
""" + _STOP_WORKER
_EXCLUSION_AFTER = "status started null\n"

# The time limit of a job's ABISS call (ABISS_JOB_TIMEOUT_S in env.sh overrides it). In process, the mini run took
# 40 min on the pod (gateway README, 93% of it in model loads) and the three-model replay about 3.5 h on the booth's two
# GPUs: 6 h. Live mode: the whole generation took 64 s behind the resident server (notes/runs/exp-resident-0550): 30 min
IN_PROCESS_TIMEOUT_S = 6 * 3600
SERVER_TIMEOUT_S = 30 * 60


def job_timeout_s(backend: str, n_databases: int = 1) -> int:
    """The time limit of a job's ABISS call: the limit of its backend, plus a third of it for each database of the job
    after the first, at most twice the limit (live mode 30, 40, 50, then 60 min; in process 6, 8, 10, then 12 h). The
    visitor's candidate cap is on the whole job, so a collection writes no more than one database could."""
    base = SERVER_TIMEOUT_S if backend == BACKEND_SERVER else IN_PROCESS_TIMEOUT_S
    return min(2 * base, base + (max(1, n_databases) - 1) * base // 3)

# How long run.sh waits for the council server to list its model (ABISS_SERVER_WAIT_S overrides it): warm starts took
# 322-381 s on the pod (LIVE_MODELS), and a cold first start of Qwen3.5 may add a one-off FlashInfer JIT of about 25 min
SERVER_WAIT_S = 2100

# Before the ABISS call (both backends): the commit of ABISS-dev into the run (the export README names it; a
# non-git checkout leaves no file), and the call itself under timeout(1). --foreground keeps python in run.sh's process
# group, which Pod.stop ends (without it, timeout moves itself and python to a group of their own); exit code 124
_COMMIT = """git -C "$ABISS_HOME/ABISS-dev" rev-parse HEAD > "$RUN/abiss_commit.txt" 2> /dev/null || rm -f "$RUN/abiss_commit.txt"
"""


def _limited(seconds: int) -> str:
    return f'timeout --foreground -k 60 "${{ABISS_JOB_TIMEOUT_S:-{seconds}}}" '


def _dbs(db_ids: list[str]) -> tuple[str, str, str]:
    """What run.sh says of its databases: the text of its header, the --db_ids arguments, and the checkpoint folder of
    the ABISS call (one database: intermediate/<db>; a collection: intermediate/, where ABISS mixes their checkpoints)."""
    if len(db_ids) == 1:
        return f"database {db_ids[0]}", db_ids[0], f"$RUN/intermediate/{db_ids[0]}"
    return f"databases {', '.join(db_ids)} (a collection, one ABISS call)", " ".join(db_ids), "$RUN/intermediate"


def _in_process_script(job_id: str, db_ids: str | list[str], limits: bool = True) -> str:
    """limits: the commit record and the time limit of the ABISS call; False gives the run.sh of before them."""
    db_ids = [db_ids] if isinstance(db_ids, str) else db_ids
    commit, timeout = (_COMMIT, _limited(job_timeout_s(BACKEND_IN_PROCESS, len(db_ids)))) if limits else ("", "")
    label, args, inter = _dbs(db_ids)
    return f"""#!/bin/bash
# ABISS demo job {job_id}: generation on the uploaded {label}
set -euo pipefail
ABISS_HOME="$HOME/abiss-live"
JOB="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
RUN="$JOB/run"
mkdir -p "$RUN/logs" "$RUN/questions" "{inter}"

status() {{ printf '{{"phase": "%s", "exit_code": %s}}\\n' "$1" "$2" > "$JOB/status.json"; }}
on_exit() {{
    code=$?
    if [ "$code" -eq 0 ]; then status finished 0; else status failed "$code"; fi
}}
# A signal is a failure: in the EXIT trap after SIGTERM, $? is that of the last command that succeeded
on_signal() {{
    trap - EXIT
    status failed "$((128 + $1))"
    exit "$((128 + $1))"
}}
trap on_exit EXIT
trap 'on_signal 1' HUP
trap 'on_signal 2' INT
trap 'on_signal 15' TERM
status started null
{_EXCLUSION}
source "$ABISS_HOME/env.sh"
export ABISS_USAGE_LOG="$RUN/usage.jsonl"
export ABISS_TRACE_LOG="$RUN/traces.jsonl"

{commit}cd "$ABISS_HOME/ABISS-dev"
{timeout}"$ABISS_HOME/.venv/bin/python" do_question_generation.py \\
    --config "$JOB/protocol.toml" \\
    --machine "$JOB/machine.toml" \\
    --db_ids {args} \\
    --intermediate_results_folder "{inter}/" \\
    --output_path "$RUN/questions/questions.json" \\
    > "$RUN/logs/generation.log" 2>&1
"""


def legacy_run_script(job_id: str, db_id: str) -> str:
    """The in-process run.sh of the gateway before the live mode (no exclusion of the server): a job of an older
    jobs.json that holds it ran the generated script, not an edited one."""
    check_id("job_id", job_id)
    check_id("db_id", db_id)
    return _in_process_script(job_id, [db_id], limits=False).replace(_EXCLUSION_AFTER + _EXCLUSION, _EXCLUSION_AFTER, 1)


def _server_script(job_id: str, db_ids: str | list[str], model: str, limits: bool = True) -> str:
    db_ids = [db_ids] if isinstance(db_ids, str) else db_ids
    commit, timeout = (_COMMIT, _limited(job_timeout_s(BACKEND_SERVER, len(db_ids)))) if limits else ("", "")
    label, args, inter = _dbs(db_ids)
    return f"""#!/bin/bash
# ABISS demo job {job_id}: generation on the uploaded {label}, live mode: a one-model council
# ({model} writes and judges) behind the resident vLLM server of abiss-live/server (serve.sh)
set -euo pipefail
ABISS_HOME="$HOME/abiss-live"
SERVER="$ABISS_HOME/server"
JOB="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
RUN="$JOB/run"
mkdir -p "$RUN/logs" "$RUN/questions" "{inter}" "$SERVER"

# step: what run.sh is doing before ABISS starts (the gateway shows "Starting the council server")
status() {{ printf '{{"phase": "%s", "exit_code": %s}}\\n' "$1" "$2" > "$JOB/status.json"; }}
status_step() {{ printf '{{"phase": "started", "exit_code": null, "step": "%s"}}\\n' "$1" > "$JOB/status.json"; }}
# The server's watchdog stops it after ABISS_SERVER_IDLE_S without a touch of last_used: touched at the start, every
# minute while the job runs (a job may last longer than the idle time), and at the end
used() {{ local tmp="$SERVER/last_used.$$.$RANDOM"; date +%s > "$tmp" && mv -f "$tmp" "$SERVER/last_used"; }}
HEARTBEAT=""
stop_heartbeat() {{
    if [ -n "$HEARTBEAT" ]; then
        kill "$HEARTBEAT" 2>/dev/null || true
        HEARTBEAT=""
    fi
}}
on_exit() {{
    code=$?
    stop_heartbeat
    used
    if [ "$code" -eq 0 ]; then status finished 0; else status failed "$code"; fi
}}
# A signal is a failure: in the EXIT trap after SIGTERM, $? is that of the last command that succeeded
on_signal() {{
    trap - EXIT
    stop_heartbeat
    used
    status failed "$((128 + $1))"
    exit "$((128 + $1))"
}}
trap on_exit EXIT
trap 'on_signal 1' HUP
trap 'on_signal 2' INT
trap 'on_signal 15' TERM
status_step council_server
used
# its sleep ends with it (TERM interrupts the wait): nothing of the job's group outlives run.sh
(
    trap 'kill "$nap" 2>/dev/null; exit 0' TERM
    while :; do
        sleep "${{ABISS_SERVER_HEARTBEAT_S:-60}}" & nap=$!
        wait "$nap"
        used
    done
) 2>/dev/null &
HEARTBEAT=$!

source "$ABISS_HOME/env.sh"
export ABISS_USAGE_LOG="$RUN/usage.jsonl"
export ABISS_TRACE_LOG="$RUN/traces.jsonl"

{_STOP_WORKER}
# Up with this model: reused; up with another one: stopped first; down: started (about 6 min, longer the first time)
bash "$SERVER/serve.sh" start {model}
PORT="$(cat "$SERVER/port")"
WAIT_S="${{ABISS_SERVER_WAIT_S:-{SERVER_WAIT_S}}}"
deadline=$(( $(date +%s) + WAIT_S ))
until curl -sf --max-time 10 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -qF '"{model}"'; do
    if ! bash "$SERVER/serve.sh" running {model}; then
        echo "The council server stopped while it loaded {model} (see abiss-live/server/logs/server.log)" >&2
        exit 1
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
        bash "$SERVER/serve.sh" stop
        echo "The council server did not answer within $WAIT_S s: stopped (see abiss-live/server/logs/server.log)" >&2
        exit 1
    fi
    sleep 2
done
status started null

{commit}cd "$ABISS_HOME/ABISS-dev"
{timeout}"$ABISS_HOME/.venv/bin/python" do_question_generation.py \\
    --config "$JOB/protocol.toml" \\
    --machine "$JOB/machine.toml" \\
    --db_ids {args} \\
    --intermediate_results_folder "{inter}/" \\
    --output_path "$RUN/questions/questions.json" \\
    --council_backend openai_compatible --api_base_url "http://127.0.0.1:$PORT/v1" \\
    > "$RUN/logs/generation.log" 2>&1
"""


def run_script(job_id: str, db_id: str | Sequence[str], *, backend: str = BACKEND_IN_PROCESS, model: str | None = None,
               limits: bool = True) -> str:
    """The job's run.sh. db_id: the database, or the databases of a collection (one ABISS call, --db_ids with all of
    them). backend BACKEND_SERVER needs the one model of the council (one of MODELS). limits=False: the generated
    run.sh of before the commit record and the time limit (to recognise a job of an older jobs.json)."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    if backend == BACKEND_IN_PROCESS:
        return _in_process_script(job_id, ids, limits)
    if backend == BACKEND_SERVER:
        if model not in MODELS:
            raise SettingsError(f"Unknown model for the council server: {model!r}")
        return _server_script(job_id, ids, model, limits)
    raise SettingsError(f"Unknown council backend: {backend!r}")


# The benchmark of a job runs after its generation is imported, in a folder of its own per attempt (a retry starts a new
# one): bench<n>/ with bench.sh, benchmark.toml, status.json, usage.jsonl, logs/benchmark.log, results/ (one result file
# and one council tracking file per system) and intermediate/. bench.sh runs from the job folder, so the job's pid file
# (run/pid, written by Pod.start_detached) is the handle on its process group, as for run.sh.
BENCH_TIMEOUT_S = 6 * 3600


def bench_dir(attempt: int) -> str:
    """The folder of an attempt of the benchmark, relative to the job folder."""
    if attempt < 1:
        raise SettingsError(f"Invalid attempt of the benchmark: {attempt}")
    return f"bench{attempt}"


def bench_script(job_id: str, db_id: str | Sequence[str], attempt: int, models: Sequence[str] = MODELS) -> str:
    """bench<attempt>/bench.sh: the three systems under test (the council's own models, as in the demo's stored runs) in
    dialogue with the three-model simulated user on the accepted questions of the job's generation, in the four
    category modes (benchmark_toml)."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    for m in models:
        if m not in MODELS:
            raise SettingsError(f"Unknown model for the benchmark: {m!r}")
    folder = bench_dir(attempt)
    systems = " ".join(f'"$ABISS_HOME/models/{m}"' for m in models)
    outputs = " ".join(f'"$BENCH/results/{m}.json"' for m in models)
    return f"""#!/bin/bash
# ABISS demo job {job_id}: benchmark (attempt {attempt}) of {', '.join(models)} on the accepted questions of its
# generation, {'database ' + ids[0] if len(ids) == 1 else 'databases ' + ', '.join(ids)}, in the four category modes
set -euo pipefail
ABISS_HOME="$HOME/abiss-live"
JOB="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
BENCH="$JOB/{folder}"
mkdir -p "$BENCH/logs" "$BENCH/results" "$BENCH/intermediate"

status() {{ printf '{{"phase": "%s", "exit_code": %s}}\\n' "$1" "$2" > "$BENCH/status.json"; }}
on_exit() {{
    code=$?
    if [ "$code" -eq 0 ]; then status finished 0; else status failed "$code"; fi
}}
# A signal is a failure: in the EXIT trap after SIGTERM, $? is that of the last command that succeeded
on_signal() {{
    trap - EXIT
    status failed "$((128 + $1))"
    exit "$((128 + $1))"
}}
trap on_exit EXIT
trap 'on_signal 1' HUP
trap 'on_signal 2' INT
trap 'on_signal 15' TERM
status started null

source "$ABISS_HOME/env.sh"
export ABISS_USAGE_LOG="$BENCH/usage.jsonl"
export ABISS_TRACE_LOG="$BENCH/traces.jsonl"

{_COMMIT.replace('$RUN/abiss_commit.txt', '$BENCH/abiss_commit.txt')}cd "$ABISS_HOME/ABISS-dev"
{_limited(BENCH_TIMEOUT_S)}"$ABISS_HOME/.venv/bin/python" do_interaction.py \\
    --config "$BENCH/benchmark.toml" \\
    --machine "$JOB/machine.toml" \\
    --db_root_path "$JOB/db" \\
    --db_ids {' '.join(ids)} \\
    --question_path "$JOB/run/questions/questions.json" \\
    --system_models {systems} \\
    --output_paths {outputs} \\
    --intermediate_results_folder "$BENCH/intermediate" \\
    > "$BENCH/logs/benchmark.log" 2>&1
"""


# --- the resident ABISS worker (gateway --resident) -------------------------------------------------------------------
# run.sh and bench.sh hand their ABISS call to the worker of abiss-live/worker (worker.py, worker.sh): one process that
# keeps the three models asleep between jobs, so that no job loads a model. The script writes a request, waits for its
# outcome and exits with ABISS's exit code, so that the gateway sees a job as before (status.json, run/pid, the logs).
WORKER_DIR = "abiss-live/worker"
# A step of status.json while the worker loads the three models (its first job after a start): the gateway shows it
WORKER_STEP = "worker"


def _request_json(kind: str, argv: list[str], log: str, env: dict[str, str]) -> str:
    return json.dumps({"kind": kind, "argv": argv, "log": log, "env": env}, indent=1)


def _resident_script(job_id: str, name: str, header: str, status_file: str, request: str, timeout_s: int,
                     prepare: str, commit_file: str) -> str:
    """The body of a run.sh or bench.sh that hands its ABISS call to the worker. name: the request's name (unique per job
    and attempt); status_file: its status.json; request: the request's JSON; prepare: the folders to create."""
    return f"""#!/bin/bash
# ABISS demo job {job_id}: {header}
# The ABISS call runs in the resident ABISS worker (abiss-live/worker), which keeps the three models asleep between jobs.
set -euo pipefail
ABISS_HOME="$HOME/abiss-live"
WORKER="$ABISS_HOME/worker"
JOB="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
{prepare}
NAME="{name}"
DONE="$WORKER/done/$NAME.json"

status() {{ printf '{{"phase": "%s", "exit_code": %s}}\\n' "$1" "$2" > "{status_file}"; }}
status_step() {{ printf '{{"phase": "started", "exit_code": null, "step": "%s"}}\\n' "$1" > "{status_file}"; }}
# A stopped script (cancel, time limit) asks the worker to drop the job: it ends its group, and the next job starts it
SUBMITTED=""
FINISHED=""
cancel_job() {{ if [ -n "$SUBMITTED" ] && [ -z "$FINISHED" ]; then touch "$WORKER/cancel/$NAME"; fi; }}
on_exit() {{
    code=$?
    if [ "$code" -ne 0 ]; then cancel_job; fi
    if [ "$code" -eq 0 ]; then status finished 0; else status failed "$code"; fi
}}
# A signal is a failure: in the EXIT trap after SIGTERM, $? is that of the last command that succeeded
on_signal() {{
    trap - EXIT
    cancel_job
    status failed "$((128 + $1))"
    exit "$((128 + $1))"
}}
trap on_exit EXIT
trap 'on_signal 1' HUP
trap 'on_signal 2' INT
trap 'on_signal 15' TERM
status_step {WORKER_STEP}

git -C "$ABISS_HOME/ABISS-dev" rev-parse HEAD > "{commit_file}" 2> /dev/null || rm -f "{commit_file}"
bash "$WORKER/worker.sh" start
rm -f "$DONE" "$WORKER/cancel/$NAME"
cat > "$WORKER/requests/.$NAME.tmp" <<'REQUEST'
{request}
REQUEST
mv -f "$WORKER/requests/.$NAME.tmp" "$WORKER/requests/$NAME.json"
SUBMITTED=1

deadline=$(( $(date +%s) + ${{ABISS_JOB_TIMEOUT_S:-{timeout_s}}} ))
shown=""
until [ -f "$DONE" ]; do
    if ! bash "$WORKER/worker.sh" running; then
        sleep 1
        [ -f "$DONE" ] && break
        echo "The ABISS worker stopped before the job ended (see abiss-live/worker/logs/worker.log)" >&2
        exit 1
    fi
    # while the worker loads the models (its first job after a start), the gateway says so
    if grep -q '"state": "warming"' "$WORKER/state.json" 2> /dev/null; then now=warming; else now=working; fi
    if [ "$now" != "$shown" ]; then
        if [ "$now" = warming ]; then status_step {WORKER_STEP}; else status started null; fi
        shown="$now"
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "The run took longer than its time limit" >&2
        exit 124
    fi
    sleep 2
done
FINISHED=1
code="$(sed -n 's/.*"exit_code": *\\(-\\{{0,1\\}}[0-9][0-9]*\\).*/\\1/p' "$DONE" | head -n 1)"
error="$(sed -n 's/.*"error": *"\\([^"]*\\)".*/\\1/p' "$DONE" | head -n 1)"
rm -f "$DONE"
if [ -n "$error" ]; then echo "ABISS: $error" >&2; fi
exit "${{code:-1}}"
"""


def resident_run_script(job_id: str, db_id: str | Sequence[str], pod_home: str = POD_HOME) -> str:
    """run.sh of a job whose generation runs in the resident worker (the paper's three-model council, in process)."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    label, _, _ = _dbs(ids)
    job = f"{pod_home}/abiss-live/jobs/{job_id}"
    inter = f"{job}/run/intermediate" + (f"/{ids[0]}" if len(ids) == 1 else "")
    request = _request_json("generation", [
        "--config", f"{job}/protocol.toml", "--machine", f"{job}/machine.toml", "--db_ids", *ids,
        "--intermediate_results_folder", f"{inter}/", "--output_path", f"{job}/run/questions/questions.json",
    ], f"{job}/run/logs/generation.log", {"ABISS_USAGE_LOG": f"{job}/run/usage.jsonl",
                                          "ABISS_TRACE_LOG": f"{job}/run/traces.jsonl"})
    return _resident_script(
        job_id, f"{job_id}-generation", f"generation on the uploaded {label}", "$JOB/status.json", request,
        job_timeout_s(BACKEND_IN_PROCESS, len(ids)),
        f'mkdir -p "$JOB/run/logs" "$JOB/run/questions" "{inter}"', "$JOB/run/abiss_commit.txt")


def resident_bench_script(job_id: str, db_id: str | Sequence[str], attempt: int, models: Sequence[str] = MODELS,
                          pod_home: str = POD_HOME) -> str:
    """bench<attempt>/bench.sh of a job whose benchmark runs in the resident worker (bench_script's protocol). It runs
    from the job folder as bench<attempt>/bench.sh, like bench_script's."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    for m in models:
        if m not in MODELS:
            raise SettingsError(f"Unknown model for the benchmark: {m!r}")
    folder = bench_dir(attempt)
    job = f"{pod_home}/abiss-live/jobs/{job_id}"
    bench = f"{job}/{folder}"
    request = _request_json("benchmark", [
        "--config", f"{bench}/benchmark.toml", "--machine", f"{job}/machine.toml", "--db_root_path", f"{job}/db",
        "--db_ids", *ids, "--question_path", f"{job}/run/questions/questions.json",
        "--system_models", *[f"{pod_home}/abiss-live/models/{m}" for m in models],
        "--output_paths", *[f"{bench}/results/{m}.json" for m in models],
        "--intermediate_results_folder", f"{bench}/intermediate",
    ], f"{bench}/logs/benchmark.log", {"ABISS_USAGE_LOG": f"{bench}/usage.jsonl", "ABISS_TRACE_LOG": f"{bench}/traces.jsonl"})
    # bench.sh lives in bench<n>/: the job folder is its parent
    return _resident_script(
        job_id, f"{job_id}-{folder}", f"benchmark (attempt {attempt}) of {', '.join(models)}", f"$JOB/{folder}/status.json",
        request, BENCH_TIMEOUT_S, f'mkdir -p "$JOB/{folder}/logs" "$JOB/{folder}/results" "$JOB/{folder}/intermediate"',
        f"$JOB/{folder}/abiss_commit.txt",
    ).replace('JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"', 'JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"', 1)


def worker_machine_toml(pod_home: str = POD_HOME) -> str:
    """abiss-live/worker/machine.toml: the engine settings of the worker's warm-up, those of the jobs' [benchmark]
    section (machine_toml), so that the warm-up's engines are the ones that the jobs' calls look up."""
    return machine_toml(WORKER_DIR, pod_home, sleep=True)
