"""Run settings of an uploaded database, turned into the files of a pod job."""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

POD_HOME = "/home/abiss-pod"

MODELS = ("gpt-oss-120b", "Qwen3.5-122B-A10B-FP8", "NVIDIA-Nemotron-3-Super-120B-A12B-FP8")
# The models of the live mode (resident council server): each has a `vllm serve` recipe (serve.sh) measured on the pod,
# bikeshare_toy with the mini settings (server start with warm caches / generation / candidates written and kept):
# gpt-oss-120b 322 s / 64 s / 4 and 3 (notes/runs/exp-resident-0550), Qwen3.5-122B-A10B-FP8 381 s / 131 s / 4 and 2
# (notes/runs/exp-resident-qwen35), NVIDIA-Nemotron-3-Super-120B-A12B-FP8 370 s / 40 s / 4 and 2
# (notes/runs/exp-resident-nemotron). A cold first start may add a one-off FlashInfer JIT of about 25 min
LIVE_MODELS = MODELS
# Smaller systems that a visitor may add to the benchmark of an upload (gateway --extra-system, at the booth only): each is
# one more system under test, in dialogue with the same simulated user of the three models; it never writes or judges.
# Qwen2.5-7B-Instruct is one of the nine systems of the ABISS paper (BF16, about 15 GiB; ABISS has its engine settings)
EXTRA_SYSTEMS = ("Qwen2.5-7B-Instruct",)
EXTRA_COUNCIL_ERROR = "A smaller system is evaluated only with the council of three"

# Two models awake at once (gateway --resident --two-awake): GPT-OSS keeps its engine awake in AWAKE_SHARES of each GPU,
# the two others share the rest in turn (one awake, one asleep, a few GiB each when asleep). Weights per GPU at tensor
# parallel 2 (the load logs of 22 Nov): GPT-OSS 30.6 GiB, Qwen3.5 58.9, Nemotron 60.2, of 139.8 GiB
AWAKE_MODELS = ("gpt-oss-120b",)
AWAKE_SHARES = {"gpt-oss-120b": 0.30, "Qwen3.5-122B-A10B-FP8": 0.58, "NVIDIA-Nemotron-3-Super-120B-A12B-FP8": 0.58,
                # a smaller system under test (EXTRA_SYSTEMS) wakes beside GPT-OSS too: 7.6 GiB of weights per GPU
                "Qwen2.5-7B-Instruct": 0.30}


# --- council profiles (gateway --council) ------------------------------------------------------------------------------
# The council is the three models that write the questions, validate them, play the simulated user of the benchmark and
# are its systems under test. A profile holds everything of the gateway that depends on which three they are, so that one
# start option (--council) changes them all together: "paper" is the paper's council (the default, and the council of
# every stored run of the demo), "light" a council of three small models for the uploads of the booth, where a visitor
# waits for the run. A profile changes only the jobs that the gateway submits from then on.
TENSOR_PARALLEL_SIZES = (2, 4)


@dataclass(frozen=True)
class Council:
    name: str
    # the model folders under abiss-live/models on the pod, in the order of the council (the first writes alone in a
    # one-model run)
    models: tuple[str, ...]
    # the names that the gateway's messages give the models ("Benchmark: Qwen3.5 answers as the system under test")
    short_names: Mapping[str, str] = field(hash=False)
    # the models of the live mode (gateway --council-server): those with a `vllm serve` recipe measured in serve.sh;
    # empty: the live mode refuses this council
    live_models: tuple[str, ...] = ()
    # the models whose engines never sleep in the resident worker (awake.json), each with its GPU share
    # (engine_overrides.json): with --two-awake, or always when all_awake
    awake: tuple[str, ...] = ()
    awake_shares: Mapping[str, float] = field(default_factory=dict, hash=False)
    # further engine settings of each awake model, written beside its share in engine_overrides.json: e.g. its own
    # tensor parallel size, its GPUs (ABISS's "cuda_visible_devices") or a speculative decoding config
    engine_extra: Mapping[str, Mapping[str, Any]] = field(default_factory=dict, hash=False)
    # the awake list applies with --resident alone (no --two-awake needed): every model of the council stays awake
    all_awake: bool = False
    # the smaller systems under test that a visitor may add to the benchmark (gateway --extra-system)
    extra_systems: tuple[str, ...] = ()
    # the sampling overrides of the council's models, a file of abiss/configs: ABISS keeps the paper's sampling values
    # in sampling.json and wants a file of their own for the models added after the paper
    sampling: str = "sampling.json"
    # the Python environment of ABISS under abiss-live on the pod, whose vLLM runs the council's models: the jobs' run.sh
    # and bench.sh call its bin/python, and worker.sh starts the worker with it (council.json names it)
    venv: str = ".venv"
    tensor_parallel_size: int = 2
    # the GPU share of every engine of a run without per-model shares: with a sleep level (below 0.9, room for the
    # sleeping engines, a few GiB each on every GPU), and without
    gpu_share_sleep: float = 0.85
    gpu_share: float = 0.9

    def keeps_awake(self, two_awake: bool) -> bool:
        """Whether the resident worker keeps the awake list's engines awake, with their own GPU shares."""
        return self.all_awake or two_awake


PAPER = Council(
    name="paper", models=MODELS,
    short_names={"gpt-oss-120b": "GPT-OSS", "Qwen3.5-122B-A10B-FP8": "Qwen3.5",
                 "NVIDIA-Nemotron-3-Super-120B-A12B-FP8": "Nemotron"},
    live_models=LIVE_MODELS, awake=AWAKE_MODELS, awake_shares=AWAKE_SHARES, all_awake=False,
    extra_systems=EXTRA_SYSTEMS, sampling="sampling.json")
# Three small models, all awake at once in the resident worker: no model sleeps or wakes between two uses. Weights per GPU
# at tensor parallel 2: Gemma 4 about 24 GiB, Qwen3.6 17.5, Inkling 2 Mini 9.5 (19 GiB in all), of about 140; each share
# leaves some 16 to 19 GiB of KV cache beside its weights, and the three take 0.74 of each GPU together. Inkling 2 Mini
# needs a vLLM nightly (0.35.0 or later), the paper's runs vLLM 0.32.0: the light council runs in an environment of its
# own, abiss-live/.venv-light (venv). At tensor parallel 4 (the booth server's four GPUs) the weights per GPU halve and
# the same shares leave more cache. No live mode (serve.sh has no recipe for them) and no smaller system (its share would
# not fit beside three awake engines). Without the resident worker the shares do not apply: a job's own ABISS call loads
# the three in turn, with sleep level 1 and the share of gpu_share_sleep each
LIGHT = Council(
    name="light", models=("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", "Inkling-2-Mini"),
    short_names={"gemma-4-26B-A4B-it": "Gemma 4", "Qwen3.6-35B-A3B-FP8": "Qwen3.6", "Inkling-2-Mini": "Inkling 2 Mini"},
    live_models=(), awake=("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", "Inkling-2-Mini"),
    awake_shares={"gemma-4-26B-A4B-it": 0.30, "Qwen3.6-35B-A3B-FP8": 0.26, "Inkling-2-Mini": 0.22}, all_awake=True,
    extra_systems=(), sampling="sampling_light.json", venv=".venv-light")
# The light council tuned for latency (4 Dec 2026): every model on one GPU at tensor parallel 1 (the pod's two GPUs have
# no P2P, so tensor parallel 2 pays a transfer between GPUs at every layer of every token), Gemma 4 and Qwen3.6 on GPU 0,
# Inkling 2 Mini, the slowest of the three in the measured runs, alone on GPU 1, and multi-token prediction (speculative
# decoding with each model's own MTP head) for Qwen3.6 (method and depth of its model card) and Inkling 2 Mini. Weights:
# Gemma 4 48 GiB in a share of 0.48 (67 GiB), Qwen3.6 35 GiB in 0.40 (56 GiB), Inkling 19 GiB in 0.60 (84 GiB)
LIGHT_FAST = dataclasses.replace(
    LIGHT, name="light-fast", tensor_parallel_size=1,
    awake_shares={"gemma-4-26B-A4B-it": 0.48, "Qwen3.6-35B-A3B-FP8": 0.40, "Inkling-2-Mini": 0.60},
    engine_extra={
        "gemma-4-26B-A4B-it": {"tensor_parallel_size": 1, "cuda_visible_devices": "0"},
        "Qwen3.6-35B-A3B-FP8": {"tensor_parallel_size": 1, "cuda_visible_devices": "0",
                                "speculative_config": {"method": "qwen3_next_mtp", "num_speculative_tokens": 2}},
        "Inkling-2-Mini": {"tensor_parallel_size": 1, "cuda_visible_devices": "1",
                           "speculative_config": {"method": "dspark", "num_speculative_tokens": 7}},
    })
# light-fast with NVIDIA Nemotron 3.5 Lightning (30B, 3B active, BF16, Mamba-2 and MoE hybrid) in place of Inkling 2 Mini,
# whose NVFP4 weights the H200 (Hopper, no FP4 tensor cores) can only emulate (candidate, 4 Dec 2026). Nemotron alone on
# GPU 1, its weights about 59 GiB in a share of 0.80 (112 GiB), with its own MTP head and the three proposed tokens of
# NVIDIA's vLLM recipe
NEMOTRON_LIGHTNING = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
LIGHT_NEMOTRON = dataclasses.replace(
    LIGHT_FAST, name="light-nemotron", models=("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", NEMOTRON_LIGHTNING),
    short_names={"gemma-4-26B-A4B-it": "Gemma 4", "Qwen3.6-35B-A3B-FP8": "Qwen3.6", NEMOTRON_LIGHTNING: "Nemotron 3.5"},
    awake=("gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", NEMOTRON_LIGHTNING),
    awake_shares={"gemma-4-26B-A4B-it": 0.48, "Qwen3.6-35B-A3B-FP8": 0.40, NEMOTRON_LIGHTNING: 0.80},
    engine_extra={
        "gemma-4-26B-A4B-it": LIGHT_FAST.engine_extra["gemma-4-26B-A4B-it"],
        "Qwen3.6-35B-A3B-FP8": LIGHT_FAST.engine_extra["Qwen3.6-35B-A3B-FP8"],
        NEMOTRON_LIGHTNING: {"tensor_parallel_size": 1, "cuda_visible_devices": "1",
                             "speculative_config": {"method": "mtp", "num_speculative_tokens": 3}},
    })
# The booth's profiles (night tests of 5 Dec 2026; light-gptoss-q is the council of the booth's runs of 5-6 Dec). light-gptoss: light-fast with gpt-oss-20b (MXFP4, about 13 GiB) in place
# of Inkling 2 Mini, alone on GPU 1, no speculative decoding. light-fast-q and light-gptoss-q: the same councils with
# Qwen3.6, the slowest of the three on GPU 0 in the measured runs, alone on GPU 0, and Gemma 4 beside the third model on
# GPU 1
GPT_OSS_20B = "gpt-oss-20b"
_GEMMA, _QWEN, _INKLING = "gemma-4-26B-A4B-it", "Qwen3.6-35B-A3B-FP8", "Inkling-2-Mini"
_QWEN_SPEC = LIGHT_FAST.engine_extra[_QWEN]["speculative_config"]
_INKLING_SPEC = LIGHT_FAST.engine_extra[_INKLING]["speculative_config"]
LIGHT_GPTOSS = dataclasses.replace(
    LIGHT_FAST, name="light-gptoss", models=(_GEMMA, _QWEN, GPT_OSS_20B),
    short_names={_GEMMA: "Gemma 4", _QWEN: "Qwen3.6", GPT_OSS_20B: "GPT-OSS-20B"},
    awake=(_GEMMA, _QWEN, GPT_OSS_20B),
    awake_shares={_GEMMA: 0.48, _QWEN: 0.40, GPT_OSS_20B: 0.60},
    engine_extra={_GEMMA: LIGHT_FAST.engine_extra[_GEMMA], _QWEN: LIGHT_FAST.engine_extra[_QWEN],
                  GPT_OSS_20B: {"tensor_parallel_size": 1, "cuda_visible_devices": "1"}})
LIGHT_FAST_Q = dataclasses.replace(
    LIGHT_FAST, name="light-fast-q",
    awake_shares={_GEMMA: 0.48, _QWEN: 0.85, _INKLING: 0.40},
    engine_extra={_GEMMA: {"tensor_parallel_size": 1, "cuda_visible_devices": "1"},
                  _QWEN: {"tensor_parallel_size": 1, "cuda_visible_devices": "0", "speculative_config": _QWEN_SPEC},
                  _INKLING: {"tensor_parallel_size": 1, "cuda_visible_devices": "1", "speculative_config": _INKLING_SPEC}})
LIGHT_GPTOSS_Q = dataclasses.replace(
    LIGHT_GPTOSS, name="light-gptoss-q",
    awake_shares={_GEMMA: 0.48, _QWEN: 0.85, GPT_OSS_20B: 0.40},
    engine_extra={_GEMMA: {"tensor_parallel_size": 1, "cuda_visible_devices": "1"},
                  _QWEN: {"tensor_parallel_size": 1, "cuda_visible_devices": "0", "speculative_config": _QWEN_SPEC},
                  GPT_OSS_20B: {"tensor_parallel_size": 1, "cuda_visible_devices": "1"}})
# light-mirror: the three families of the paper's council (GPT-OSS, Qwen, Nemotron) in small models: gpt-oss-20b and
# Qwen3.6 on GPU 0, Nemotron 3.5 Lightning alone on GPU 1 with its MTP head
LIGHT_MIRROR = dataclasses.replace(
    LIGHT_GPTOSS, name="light-mirror", models=(GPT_OSS_20B, _QWEN, NEMOTRON_LIGHTNING),
    short_names={GPT_OSS_20B: "GPT-OSS-20B", _QWEN: "Qwen3.6", NEMOTRON_LIGHTNING: "Nemotron 3.5"},
    awake=(GPT_OSS_20B, _QWEN, NEMOTRON_LIGHTNING),
    awake_shares={GPT_OSS_20B: 0.40, _QWEN: 0.48, NEMOTRON_LIGHTNING: 0.80},
    engine_extra={GPT_OSS_20B: {"tensor_parallel_size": 1, "cuda_visible_devices": "0"},
                  _QWEN: {"tensor_parallel_size": 1, "cuda_visible_devices": "0", "speculative_config": _QWEN_SPEC},
                  NEMOTRON_LIGHTNING: LIGHT_NEMOTRON.engine_extra[NEMOTRON_LIGHTNING]})
COUNCILS = {c.name: c for c in (PAPER, LIGHT, LIGHT_FAST, LIGHT_NEMOTRON, LIGHT_GPTOSS, LIGHT_FAST_Q, LIGHT_GPTOSS_Q,
                                LIGHT_MIRROR)}


def council(name: str = PAPER.name, tensor_parallel: int | None = None) -> Council:
    """The profile of a name (gateway --council), with tensor_parallel (gateway --tensor-parallel) in place of its own
    tensor parallel size when given."""
    if name not in COUNCILS:
        raise SettingsError(f"Unknown council: {name!r} (one of {', '.join(COUNCILS)})")
    c = COUNCILS[name]
    if tensor_parallel is None:
        return c
    if tensor_parallel not in TENSOR_PARALLEL_SIZES:
        raise SettingsError(f"Tensor parallel size {tensor_parallel}: one of {', '.join(map(str, TENSOR_PARALLEL_SIZES))}")
    return dataclasses.replace(c, tensor_parallel_size=tensor_parallel)


def council_of(models: Sequence[str]) -> Council | None:
    """The profile whose models these are (all of them, or one: a one-model run), None for models of no profile: the
    first such profile in COUNCILS. Profiles that share their models (light, light-fast and light-fast-q; light-gptoss
    and light-gptoss-q) differ only in engine settings; JobManager._council prefers the gateway's own profile."""
    names = set(models)
    for c in COUNCILS.values():
        if names and names <= set(c.models):
            return c
    return None


def _sampling(c: Council) -> str:
    return json.dumps(f"{POD_HOME}/abiss-live/abiss/configs/{c.sampling}")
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


def live_model_error(c: Council) -> str:
    if not c.live_models:
        return f"Live mode serves the paper's council only (the {c.name} council has no model measured behind the server)"
    return f"Live mode serves {', '.join(c.live_models)} only (the models measured behind the server)"


LIVE_MODEL_ERROR = live_model_error(PAPER)
EXTRA_PAPER_ERROR = "A smaller system is evaluated only with the paper's council (gateway --council paper)"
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
    # systems under test besides the three models (EXTRA_SYSTEMS): the benchmark only, never the council
    extra_systems: tuple[str, ...] = ()

    @staticmethod
    def mini_run(single_model: bool = False, council: Council = PAPER) -> "RunSettings":
        """single_model: the live mode's mini run, with the first model only. One subcategory of each question type
        (answerable, ambiguous, unanswerable): 9 candidates per database with the council of three (v4, 3 Dec 2026; the
        mini run had four, with Lexical Vagueness as a second ambiguous one: 12 per database). council: the gateway's
        council profile (its models)."""
        return RunSettings(
            models=council.models[:1] if single_model else council.models,
            categories=("AnswerableWithoutEvidence", "StructureAmbiguityAttachment", "MissingSchemaRelationships"),
            styles=("formal",),
            difficulties=("simple",),
        )

    def validate(self, single_model: bool = False, council: Council = PAPER) -> None:
        """single_model: the live mode (resident council server), which serves exactly one model. council: the
        gateway's council profile: the models are its own."""
        for label, values, allowed in (
            ("model", self.models, council.models),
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
        if single_model and self.models[0] not in council.live_models:
            raise SettingsError(live_model_error(council))
        twice = sorted({m for m in self.models if self.models.count(m) > 1})
        if twice:
            raise SettingsError(f"A model is named twice: {', '.join(twice)} (one model or the full council of three)")
        if len(self.models) not in (1, len(council.models)):
            raise SettingsError(COUNCIL_SIZE_ERROR)
        for e in self.extra_systems:
            if e not in EXTRA_SYSTEMS:
                raise SettingsError(f"Unknown smaller system: {e}")
        if len(set(self.extra_systems)) != len(self.extra_systems):
            raise SettingsError("A smaller system is named twice")
        if any(e not in council.extra_systems for e in self.extra_systems):
            raise SettingsError(EXTRA_PAPER_ERROR)
        if self.extra_systems and (single_model or tuple(self.models) != council.models):
            raise SettingsError(EXTRA_COUNCIL_ERROR)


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


def protocol_toml(s: RunSettings, db_id: str | Sequence[str], council: Council = PAPER) -> str:
    """db_id: the database, or the databases of a collection (one ABISS call with all of them). council: the profile of
    the run's models (their sampling overrides)."""
    ids = db_list(db_id)
    s.validate(council=council)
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
        f"sampling_overrides = {_sampling(council)}",
        "",
    ])


def engine_overrides_json(council: Council = PAPER) -> str:
    """abiss-live/worker/engine_overrides.json of the awake list (--two-awake, or a council whose models all stay awake):
    each model's GPU share (ABISS --engine_overrides)."""
    return json.dumps({m: {"gpu_memory_utilization": v, **council.engine_extra.get(m, {})}
                       for m, v in council.awake_shares.items()}, indent=1)


def machine_toml(job_dir: str, pod_home: str = POD_HOME, sleep: bool = True, two_awake: bool = False,
                 council: Council = PAPER) -> str:
    """job_dir is relative to the pod home, e.g. abiss-live/jobs/<job_id>. sleep: vLLM sleep level 1 for every engine (the
    in-process council; a council behind the resident server loads no engine): a model that sleeps keeps its weights in
    pinned host memory, so its next use wakes it in seconds instead of loading it again (~4 min each). The three models
    hold about 440 GiB of host memory asleep (ABISS docs/REPRODUCIBILITY.md): the pod's container has 512 GiB since
    2 Dec 2026 (256 GiB before, when no sleep level was set). Measured on DataHealth_DBs: notes/runs/sleep1-datahealth.

    two_awake: the engines take their GPU shares from engine_overrides.json (the resident worker's awake list: with
    --two-awake, or always with a council whose models all stay awake, Council.keeps_awake). council: the tensor
    parallel size and the GPU shares of the gateway's council profile."""
    gpu = f"gpu_memory_utilization = {council.gpu_share_sleep if sleep else council.gpu_share}"
    if sleep and two_awake:
        # the shares per model (a run-wide gpu_memory_utilization would replace them: ABISS get_engine_kwargs)
        gpu = f"engine_overrides = {json.dumps(f'{pod_home}/{WORKER_DIR}/engine_overrides.json')}"
    lines = [
        f"models_dir = {json.dumps(f'{pod_home}/abiss-live/models')}",
        "",
        "[databases]",
        f"uploaded = {json.dumps(f'{pod_home}/{job_dir}/db')}",
        "",
        "[generation]",
        f"tensor_parallel_size = {council.tensor_parallel_size}",
        # with a sleep level, a GPU share below 0.9 leaves room for the sleeping engines (a few GiB each on every GPU)
        gpu,
        *(["sleep_level = 1"] if sleep else []),
        "verbose = true",
        "",
        "[benchmark]",
        f"tensor_parallel_size = {council.tensor_parallel_size}",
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


def benchmark_toml(models: Sequence[str] | None = None, council: Council = PAPER) -> str:
    """The protocol of the benchmark of a job: ABISS configs/paper/benchmark_*.toml (the paper's three-model simulated
    user, the four category uses, three clarification turns, the same budgets and seed), on the uploaded databases and
    without the balancing of the paper's pool (every accepted question of the upload is benchmarked). models: the
    simulated user, the council's models by default; council: the profile of the job's models (their sampling)."""
    models = council.models if models is None else models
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
        f"sampling_overrides = {_sampling(council)}",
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

# Before the ABISS call (both backends): the commit of abiss into the run (the export README names it; a
# non-git checkout leaves no file), and the call itself under timeout(1). --foreground keeps python in run.sh's process
# group, which Pod.stop ends (without it, timeout moves itself and python to a group of their own); exit code 124
_COMMIT = """git -C "$ABISS_HOME/abiss" rev-parse HEAD > "$RUN/abiss_commit.txt" 2> /dev/null || rm -f "$RUN/abiss_commit.txt"
"""


def _limited(seconds: int) -> str:
    return f'timeout --foreground -k 60 "${{ABISS_JOB_TIMEOUT_S:-{seconds}}}" '


def _dbs(db_ids: list[str]) -> tuple[str, str, str]:
    """What run.sh says of its databases: the text of its header, the --db_ids arguments, and the checkpoint folder of
    the ABISS call (one database: intermediate/<db>; a collection: intermediate/, where ABISS mixes their checkpoints)."""
    if len(db_ids) == 1:
        return f"database {db_ids[0]}", db_ids[0], f"$RUN/intermediate/{db_ids[0]}"
    return f"databases {', '.join(db_ids)} (a collection, one ABISS call)", " ".join(db_ids), "$RUN/intermediate"


def _in_process_script(job_id: str, db_ids: str | list[str], limits: bool = True, council: Council = PAPER) -> str:
    """limits: the commit record and the time limit of the ABISS call; False gives the run.sh of before them. council:
    the profile of the job's models (its Python environment)."""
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

{commit}cd "$ABISS_HOME/abiss"
{timeout}"$ABISS_HOME/{council.venv}/bin/python" do_question_generation.py \\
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

{commit}cd "$ABISS_HOME/abiss"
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
               limits: bool = True, council: Council = PAPER) -> str:
    """The job's run.sh. db_id: the database, or the databases of a collection (one ABISS call, --db_ids with all of
    them). backend BACKEND_SERVER needs the one model of the council (one of MODELS). limits=False: the generated
    run.sh of before the commit record and the time limit (to recognise a job of an older jobs.json). council: the
    profile of the job's models, in process (the live mode serves the paper's council only)."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    if backend == BACKEND_IN_PROCESS:
        return _in_process_script(job_id, ids, limits, council)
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


def _systems(models: Sequence[str], extras: Sequence[str], council: Council = PAPER) -> list[str]:
    """The systems under test of a benchmark: the council's models, then the smaller systems that the visitor added."""
    for m in models:
        if m not in council.models:
            raise SettingsError(f"Unknown model for the benchmark: {m!r}")
    for e in extras:
        if e not in council.extra_systems:
            raise SettingsError(f"Unknown smaller system for the benchmark: {e!r}")
    return [*models, *extras]


def bench_script(job_id: str, db_id: str | Sequence[str], attempt: int, models: Sequence[str] | None = None,
                 extras: Sequence[str] = (), council: Council = PAPER) -> str:
    """bench<attempt>/bench.sh: the three systems under test (the council's own models, as in the demo's stored runs) in
    dialogue with the three-model simulated user on the accepted questions of the job's generation, in the four
    category modes (benchmark_toml); extras: smaller systems under test after them (EXTRA_SYSTEMS). models: the
    council's by default."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    tested = _systems(council.models if models is None else models, extras, council)
    folder = bench_dir(attempt)
    systems = " ".join(f'"$ABISS_HOME/models/{m}"' for m in tested)
    outputs = " ".join(f'"$BENCH/results/{m}.json"' for m in tested)
    return f"""#!/bin/bash
# ABISS demo job {job_id}: benchmark (attempt {attempt}) of {', '.join(tested)} on the accepted questions of its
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

{_COMMIT.replace('$RUN/abiss_commit.txt', '$BENCH/abiss_commit.txt')}cd "$ABISS_HOME/abiss"
{_limited(BENCH_TIMEOUT_S)}"$ABISS_HOME/{council.venv}/bin/python" do_interaction.py \\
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


# The benchmark that a resident run.sh starts by itself as soon as its generation ends (manager: a chained job): attempt 1,
# whose bench.sh and benchmark.toml the gateway sends with the job. run.sh then ends its status.json as
# {"phase": "finished", "exit_code": 0, "chained": "bench1"} and becomes bench1/bench.sh (exec), so that the worker starts
# the benchmark about a second after the generation, while the gateway imports the questions, instead of after the
# gateway's round trip (its poll, the import, the sending and the start of bench.sh: about 50 s through the bridge)
CHAINED_ATTEMPT = 1

_CHAIN = """
# The benchmark follows at once when the gateway sent it with the job (bench1/bench.sh) and the generation passed the
# gateway's own checks: exit code 0, ABISS's end event "finished" last in usage.jsonl (manager._generation_finished), and
# questions.json a list with a question in it (manager.accepted_questions); otherwise run.sh ends here, as before. exec
# keeps the process, so run/pid stays the handle on the job's group: a cancel stops the benchmark as it stops run.sh
generation_ok() {
    grep -E '"event": *"end"' "$JOB/run/usage.jsonl" 2> /dev/null | tail -n 1 | grep -qE '"outcome": *"finished"' \\
        || return 1
    local first
    first="$(head -c 4096 "$JOB/run/questions/questions.json" 2> /dev/null | tr -d ' \\t\\r\\n' | head -c 2 || true)"
    case "$first" in '['?) [ "$first" != '[]' ] ;; *) return 1 ;; esac
}
if [ "${code:-1}" = 0 ] && [ -f "$JOB/bench1/bench.sh" ] && [ ! -e "$JOB/bench1/launched" ] && generation_ok; then
    trap - EXIT HUP INT TERM
    date +%s > "$JOB/bench1/launched"
    printf '{"phase": "finished", "exit_code": 0, "chained": "bench1"}\\n' > "$JOB/status.json"
    exec bash "$JOB/bench1/bench.sh"
fi
"""


def _resident_script(job_id: str, name: str, header: str, status_file: str, request: str, timeout_s: int,
                     prepare: str, commit_file: str, after: str = "") -> str:
    """The body of a run.sh or bench.sh that hands its ABISS call to the worker. name: the request's name (unique per job
    and attempt); status_file: its status.json; request: the request's JSON; prepare: the folders to create; after: what
    runs once the outcome is in ($code, $error), before the script exits with its code."""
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

git -C "$ABISS_HOME/abiss" rev-parse HEAD > "{commit_file}" 2> /dev/null || rm -f "{commit_file}"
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
    sleep 1
done
FINISHED=1
code="$(sed -n 's/.*"exit_code": *\\(-\\{{0,1\\}}[0-9][0-9]*\\).*/\\1/p' "$DONE" | head -n 1)"
error="$(sed -n 's/.*"error": *"\\([^"]*\\)".*/\\1/p' "$DONE" | head -n 1)"
rm -f "$DONE"
if [ -n "$error" ]; then echo "ABISS: $error" >&2; fi
{after}exit "${{code:-1}}"
"""


def resident_run_script(job_id: str, db_id: str | Sequence[str], pod_home: str = POD_HOME) -> str:
    """run.sh of a job whose generation runs in the resident worker (the paper's three-model council, in process). When
    the gateway sent bench1/bench.sh with the job, it becomes that script once the generation ends well (_CHAIN)."""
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
        f'mkdir -p "$JOB/run/logs" "$JOB/run/questions" "{inter}"', "$JOB/run/abiss_commit.txt", after=_CHAIN)


def resident_bench_script(job_id: str, db_id: str | Sequence[str], attempt: int, models: Sequence[str] | None = None,
                          pod_home: str = POD_HOME, extras: Sequence[str] = (), council: Council = PAPER) -> str:
    """bench<attempt>/bench.sh of a job whose benchmark runs in the resident worker (bench_script's protocol). It runs
    from the job folder as bench<attempt>/bench.sh, like bench_script's."""
    check_id("job_id", job_id)
    ids = db_list(db_id)
    models = _systems(council.models if models is None else models, extras, council)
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


def worker_machine_toml(pod_home: str = POD_HOME, two_awake: bool = False, council: Council = PAPER) -> str:
    """abiss-live/worker/machine.toml: the engine settings of the worker's warm-up, those of the jobs' [benchmark]
    section (machine_toml), so that the warm-up's engines are the ones that the jobs' calls look up."""
    return machine_toml(WORKER_DIR, pod_home, sleep=True, two_awake=two_awake, council=council)


def worker_council_json(council: Council = PAPER) -> str:
    """abiss-live/worker/council.json: the models that the worker warms up (worker.py reads it), the smaller systems
    that it warms too when their folder is on the pod, and the Python environment that worker.sh starts it with (one
    key per line: worker.sh reads "venv" with sed)."""
    return json.dumps({"council": council.name, "models": list(council.models),
                       "extra_models": list(council.extra_systems), "venv": council.venv}, indent=1)


def worker_settings(pod_home: str = POD_HOME, awake: bool = False, council: Council = PAPER) -> list[tuple[str, str]]:
    """The files of abiss-live/worker that the warm-up depends on, as the gateway (JobManager.send_worker) and worker_ctl
    send them: (name, text). awake: the council's awake list applies (Council.keeps_awake): the engines take their own
    GPU shares, and those of the list never sleep. worker.sh starts the worker again when one of them changes under a
    running worker (another council, other shares), so that a job never meets a worker warmed for other settings."""
    return [("machine.toml", worker_machine_toml(pod_home, awake, council)),
            ("engine_overrides.json", engine_overrides_json(council)),
            ("awake.json", json.dumps(list(council.awake) if awake else [])),
            ("council.json", worker_council_json(council))]
