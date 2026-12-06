"""What the API backends share: the server settings, an HTTP client and the output schemas.

Three backends send a tested system's or a council member's requests to a server instead of a
local vLLM engine (models/api_backends.py picks one with --system_backend or --council_backend):
the generic OpenAI-compatible backend (models/model_openai_compatible.py) and the two provider
backends for OpenAI's Responses API and Anthropic's Messages API (models/model_provider_api.py).
They share:

- APIConfig: where the requests go and how they are sent;
- map_concurrently: the requests of one batch, a few at a time, in the batch's order;
- server_schema and provider_schema: the JSON schema that a server's structured output receives;
- is_context_error: the words of an error reply that mark a request longer than the context.

APIClient, the HTTP client of the standard library below, serves the generic backend. The
provider backends send their requests through the providers' SDKs instead, which retry and
time out as APIConfig says.

The API key is read from the environment variable that --api_key_env names, when the model
is initialized. It goes only into the request's authentication header: never into a record,
a log, a trace line or an error message, and it is sent only over https or to this machine.
APIClient never follows a redirect, which could forward it. A server error is retried up to
max_retries times (HTTP 408, 409, 429, 5xx, timeouts and broken connections), because it is
not the model's answer. When the retries run out, or the server refuses the request for any
other reason, the run stops, as it does after an engine error. A request that does not fit
the model's context stops the run too.
"""
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import http.client
import json
import os
import random
import re
import time
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Any, TypeVar
import urllib.error
import urllib.parse
import urllib.request

from pydantic import BaseModel


TOKEN_LIMIT_PARAMETERS: tuple[str, ...] = ("max_tokens", "max_completion_tokens")
STRUCTURED_OUTPUTS: tuple[str, ...] = ("json_schema", "json_object")
# HTTP statuses of a server that may answer on a later try; 529 is Anthropic's "overloaded"
RETRYABLE_STATUSES: frozenset[int] = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
# Words of a server's error body that mark a request longer than the model's context
_CONTEXT_ERROR = re.compile(r"context[_ ]length|context window|maximum context|too many tokens|prompt is too long",
                            re.IGNORECASE)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# How many characters of a server's error body an error message keeps
_ERROR_BODY_CHARS = 1000
# The longest wait before a retry that a server's Retry-After may ask for; a longer one is cut
MAX_SERVER_WAIT_SECONDS = 300.0


@dataclass(frozen=True)
class APIConfig:
    """Where and how the requests of a model behind an API are sent.

    Attributes:
        base_url: The API root, such as https://api.openai.com/v1 or http://localhost:8000/v1.
            Each backend appends its endpoint, such as /chat/completions; the anthropic SDK
            appends /v1/messages, so its root is https://api.anthropic.com.
        api_key_env: The name of the environment variable that holds the API key, or None for
            a server without one. The key itself is never stored here.
        timeout_seconds: The time limit of one HTTP request.
        max_retries: Retries of a request after a server or connection error.
        max_concurrency: Requests in flight at once.
        token_limit_parameter: The generic backend's request field of the token limit:
            "max_tokens", which every server reads, or "max_completion_tokens".
        structured_output: The generic backend's copy format: "json_schema" (the request's
            schema) or "json_object" (any JSON object), for servers that refuse a schema whose
            root is a union, as the tested systems' one-action format is.
    """
    base_url: str
    api_key_env: str | None = None
    timeout_seconds: float = 600.0
    max_retries: int = 3
    max_concurrency: int = 8
    token_limit_parameter: str = "max_tokens"
    structured_output: str = "json_schema"

    def __post_init__(self) -> None:
        url = urllib.parse.urlsplit(self.base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError(f"--api_base_url must be an http or https URL, got '{self.base_url}'.")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("--api_base_url must hold no credentials, query or fragment; the key comes from "
                             "the variable that --api_key_env names.")
        if self.api_key_env is not None:
            if not _ENV_NAME.fullmatch(self.api_key_env):
                raise ValueError("--api_key_env must name an environment variable, not hold a key.")
            if url.scheme != "https" and url.hostname not in _LOCAL_HOSTS:
                raise ValueError(f"An API key is sent only over https or to this machine, not to "
                                 f"{url.scheme}://{url.hostname}.")
        if self.timeout_seconds <= 0 or self.max_retries < 0 or self.max_concurrency < 1:
            raise ValueError("--api_timeout must be positive, --api_max_retries at least 0 and "
                             "--api_max_concurrency at least 1.")
        if self.token_limit_parameter not in TOKEN_LIMIT_PARAMETERS:
            raise ValueError(f"--api_token_limit_parameter must be one of {TOKEN_LIMIT_PARAMETERS}.")
        if self.structured_output not in STRUCTURED_OUTPUTS:
            raise ValueError(f"--api_structured_output must be one of {STRUCTURED_OUTPUTS}.")


def is_context_error(text: str) -> bool:
    """True when a server's error reply says that the request does not fit the model's context."""
    return bool(_CONTEXT_ERROR.search(text))


def read_api_key(api_key_env: str) -> str:
    """The key in the environment variable that --api_key_env names, without surrounding spaces.

    Raises:
        ValueError: If the variable is unset or empty.
    """
    key = os.environ.get(api_key_env, "").strip()
    if not key:
        raise ValueError(f"The environment variable {api_key_env} that --api_key_env names is not set or empty.")
    return key


def redact(text: str, key: str | None) -> str:
    """The text with the key replaced, for any message that could hold a server's echo of it."""
    return text.replace(key, "[REDACTED]") if key else text


def check_key_variable(api_key_env: str | None) -> None:
    """Stop before any model loads when the variable that --api_key_env names is not set.

    Raises:
        ValueError: If the variable is unset or empty.
    """
    if api_key_env is not None and _ENV_NAME.fullmatch(api_key_env):
        read_api_key(api_key_env)


def server_wait_seconds(headers: Any) -> float | None:
    """The wait that a server asks for before the next try, in seconds, or None when it asks for none.

    It reads retry-after-ms, which OpenAI's servers send, then Retry-After, as seconds or as an
    HTTP date. A wait longer than MAX_SERVER_WAIT_SECONDS is cut to it.
    """
    if headers is None:
        return None
    seconds: float | None = None
    milliseconds = headers.get("retry-after-ms")
    if milliseconds:
        try:
            seconds = float(milliseconds) / 1000.0
        except ValueError:
            seconds = None
    value = headers.get("Retry-After")
    if seconds is None and value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError):
                seconds = None
    if seconds is None:
        return None
    return min(max(seconds, 0.0), MAX_SERVER_WAIT_SECONDS)


def backoff_seconds(attempt: int) -> float:
    """The wait before try attempt + 1 when the server asks for none: 2, 4, 8 ... seconds, at most 30,
    each lengthened by up to half at random, so that parallel requests do not retry together."""
    return min(2.0 ** attempt, 30.0) * (1.0 + random.random() / 2.0)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A redirect would send the authentication header to another address
        return None


def bearer_header(key: str) -> dict[str, str]:
    """The authentication header of OpenAI's API and of OpenAI-compatible servers."""
    return {"Authorization": "Bearer " + key}


class APIClient:
    """Sends one model's JSON requests to one server, with the key in one header and retries after server errors.

    open() reads the key from its variable, and close() forgets it, as a model's init and
    close load and unload an engine.
    """

    def __init__(self, config: APIConfig, model_name: str,
                 auth_header: Callable[[str], dict[str, str]] = bearer_header,
                 headers: dict[str, str] | None = None):
        """
        Args:
            config: The server settings.
            model_name: The model's name on the server, for error messages.
            auth_header: Builds the authentication header from the key.
            headers: Further headers of every request, such as an API version. They must not
                hold a key.
        """
        self.config: APIConfig = config
        self.model_name: str = model_name
        self._auth_header = auth_header
        self._headers: dict[str, str] = dict(headers or {})
        self._api_key: str | None = None
        self._opener: urllib.request.OpenerDirector | None = None
        # Replaced in tests, so that a retry does not wait
        self.sleep: Callable[[float], None] = time.sleep

    def open(self) -> None:
        """Read the key and prepare the connection.

        Raises:
            ValueError: If the variable that --api_key_env names is not set.
        """
        if self.config.api_key_env is not None:
            self._api_key = read_api_key(self.config.api_key_env)
        self._opener = urllib.request.build_opener(_NoRedirect())

    def close(self) -> None:
        self._api_key = None
        self._opener = None

    def redact(self, text: str) -> str:
        """The text with the key replaced, for any message that could hold a server's echo of it."""
        return redact(text, self._api_key)

    def post(self, path: str, payload: dict[str, Any], stage: str | None) -> tuple[Any, float]:
        """Send one request to <base_url><path>, retrying server and connection errors.

        Args:
            path: The endpoint, such as "/chat/completions".
            payload: The request's JSON body.
            stage: The pipeline stage, for error messages.

        Returns:
            The reply's JSON body and the request's time in seconds.

        Raises:
            ValueError: If the server says that the request does not fit the context.
            RuntimeError: If the server refuses the request, or still fails after the retries.
        """
        assert self._opener is not None, "open() must run before a request."
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", **self._headers}
        if self._api_key:
            headers.update(self._auth_header(self._api_key))
        url = self.config.base_url.rstrip("/") + path
        problem = ""
        # The wait that the server asked for with its last error, if any
        server_wait: float | None = None
        for attempt in range(self.config.max_retries + 1):
            if attempt:
                self.sleep(server_wait if server_wait is not None else backoff_seconds(attempt))
            server_wait = None
            start = time.perf_counter()
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with self._opener.open(request, timeout=self.config.timeout_seconds) as response:
                    body = json.loads(response.read().decode("utf-8"))
                return body, time.perf_counter() - start
            except urllib.error.HTTPError as error:
                with error:
                    text = self.redact(error.read().decode("utf-8", errors="replace"))[:_ERROR_BODY_CHARS]
                if error.code == 400 and is_context_error(text):
                    raise ValueError(
                        f"Stage '{stage}': a request for {self.model_name} does not fit its context "
                        f"(HTTP 400: {text}). A request that does not fit is never skipped or retried, so the "
                        f"run stops.") from None
                problem = f"HTTP {error.code}: {text}"
                server_wait = server_wait_seconds(error.headers)
                if error.code not in RETRYABLE_STATUSES:
                    raise RuntimeError(f"The server refused a request for {self.model_name} ({problem}). "
                                       f"Check --api_base_url, --api_key_env, the sampling values and, "
                                       f"for a provider's API, the reasoning settings.") from None
            except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as error:
                problem = self.redact(f"{type(error).__name__}: {error}")
        raise RuntimeError(f"A request for {self.model_name} failed {self.config.max_retries + 1} times; the last "
                           f"error was {problem}. The run stops, as after an engine error.")


_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def map_concurrently(function: Callable[[_Item], _Result], items: Sequence[_Item],
                     max_concurrency: int) -> list[_Result]:
    """Apply function to every item, max_concurrency at a time, and return the results in the items' order.

    The first error stops the batch: the requests not yet sent are cancelled, and the error
    propagates unchanged.
    """
    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futures = [pool.submit(function, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def sample_requests(prompt_count: int, n: int, retry_index: int,
                    sample_index: int | None) -> list[tuple[int, int, int]]:
    """The requests of one batch as (prompt index, sample index, seed offset), in the order of the answers.

    A server answers one sample per request, so a prompt with n samples is n requests: all n
    of them, or only sample_index on a retry. Sample i of try r takes the seed offset r * n + i,
    the rule of Model.answer_batch.
    """
    samples = range(n) if sample_index is None else (sample_index,)
    return [(prompt, sample, retry_index * n + sample) for prompt in range(prompt_count) for sample in samples]


def schema_name(constraint: type[BaseModel]) -> str:
    """The format's name as OpenAI's json_schema format needs it: letters, digits, _ and -, at most 64 characters."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", constraint.__name__)[:64]


def server_schema(constraint: type[BaseModel]) -> dict[str, Any]:
    """The constraint's JSON schema for a server's structured output, without descriptions, titles or defaults.

    Every object lists all of its properties as required and allows no other property, which
    strict structured outputs need; a field that may be null stays nullable. A property named
    like a schema keyword, such as "description", is kept. Descriptions and titles are dropped,
    so the server sees only the prompt's text; pydantic would otherwise turn the format classes'
    docstrings into descriptions.
    """
    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return [visit(item) for item in node]
        if not isinstance(node, dict):
            return node
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("description", "title", "default"):
                continue
            if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
                cleaned[key] = {name: visit(sub) for name, sub in value.items()}
            else:
                cleaned[key] = visit(value)
        # Only an object that lists its properties is closed: a dict field (free keys) keeps its value schema
        if cleaned.get("type") == "object" and "properties" in cleaned:
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(cleaned.get("properties", {}))
        return cleaned

    return visit(deepcopy(constraint.model_json_schema()))


# Constraint keywords that Anthropic's structured outputs refuse (numbers, string lengths and
# array sizes). provider_schema leaves them out; the stated-answer rule still checks every
# answer against the format itself, so no constraint is lost
_UNSUPPORTED_CONSTRAINTS: frozenset[str] = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
    "minItems", "maxItems", "uniqueItems", "minProperties", "maxProperties",
})
_NULL: dict[str, str] = {"type": "null"}


def _without_unsupported(node: Any) -> Any:
    """The schema without the keywords of _UNSUPPORTED_CONSTRAINTS; a property with such a name is kept."""
    if isinstance(node, list):
        return [_without_unsupported(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in ("properties", "$defs") and isinstance(value, dict):
            cleaned[key] = {name: _without_unsupported(sub) for name, sub in value.items()}
        elif key not in _UNSUPPORTED_CONSTRAINTS:
            cleaned[key] = _without_unsupported(value)
    return cleaned


def _resolve(node: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    """The schema that a local reference such as {"$ref": "#/$defs/Name"} points to, or the node itself."""
    reference = node.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/$defs/"):
        return definitions[reference[len("#/$defs/"):]]
    return node


def provider_schema(constraint: type[BaseModel]) -> dict[str, Any]:
    """The constraint's schema for the strict structured outputs of OpenAI's and Anthropic's APIs.

    It is server_schema, so every object requires all of its properties and allows no other
    one, which OpenAI's strict mode and Anthropic's structured outputs both need, and no
    description, title or default reaches the model. Two more changes make it valid for both
    providers:

    - The root is an object. OpenAI refuses a union at the root, and the tested systems'
      one-action formats are unions of objects that share their fields. Such a union becomes
      one object with every field of its branches, in the template's order, each allowing any
      of the branches' types for it (text or null for an action field) and null where a branch
      lacks it. That is the JSON object that the prompt's template shows. The object accepts
      answers that the union refuses, such as no action or two actions, and the stated-answer
      rule refuses those after decoding, against the format itself.
    - The keywords in _UNSUPPORTED_CONSTRAINTS are left out, because Anthropic refuses them.
      The stated-answer rule checks them after decoding. No format of this code base has one.

    Raises:
        ValueError: If the root is a union whose branches are not all objects, which no
            format of this code base is.
    """
    schema = _without_unsupported(server_schema(constraint))
    branches = schema.get("anyOf") or schema.get("oneOf")
    if schema.get("type") == "object" or not branches:
        return schema
    definitions: dict[str, Any] = schema.get("$defs", {})
    objects = [_resolve(branch, definitions) for branch in branches]
    if not all(obj.get("type") == "object" for obj in objects):
        raise ValueError(f"{constraint.__name__}: a union at the root of a format must hold only objects.")
    options: dict[str, list[Any]] = {}
    for obj in objects:
        for name, sub in obj.get("properties", {}).items():
            if sub not in options.setdefault(name, []):
                options[name].append(sub)
    for name, kinds in options.items():
        if not all(name in obj.get("properties", {}) for obj in objects) and _NULL not in kinds:
            kinds.append(_NULL)
        # Null last, so that each field reads as "its type, or null"
        kinds.sort(key=lambda kind: kind == _NULL)
    merged: dict[str, Any] = {
        "type": "object",
        "properties": {name: kinds[0] if len(kinds) == 1 else {"anyOf": kinds} for name, kinds in options.items()},
        "required": list(options),
        "additionalProperties": False,
    }
    # Definitions stay only when a property still refers to one
    if definitions and "$ref" in json.dumps(merged["properties"]):
        merged["$defs"] = definitions
    return merged
