"""A server on this machine for the tests of the API backends, and replies in each API's shape.

Each test gives a function that maps a request's payload to an HTTP status and a body, and
reads the paths, payloads and headers that the server received. The reply builders write the
bodies of an OpenAI-compatible chat completion, of OpenAI's Responses API and of Anthropic's
Messages API, with the fields that the backends read. Their shapes come from the providers'
documentation and the SDKs' response types (openai 3.46.0, anthropic 2.6.0), not from a live
request.

The provider backends send their requests through the openai and anthropic SDKs, whose
base_url points here, so the tests exercise the SDKs' own request path. The openai SDK takes
the root with /v1 (url), the anthropic SDK the root without it (root), because it appends
/v1/messages. An error reply carries "retry-after-ms: 1", so that an SDK's retry waits one
millisecond instead of its own growing wait. provider_sdk_or_skip skips a test whose SDK is
not installed.
"""
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
from types import ModuleType

import pytest

from agents.prompts.system_response_prompt import SystemAction


def provider_sdk_or_skip(provider: str) -> ModuleType:
    """The provider's SDK, or a skip with the reason why the backend cannot use it (absent or too old)."""
    from models.model_provider_api import load_sdk
    try:
        return load_sdk(provider)
    except ValueError as error:
        pytest.skip(f"needs the {provider} SDK of requirements-api.txt: {error}")


def completion(content: str | None, finish: str = "stop", prompt_tokens: int = 100, completion_tokens: int = 20,
               **message: object) -> dict:
    """A chat completion with one choice, its usage numbers and any further message fields, such as refusal."""
    return {"id": "chatcmpl-1", "choices": [{"finish_reason": finish, "message": {"content": content, **message}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "prompt_tokens_details": {"cached_tokens": 60}}}


def openai_response(text: str | None, status: str = "completed", reason: str | None = None,
                    summary: str | None = "I compare the columns.", reasoning_tokens: int = 40,
                    refusal: str | None = None) -> dict:
    """A response of OpenAI's Responses API: a reasoning item with its summary, then the message.

    With reasoning_tokens 0 and no summary, the response has no reasoning item, as from a
    model without reasoning.
    """
    output: list[dict] = []
    if summary is not None or reasoning_tokens:
        output.append({"id": "rs_1", "type": "reasoning",
                       "summary": [{"type": "summary_text", "text": summary}] if summary is not None else []})
    content: list[dict] = []
    if text is not None:
        content.append({"type": "output_text", "text": text, "annotations": []})
    if refusal is not None:
        content.append({"type": "refusal", "refusal": refusal})
    if content:
        output.append({"id": "msg_1", "type": "message", "role": "assistant",
                       "status": "completed" if status == "completed" else "incomplete", "content": content})
    return {"id": "resp_1", "object": "response", "status": status,
            "incomplete_details": {"reason": reason} if reason else None, "output": output,
            "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 60},
                      "output_tokens": 70, "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                      "total_tokens": 170}}


def anthropic_message(text: str | None, stop_reason: str = "end_turn", thinking: str | None = "I compare the columns.",
                      stop_details: dict | None = None, thinking_tokens: int | None = 50) -> dict:
    """A response of Anthropic's Messages API: a thinking block with its summary, then the text block.

    With thinking None, the response has no thinking block, as when the model did not think.
    With thinking_tokens None, the usage has no output_tokens_details, as from a model that
    does not report them.
    """
    content: list[dict] = []
    if thinking is not None:
        content.append({"type": "thinking", "thinking": thinking, "signature": "c2lnbmF0dXJl"})
    if text is not None:
        content.append({"type": "text", "text": text})
    usage: dict = {"input_tokens": 70, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 30,
                   "output_tokens": 90}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    return {"id": "msg_01", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": content,
            "stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details, "usage": usage}


class _QuietServer(ThreadingHTTPServer):
    """A server that prints no traceback when a client that timed out has closed its socket before the reply."""

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


class ChatServer:
    """A server whose reply to each POST request comes from reply(payload) -> (status, body), whatever the path.

    Attributes:
        url: The API root with /v1, for the generic backend and the openai SDK.
        root: The API root without /v1, for the anthropic SDK.
    """

    def __init__(self, reply: Callable[[dict], tuple[int, dict | str]]):
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.paths: list[str] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(payload)
                server.headers.append(dict(self.headers))
                server.paths.append(self.path)
                status, body = reply(payload)
                data = (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                if status >= 400:
                    # An SDK honors the wait that the server asks for before a retry
                    self.send_header("retry-after-ms", "1")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.root = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.url = self.root + "/v1"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def serve():
    """Start ChatServers that reply as the test scripts them, and close them after the test."""
    servers: list[ChatServer] = []

    def start(reply):
        servers.append(ChatServer(reply))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def ask_model(model, constraint=SystemAction, prompts=("the prompt",)):
    """Ask a model behind a server for one answer per prompt, inside the systems' log tag."""
    with model.log_tag("system_response"):
        model.init()
        try:
            return model.answer_batch(list(prompts), [constraint] * len(prompts))
        finally:
            model.close()
