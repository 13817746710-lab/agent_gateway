#!/usr/bin/env python3
"""End-to-end smoke test for the standalone LLM Gateway (stdlib only).

Starts a tiny fake OpenAI-compatible upstream in a background thread, then
launches ``run.py`` in a subprocess with a temporary config/data directory and
exercises the nine responsibilities over real HTTP:

health -> auth/credential isolation -> model catalog -> chat/responses ->
streaming/checkpoint -> structured output repair/422 -> prompt versions and
injection -> usage ledger/privacy -> admin routes -> unified errors.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Local requests must bypass any proxy configured in the environment.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

GATEWAY_KEY = "smoke-gateway-key"
UPSTREAM_KEY = "smoke-upstream-secret"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _request(method: str, url: str, body=None, headers: dict[str, str] | None = None):
    data = None
    req_headers = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with _OPENER.open(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers), raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, dict(exc.headers), raw


def _json(method: str, url: str, body=None, headers: dict[str, str] | None = None):
    status, resp_headers, raw = _request(method, url, body, headers)
    try:
        parsed = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        parsed = raw
    return status, resp_headers, parsed


def _wait_until(predicate, timeout: float = 20.0, interval: float = 0.2) -> None:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            if predicate():
                return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        time.sleep(interval)
    raise AssertionError(f"Timed out waiting for condition (last error: {last_error})")


# ---------------------------------------------------------------------------
# Fake OpenAI-compatible upstream
# ---------------------------------------------------------------------------


def _last_user_text(body: dict) -> str:
    messages = body.get("messages") or []
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _first_system_text(body: dict) -> str:
    for message in body.get("messages") or []:
        if isinstance(message, dict) and message.get("role") in ("system", "developer"):
            return str(message.get("content") or "")
    return ""


def _has_repair_instruction(body: dict) -> bool:
    for message in body.get("messages") or []:
        if isinstance(message, dict) and "failed JSON Schema validation" in str(message.get("content") or ""):
            return True
    if isinstance(body.get("input"), list):
        for item in body["input"]:
            if isinstance(item, dict) and "failed JSON Schema validation" in str(item.get("content") or ""):
                return True
    return False


class FakeUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return None

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_sse(self, chunks: list[bytes]) -> None:
        raw = b"".join(chunks)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            body = {}
        if self.headers.get("Authorization") != f"Bearer {UPSTREAM_KEY}":
            self._send_json(401, {"error": {"message": "bad upstream key"}})
            return
        if self.path not in ("/v1/chat/completions", "/v1/responses"):
            self._send_json(404, {"error": {"message": "unknown path"}})
            return
        if body.get("model") == "bad-model":
            self._send_json(400, {"error": {"message": "bad model request"}})
            return
        if body.get("stream"):
            chunks = [
                b'data: {"id":"s1","choices":[{"index":0,"delta":{"content":"Hello "},"finish_reason":null}]}\n\n',
                b'data: {"id":"s1","choices":[{"index":0,"delta":{"content":"stream"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n',
                b"data: [DONE]\n\n",
            ]
            self._send_sse(chunks)
            return
        if self.path == "/v1/chat/completions":
            last_user = _last_user_text(body)
            system = _first_system_text(body)
            response_format = body.get("response_format") or {}
            if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
                content = '{"answer": 42}' if _has_repair_instruction(body) else "not-json"
            elif system:
                content = f"system={system};user={last_user}"
            else:
                content = f"echo:{last_user}"
            self._send_json(
                200,
                {
                    "id": "chatcmpl-smoke",
                    "object": "chat.completion",
                    "model": body.get("model"),
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            )
            return
        raw_input = body.get("input")
        text = raw_input if isinstance(raw_input, str) else json.dumps(raw_input, ensure_ascii=False)
        self._send_json(
            200,
            {
                "id": "resp_smoke",
                "object": "response",
                "output_text": f"responses:{text}",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": f"responses:{text}"}]}],
                "usage": {"input_tokens": 6, "output_tokens": 3, "total_tokens": 9},
            },
        )


def _start_fake_upstream() -> tuple[ThreadingHTTPServer, int]:
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeUpstreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


# ---------------------------------------------------------------------------
# Smoke test body
# ---------------------------------------------------------------------------


def _write_config(tmp_dir: str, upstream_port: int) -> Path:
    config_path = Path(tmp_dir) / "smoke-config.yaml"
    config_path.write_text(
        f"""
server:
  host: 127.0.0.1
  port: 8010
data_dir: {tmp_dir}/data
llm_gateway:
  service_name: smoke-llm-gateway
  api_keys: [{GATEWAY_KEY}]
  structured_output_retries: 1
  retry:
    max_attempts_per_route: 2
    base_delay_seconds: 0
    max_delay_seconds: 0
    retry_statuses: [408, 409, 429, 500, 502, 503, 504]
  circuit_breaker:
    failure_threshold: 5
    cooldown_seconds: 30
  rate_limit:
    enabled: true
    requests_per_minute: 600
    burst: 100
  stream_checkpoint:
    enabled: true
    flush_interval_seconds: 0
    max_chars: 1000
  providers:
    fake:
      base_url: http://127.0.0.1:{upstream_port}
      api_key: {UPSTREAM_KEY}
      enabled: true
      timeout_seconds: 10
  models:
    smart:
      strategy: priority
      routes:
        - provider: fake
          model: real-model
          api: both
    bad:
      strategy: priority
      routes:
        - provider: fake
          model: bad-model
          api: chat
  pricing:
    real-model:
      input_per_million: 1.0
      output_per_million: 2.0
""",
        encoding="utf-8",
    )
    return config_path


def main() -> int:
    upstream, upstream_port = _start_fake_upstream()
    tmp_dir = tempfile.mkdtemp(prefix="llm-gateway-smoke-")
    config_path = _write_config(tmp_dir, upstream_port)
    port = _free_port()

    env = dict(os.environ)
    env["GATEWAY_CODE_DATA_DIR"] = str(Path(tmp_dir) / "data")
    # The fake upstream listens on loopback; never send it through an HTTP proxy.
    for key in ("NO_PROXY", "no_proxy"):
        existing = env.get(key, "")
        env[key] = ",".join(filter(None, [existing, "127.0.0.1", "localhost"]))
    process = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "run.py"),
            "--config",
            str(config_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    auth_headers = {"Authorization": f"Bearer {GATEWAY_KEY}"}
    try:
        _wait_until(
            lambda: _json("GET", f"{base}/healthz")[0] == 200,
            timeout=25.0,
        )

        # 1) health, readiness, trace id
        status, headers, payload = _json("GET", f"{base}/healthz")
        assert status == 200 and payload["status"] == "ok", payload
        status, _headers, payload = _json("GET", f"{base}/readyz")
        assert status == 200 and payload["status"] == "ready", payload
        lower_headers = {k.lower(): v for k, v in headers.items()}
        assert lower_headers.get("x-trace-id"), headers
        status, headers, _payload = _json("GET", f"{base}/healthz", headers={"X-Trace-Id": "smoke-trace-1"})
        assert status == 200 and {k.lower(): v for k, v in headers.items()}.get("x-trace-id") == "smoke-trace-1"
        print("ok  health/readyz/trace")

        # 2) credential isolation: no/wrong gateway key -> 401 unified error
        status, _headers, payload = _json("GET", f"{base}/v1/models")
        assert status == 401 and payload["error"]["code"] == "invalid_api_key", payload
        status, _headers, payload = _json(
            "GET", f"{base}/v1/models", headers={"Authorization": "Bearer wrong"}
        )
        assert status == 401 and payload["error"]["type"] == "authentication_error", payload
        status, _headers, payload = _json("GET", f"{base}/v1/models", headers=auth_headers)
        assert status == 200 and [m["id"] for m in payload["data"]] == ["bad", "smart"], payload
        print("ok  gateway api key auth + model catalog")

        # 3) chat completions passthrough of extension fields
        status, headers, payload = _json(
            "POST",
            f"{base}/v1/chat/completions",
            headers=auth_headers,
            body={
                "model": "smart",
                "messages": [{"role": "user", "content": "hi smoke"}],
                "tools": [{"type": "function", "function": {"name": "search"}}],
                "custom_field": "kept",
            },
        )
        assert status == 200, payload
        assert payload["choices"][0]["message"]["content"] == "echo:hi smoke", payload
        assert {k.lower(): v for k, v in headers.items()}.get("x-request-id", "").startswith("req_")
        print("ok  /v1/chat/completions")

        # 4) responses endpoint
        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/responses",
            headers=auth_headers,
            body={"model": "smart", "input": "explain smoke"},
        )
        assert status == 200 and payload["output_text"] == "responses:explain smoke", payload
        print("ok  /v1/responses")

        # 5) streaming forwarding + checkpoint
        status, headers, raw = _request(
            "POST",
            f"{base}/v1/chat/completions",
            headers=auth_headers,
            body={"model": "smart", "messages": [{"role": "user", "content": "stream"}], "stream": True},
        )
        assert status == 200, raw
        lower_headers = {k.lower(): v for k, v in headers.items()}
        assert lower_headers["content-type"].startswith("text/event-stream")
        assert lower_headers["cache-control"] == "no-cache, no-transform"
        assert lower_headers["x-accel-buffering"] == "no"
        request_id = lower_headers["x-request-id"]
        assert '"content":"Hello "' in raw and '"content":"stream"' in raw and "data: [DONE]" in raw, raw
        status, _headers, checkpoint = _json(
            "GET", f"{base}/v1/streams/{request_id}/checkpoint", headers=auth_headers
        )
        assert status == 200 and checkpoint["status"] == "success", checkpoint
        assert checkpoint["content"] == "Hello stream", checkpoint
        print("ok  SSE streaming + checkpoint")

        # 6) structured output repair (succeeds after retry) and exhausted retries -> 422
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        structured_body = {
            "model": "smart",
            "messages": [{"role": "user", "content": "give json"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        }
        status, _headers, payload = _json(
            "POST", f"{base}/v1/chat/completions", headers=auth_headers, body=structured_body
        )
        assert status == 200 and payload["choices"][0]["message"]["content"] == '{"answer": 42}', payload
        bad_schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
        }
        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/chat/completions",
            headers=auth_headers,
            body={**structured_body, "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": bad_schema}}},
        )
        assert status == 422 and payload["error"]["code"] == "invalid_model_output", payload
        print("ok  structured output repair + 422")

        # 7) prompt versioning, rendering sandbox and injection into system message
        status, _headers, prompt1 = _json(
            "POST",
            f"{base}/v1/prompts",
            headers=auth_headers,
            body={"id": "greet", "name": "Greeting", "content": "Hello {{ name }}", "activate": True},
        )
        assert status == 201 and prompt1["version"] == 1 and prompt1["is_active"] is True, prompt1
        status, _headers, prompt2 = _json(
            "POST",
            f"{base}/v1/prompts",
            headers=auth_headers,
            body={"id": "greet", "name": "Greeting v2", "content": "Hi {{ name }}", "activate": True},
        )
        assert status == 201 and prompt2["version"] == 2, prompt2
        status, _headers, old = _json("GET", f"{base}/v1/prompts/greet?version=1", headers=auth_headers)
        assert status == 200 and old["version"] == 1 and old["content"] == "Hello {{ name }}", old
        status, _headers, active = _json("GET", f"{base}/v1/prompts/greet", headers=auth_headers)
        assert status == 200 and active["version"] == 2 and active["is_active"] is True, active
        status, _headers, rendered = _json(
            "POST",
            f"{base}/v1/prompts/greet/render",
            headers=auth_headers,
            body={"variables": {"name": "Bob"}},
        )
        assert status == 200 and rendered["content"] == "Hi Bob", rendered
        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/prompts/greet/render",
            headers=auth_headers,
            body={"variables": {}},
        )
        assert status == 422 and payload["error"]["code"] == "prompt_render_error", payload

        status, _headers, unsafe = _json(
            "POST",
            f"{base}/v1/prompts",
            headers=auth_headers,
            body={"id": "unsafe", "name": "Unsafe", "content": "{{ user.__class__ }}", "activate": True},
        )
        assert status == 201, unsafe
        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/prompts/unsafe/render",
            headers=auth_headers,
            body={"variables": {"user": {"name": "x"}}},
        )
        assert status == 422 and payload["error"]["code"] == "prompt_render_error", payload

        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/chat/completions",
            headers=auth_headers,
            body={
                "model": "smart",
                "messages": [{"role": "user", "content": "question"}],
                "gateway_prompt": {"id": "greet", "variables": {"name": "Alice"}},
            },
        )
        assert status == 200 and payload["choices"][0]["message"]["content"] == "system=Hi Alice;user=question", payload
        print("ok  prompt versions/render sandbox/injection")

        # 8) usage ledger, cost accounting, privacy, admin routes
        status, _headers, usage_payload = _json("GET", f"{base}/admin/usage?limit=100", headers=auth_headers)
        assert status == 200 and len(usage_payload["data"]) >= 6, usage_payload
        serialized = json.dumps(usage_payload)
        assert GATEWAY_KEY not in serialized and UPSTREAM_KEY not in serialized
        assert "hi smoke" not in serialized and "Alice" not in serialized
        rows = usage_payload["data"]
        assert any(row["stream"] == 1 and row["first_token_ms"] is not None for row in rows), rows
        assert any(row["prompt_id"] == "greet" and row["prompt_version"] == 2 for row in rows), rows
        assert any(row["retries"] >= 1 and row["status"] == "success" for row in rows), rows
        assert any(row["cost_usd"] > 0 for row in rows), rows
        status, _headers, routes = _json("GET", f"{base}/admin/routes", headers=auth_headers)
        assert status == 200 and "smart" in routes["models"] and "circuits" in routes, routes
        print("ok  usage ledger/privacy + admin routes")

        # 9) unified error semantics
        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/chat/completions",
            headers=auth_headers,
            body={"model": "missing", "messages": [{"role": "user", "content": "x"}]},
        )
        assert status == 404 and payload["error"]["code"] == "model_not_found" and payload["error"]["param"] == "model", payload
        status, _headers, payload = _json(
            "POST", f"{base}/v1/chat/completions", headers=auth_headers, body={"model": "smart"}
        )
        assert status == 422 and payload["error"]["type"] == "invalid_request_error", payload
        status, _headers, payload = _json(
            "POST",
            f"{base}/v1/chat/completions",
            headers=auth_headers,
            body={"model": "bad", "messages": [{"role": "user", "content": "x"}]},
        )
        assert status == 400 and payload["error"]["type"] == "upstream_error", payload
        status, _headers, payload = _json("GET", f"{base}/api/threads")
        assert status == 404, payload
        print("ok  unified errors + legacy agent API removed")

        print("ALL SMOKE TESTS PASSED")
        return 0
    finally:
        process.terminate()
        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate()
        upstream.shutdown()
        upstream.server_close()
        if output and process.returncode not in (0, -15):
            print("--- server output ---")
            print(output)


if __name__ == "__main__":
    raise SystemExit(main())
