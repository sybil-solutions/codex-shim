from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as server_module
from codex_shim.server import (
    PICKER_TOKEN_HEADER,
    ResponsesStreamState,
    ShimServer,
    _apply_responses_reasoning_effort,
    _current_managed_model,
    _join_responses_url,
    _picker_html,
    _rewrite_response_model,
    _sanitize_chatgpt_passthrough_body,
    _set_active_model,
)
from codex_shim.settings import FALLBACK_CHATGPT_PASSTHROUGH_SLUGS
from codex_shim.translate import SHIM_ENCRYPTED_CONTENT_PREFIX


@pytest.fixture
def auth_present(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "stub", "account_id": "acct"}}))
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", auth)
    return auth


@pytest.fixture
def auth_missing(monkeypatch, tmp_path):
    missing = tmp_path / "missing-auth.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", missing)
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", missing)


def test_sanitize_chatgpt_passthrough_body_drops_shim_reasoning():
    body = {
        "model": "claude-local",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {
                "id": "rs_shim",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "local thought"}],
                "encrypted_content": f"{SHIM_ENCRYPTED_CONTENT_PREFIX}deadbeef",
            },
            {
                "id": "rs_openai",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "openai thought"}],
                "encrypted_content": "openai-verifiable-content",
            },
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert sanitized is not body
    assert sanitized["input"] is not body["input"]
    assert [item["id"] for item in sanitized["input"] if item.get("type") == "reasoning"] == ["rs_openai"]
    assert sanitized["input"][1]["encrypted_content"] == "openai-verifiable-content"
    assert len(body["input"]) == 3


def test_sanitize_chatgpt_passthrough_body_removes_nested_shim_encrypted_content():
    body = {
        "model": "claude-local",
        "input": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "done",
                        "encrypted_content": f"{SHIM_ENCRYPTED_CONTENT_PREFIX}deadbeef",
                    }
                ],
            }
        ],
    }

    sanitized = _sanitize_chatgpt_passthrough_body(body)

    assert "encrypted_content" not in sanitized["input"][0]["content"][0]
    assert "encrypted_content" in body["input"][0]["content"][0]


def test_rewrite_response_model_only_rewrites_chatgpt_metadata():
    payload = {
        "model": "gpt-5.5",
        "nested": [{"model": "gpt-5.5"}, {"model": "other"}],
    }

    _rewrite_response_model(payload, "custom-model")

    assert payload == {
        "model": "custom-model",
        "nested": [{"model": "custom-model"}, {"model": "other"}],
    }


def test_image_generation_detection_is_conservative():
    shim = ShimServer()
    tools = [
        {"type": "function", "function": {"name": "shell"}},
        {"type": "image_generation", "name": "image_generation"},
    ]

    assert shim._needs_image_gen({"tools": tools, "input": [{"role": "user", "content": "write code for an icon component"}]}) is False
    assert shim._needs_image_gen({"tools": tools, "input": [{"role": "user", "content": "@image generate a neon fox"}]}) is True
    assert shim._needs_image_gen({"tools": tools, "tool_choice": {"type": "image_generation"}, "input": "hi"}) is True
    assert shim._needs_image_followup(
        {
            "input": [
                {"type": "image_generation_call", "id": "ig_1"},
                {"role": "user", "content": "make it brighter"},
            ]
        }
    ) is True


async def test_image_generation_routes_to_chatgpt_passthrough_and_rewrites_model(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_img", "model": "gpt-5.5", "output": [{"type": "image_generation_call", "model": "gpt-5.5"}]}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": "http://example.invalid/v1",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses",
        json={
            "model": "real-openai",
            "input": [{"role": "user", "content": "@image generate a neon fox"}],
            "tools": [{"type": "image_generation", "name": "image_generation"}],
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "real-openai"
    assert payload["output"][0]["model"] == "real-openai"
    assert captured["body"]["model"] == "gpt-5.5"
    assert captured["headers"]["Authorization"] == "Bearer stub"

    await shim_client.close()


async def test_responses_routes_to_openai_chat(tmp_path):
    captured = {}

    async def chat(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_fake",
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses", json={"model": "real-openai", "input": "hi"})
    assert resp.status == 200
    payload = await resp.json()
    assert payload["output"][0]["content"][0]["text"] == "hello"
    assert payload["usage"] == {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
    assert captured["body"]["model"] == "real-openai"
    assert captured["headers"]["Authorization"] == "Bearer secret"

    await shim_client.close()
    await upstream_client.close()


async def test_missing_api_key_env_has_model_specific_error(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "glm-5.1",
                        "displayName": "OpenCode Go GLM-5.1",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": "https://opencode.ai/zen/go/v1",
                        "apiKeyEnv": "OPENCODE_GO_API_KEY",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses", json={"model": "glm-5-1", "input": "hi"})

    assert resp.status == 401
    text = await resp.text()
    assert "OPENCODE_GO_API_KEY" in text
    assert "CURSOR_API_KEY" not in text

    await shim_client.close()


def _sse_events(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        if not block.startswith("data:"):
            continue
        data = block.removeprefix("data:").strip()
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


def _named_sse_events(text: str) -> list[tuple[str | None, dict]]:
    events = []
    for block in text.split("\n\n"):
        event_name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = line.removeprefix("data:").strip()
        if data and data != "[DONE]":
            events.append((event_name, json.loads(data)))
    return events


async def test_streaming_openai_chat_response_completed_includes_usage(tmp_path):
    async def chat(request):
        await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(
            b'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":3}}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses", json={"model": "real-openai", "input": "hi", "stream": True})
    assert resp.status == 200
    events = _sse_events(await resp.text())
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    assert completed["response"]["usage"] == {
        "input_tokens": 4,
        "output_tokens": 2,
        "total_tokens": 6,
        "input_tokens_details": {"cached_tokens": 3},
    }

    await shim_client.close()
    await upstream_client.close()


async def test_streaming_anthropic_response_completed_includes_usage():
    class FakeResponse:
        def __init__(self):
            self.chunks: list[bytes] = []

        async def write(self, data: bytes):
            self.chunks.append(data)

    downstream = FakeResponse()
    state = ResponsesStreamState("claude-real")
    await state.write_anthropic_delta(
        downstream,
        {
            "type": "message_start",
            "message": {
                "usage": {
                    "input_tokens": 5,
                    "cache_read_input_tokens": 4,
                    "output_tokens": 1,
                }
            },
        },
    )
    await state.write_anthropic_delta(
        downstream,
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 3},
        },
    )
    await state.finish(downstream)

    events = _sse_events(b"".join(downstream.chunks).decode())
    completed = [event for event in events if event.get("type") == "response.completed"][-1]
    assert completed["response"]["usage"] == {
        "input_tokens": 5,
        "output_tokens": 3,
        "total_tokens": 8,
        "input_tokens_details": {
            "cached_tokens": 4,
            "cache_read_input_tokens": 4,
        },
    }


async def test_responses_compact_routes_to_openai_chat_and_returns_compacted_window(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_compact",
                "choices": [{"message": {"role": "assistant", "content": "Task: keep implementing compact support."}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/responses/compact",
        json={
            "model": "real-openai",
            "input": [
                {"role": "user", "content": "implement compact"},
                {"type": "function_call_output", "call_id": "call_1", "output": "tests pass"},
            ],
            "service_tier": "priority",
            "stream": True,
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["status"] == "completed"
    assert payload["model"] == "real-openai"
    assert payload["output"][0]["content"][0]["text"] == "Task: keep implementing compact support."
    assert payload["usage"] == {"input_tokens": 9, "output_tokens": 2, "total_tokens": 11}
    assert captured["body"]["model"] == "real-openai"
    assert captured["body"]["stream"] is False
    assert "service_tier" not in captured["body"]
    assert "Compact the conversation" in captured["body"]["messages"][0]["content"]

    await shim_client.close()
    await upstream_client.close()


async def test_responses_compact_chatgpt_passthrough_uses_compact_endpoint(monkeypatch, tmp_path, auth_present):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_compact", "model": "gpt-5.5", "output": [{"type": "message", "model": "gpt-5.5"}]}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/responses/compact", json={"model": "openai-gpt-5-5-codex-max", "input": "hi", "stream": True})
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "openai-gpt-5-5-codex-max"
    assert payload["output"][0]["model"] == "openai-gpt-5-5-codex-max"
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses/compact"
    assert captured["body"]["model"] == "gpt-5.5"
    assert "stream" not in captured["body"]
    assert captured["headers"]["Accept"] == "application/json"

    await shim_client.close()


async def test_health_and_models_include_chatgpt_passthrough_when_auth_present(tmp_path, auth_present, monkeypatch):
    missing_cache = tmp_path / "missing-models-cache.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", missing_cache)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    assert health.status == 200
    body = await health.json()
    assert body["models"] == len(FALLBACK_CHATGPT_PASSTHROUGH_SLUGS)
    assert body["chatgpt_passthrough"] is True

    models = await shim_client.get("/v1/models")
    assert models.status == 200
    payload = await models.json()
    assert sorted(model["id"] for model in payload["data"]) == sorted(FALLBACK_CHATGPT_PASSTHROUGH_SLUGS)

    await shim_client.close()


async def test_health_and_models_hide_chatgpt_passthrough_when_auth_missing(tmp_path, auth_missing):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    body = await health.json()
    assert body["models"] == 0
    assert body["chatgpt_passthrough"] is False

    models = await shim_client.get("/v1/models")
    payload = await models.json()
    assert payload["data"] == []

    await shim_client.close()


@pytest.fixture
def cursor_present(monkeypatch):
    def _on(**_kwargs):
        return True

    for target in (
        "codex_shim.cursor_passthrough.cursor_passthrough_available",
        "codex_shim.server.cursor_passthrough_available",
        "codex_shim.catalog.cursor_passthrough_available",
        "codex_shim.cli.cursor_passthrough_available",
    ):
        monkeypatch.setattr(target, _on)


@pytest.fixture
def cursor_missing(monkeypatch):
    monkeypatch.setattr("codex_shim.cursor_passthrough.cursor_passthrough_available", lambda **_: False)
    monkeypatch.setattr("codex_shim.server.cursor_passthrough_available", lambda **_: False)
    monkeypatch.setattr("codex_shim.catalog.cursor_passthrough_available", lambda **_: False)


async def test_health_and_models_include_cursor_passthrough_when_auth_present(tmp_path, cursor_present, auth_missing):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    assert health.status == 200
    body = await health.json()
    assert body["models"] == 1
    assert body["cursor_passthrough"] is True

    models = await shim_client.get("/v1/models")
    payload = await models.json()
    assert [model["id"] for model in payload["data"]] == ["composer-2-5"]

    await shim_client.close()


async def test_health_and_models_hide_cursor_passthrough_when_auth_missing(tmp_path, cursor_missing, auth_missing):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    health = await shim_client.get("/health")
    body = await health.json()
    assert body["models"] == 0
    assert body["cursor_passthrough"] is False

    models = await shim_client.get("/v1/models")
    payload = await models.json()
    assert payload["data"] == []

    await shim_client.close()


async def test_chat_routes_to_openai_normalizes_developer_role(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        return web.json_response({"id": "chatcmpl_fake", "choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "deepseek-reasoner",
                        "displayName": "DeepSeek Reasoner",
                        "provider": "openai",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/chat/completions",
        json={"model": "deepseek-reasoner", "messages": [{"role": "developer", "content": "rules"}, {"role": "user", "content": "hi"}]},
    )
    assert resp.status == 200
    assert [message["role"] for message in captured["body"]["messages"]] == ["system", "user"]

    await shim_client.close()
    await upstream_client.close()


async def test_chat_routes_to_anthropic(tmp_path):
    captured = {}

    async def messages(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response({"id": "msg_fake", "content": [{"type": "text", "text": "anthropic hello"}], "stop_reason": "end_turn"})

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-real",
                        "displayName": "Claude Real",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post("/v1/chat/completions", json={"model": "claude-real", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status == 200
    payload = await resp.json()
    assert payload["choices"][0]["message"]["content"] == "anthropic hello"
    assert captured["body"]["model"] == "claude-real"
    assert captured["headers"]["x-api-key"] == "secret"
    assert "Authorization" not in captured["headers"]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_routes_to_openai_chat(tmp_path):
    captured = {}

    async def chat(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl_fake",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "openai hello"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={
            "model": "real-openai",
            "system": "System",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "max_tokens": 42,
        },
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["type"] == "message"
    assert payload["model"] == "real-openai"
    assert payload["content"] == [{"type": "text", "text": "openai hello"}]
    assert payload["usage"] == {"input_tokens": 2, "output_tokens": 1}
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["body"]["model"] == "real-openai"
    assert captured["body"]["max_tokens"] == 42
    assert captured["body"]["messages"] == [{"role": "system", "content": "System"}, {"role": "user", "content": "hi"}]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_passes_through_anthropic_upstream(tmp_path):
    captured = {}

    async def messages(request):
        captured["headers"] = dict(request.headers)
        captured["body"] = await request.json()
        return web.json_response(
            {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": "claude-upstream",
                "content": [{"type": "text", "text": "anthropic hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            }
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-upstream",
                        "displayName": "Claude Upstream",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "claude-upstream", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42},
    )
    assert resp.status == 200
    payload = await resp.json()
    assert payload["model"] == "claude-upstream"
    assert payload["content"][0]["text"] == "anthropic hello"
    assert captured["body"]["model"] == "claude-upstream"
    assert captured["headers"]["x-api-key"] == "secret"
    assert "Authorization" not in captured["headers"]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_streams_openai_chat_as_anthropic_sse(tmp_path):
    captured = {}

    async def chat(request):
        captured["body"] = await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n')
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    text = await resp.text()
    assert "[DONE]" not in text
    events = _named_sse_events(text)
    assert [event for event, _ in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[2][1]["delta"] == {"type": "text_delta", "text": "hello"}
    assert events[4][1]["delta"]["stop_reason"] == "end_turn"
    assert events[4][1]["usage"] == {"input_tokens": 4, "output_tokens": 2}
    assert captured["body"]["stream_options"] == {"include_usage": True}

    await shim_client.close()
    await upstream_client.close()



async def test_anthropic_messages_streams_tool_calls_as_anthropic_sse(tmp_path):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":""}}]}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"q\\":\\"repo\\"}"}}]}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    text = await resp.text()
    events = _named_sse_events(text)
    event_names = [event for event, _ in events]
    assert "message_start" in event_names
    assert "content_block_start" in event_names
    tool_start = next(payload for name, payload in events if name == "content_block_start" and payload.get("content_block", {}).get("type") == "tool_use")
    assert tool_start["content_block"]["id"] == "call_1"
    assert tool_start["content_block"]["name"] == "lookup"
    tool_deltas = [payload for name, payload in events if name == "content_block_delta" and payload.get("delta", {}).get("type") == "input_json_delta"]
    assert len(tool_deltas) >= 1
    message_delta = next(payload for name, payload in events if name == "message_delta")
    assert message_delta["delta"]["stop_reason"] == "tool_use"
    assert "message_stop" in event_names

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_streams_reasoning_as_anthropic_sse(tmp_path):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"choices":[{"delta":{"reasoning_content":"let me think"}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{"content":"the answer"}}]}\n\n'
        )
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    events = _named_sse_events(await resp.text())
    thinking_starts = [p for n, p in events if n == "content_block_start" and p.get("content_block", {}).get("type") == "thinking"]
    assert len(thinking_starts) == 1
    thinking_deltas = [p for n, p in events if n == "content_block_delta" and p.get("delta", {}).get("type") == "thinking_delta"]
    assert len(thinking_deltas) == 1
    assert thinking_deltas[0]["delta"]["thinking"] == "let me think"
    text_deltas = [p for n, p in events if n == "content_block_delta" and p.get("delta", {}).get("type") == "text_delta"]
    assert len(text_deltas) == 1
    assert text_deltas[0]["delta"]["text"] == "the answer"

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_returns_anthropic_error_for_upstream_failure(tmp_path):
    async def chat(request):
        return web.json_response(
            {"error": {"message": "invalid api key", "type": "invalid_request_error"}},
            status=401,
        )

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "real-openai",
                        "displayName": "Real OpenAI",
                        "provider": "generic-chat-completion-api",
                        "baseUrl": str(upstream_client.make_url("/v1")),
                        "apiKey": "bad-key",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "real-openai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42},
    )
    assert resp.status == 401
    payload = await resp.json()
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "authentication_error"
    assert "invalid api key" in payload["error"]["message"]

    await shim_client.close()
    await upstream_client.close()


async def test_anthropic_messages_streams_anthropic_passthrough(tmp_path):
    async def messages(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-upstream","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n')
        await response.write(b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n')
        await response.write(b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}\n\n')
        await response.write(b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n')
        await response.write(b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n')
        await response.write(b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/messages", messages)
    upstream_client = TestClient(TestServer(upstream))
    await upstream_client.start_server()

    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "claude-upstream",
                        "displayName": "Claude Upstream",
                        "provider": "anthropic",
                        "baseUrl": str(upstream_client.make_url("")),
                        "apiKey": "secret",
                    }
                ]
            }
        )
    )
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()

    resp = await shim_client.post(
        "/v1/messages",
        json={"model": "claude-upstream", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 42, "stream": True},
    )
    assert resp.status == 200
    text = await resp.text()
    events = _named_sse_events(text)
    event_names = [event for event, _ in events]
    assert event_names == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    text_delta = next(payload for name, payload in events if name == "content_block_delta")
    assert text_delta["delta"]["text"] == "hello"

    await shim_client.close()
    await upstream_client.close()

def _picker_settings_file(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": "kimi-k26",
                        "displayName": "Kimi K2.6",
                        "provider": "openai",
                        "baseUrl": "http://example.invalid/v1",
                        "apiKey": "k",
                    },
                    {
                        "model": "deepseek-v4-pro",
                        "displayName": "DeepSeek V4 Pro",
                        "provider": "openai",
                        "baseUrl": "http://example.invalid/v1",
                        "apiKey": "k",
                    },
                ]
            }
        )
    )
    return settings


def _stub_codex_config(monkeypatch, tmp_path, *, model: str = "kimi-k26") -> "Path":
    config = tmp_path / "config.toml"
    config.write_text(
        f'model = "{model}"\n'
        'model_provider = "codex_shim"\n'
        '\n'
        '[model_providers.codex_shim]\n'
        'name = "Codex Shim"\n'
        'base_url = "http://127.0.0.1:8765/v1"\n'
        'wire_api = "responses"\n'
    )
    monkeypatch.setattr(server_module, "CODEX_CONFIG_PATH", config)
    return config


def _picker_headers(shim: ShimServer) -> dict[str, str]:
    return {PICKER_TOKEN_HEADER: shim.picker_token}


def test_picker_html_renders_self_contained_page():
    html = _picker_html("test-token")
    assert html.startswith("<!DOCTYPE html>")
    assert "/api/models" in html
    assert "/api/switch" in html
    assert PICKER_TOKEN_HEADER in html
    assert 'const PICKER_TOKEN = "test-token";' in html


def test_picker_html_json_escapes_token():
    token = 'tok"\'</script>'
    html = _picker_html(token)
    assert 'const PICKER_TOKEN = "tok\\"\'\\u003c/script>";' in html
    assert "<script>" not in html.split("const PICKER_TOKEN = ", 1)[1].split(";", 1)[0]


def test_current_managed_model_reads_top_level_model(monkeypatch, tmp_path):
    _stub_codex_config(monkeypatch, tmp_path, model="deepseek-v4-pro")
    assert _current_managed_model() == "deepseek-v4-pro"


def test_current_managed_model_returns_none_when_config_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "CODEX_CONFIG_PATH", tmp_path / "nope.toml")
    assert _current_managed_model() is None


def test_set_active_model_rewrites_model_and_provider_name(monkeypatch, tmp_path):
    config = _stub_codex_config(monkeypatch, tmp_path)
    _set_active_model("deepseek-v4-pro", "DeepSeek V4 Pro")
    text = config.read_text()
    assert 'model = "deepseek-v4-pro"' in text
    assert 'name = "DeepSeek V4 Pro"' in text


def test_set_active_model_no_op_when_config_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "CODEX_CONFIG_PATH", tmp_path / "nope.toml")
    # Should not raise.
    _set_active_model("anything", "Anything")


async def test_picker_page_served_at_picker(tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.get("/picker")
        assert resp.status == 200
        text = await resp.text()
        assert "/api/models" in text
    finally:
        await shim_client.close()


async def test_api_models_lists_configured_models_with_active_flag(
    monkeypatch, tmp_path, auth_missing
):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path, model="deepseek-v4-pro")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.get("/api/models")
        assert resp.status == 200
        data = await resp.json()
        slugs = [m["slug"] for m in data]
        assert slugs == ["kimi-k26", "deepseek-v4-pro"]
        active = {m["slug"]: m["active"] for m in data}
        assert active == {"kimi-k26": False, "deepseek-v4-pro": True}
    finally:
        await shim_client.close()


async def test_api_models_includes_chatgpt_when_auth_present(
    monkeypatch, tmp_path, auth_present
):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path, model="gpt-5.5")
    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.get("/api/models")
        data = await resp.json()
        slugs = [m["slug"] for m in data]
        assert slugs[0] == "gpt-5.5"
        assert data[0]["active"] is True
    finally:
        await shim_client.close()


async def test_switch_model_rewrites_config_without_restart(
    monkeypatch, tmp_path, auth_missing
):
    settings = _picker_settings_file(tmp_path)
    config = _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": False},
            headers=_picker_headers(shim),
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload == {"ok": True, "model": "deepseek-v4-pro", "restarted": False}
        text = config.read_text()
        assert 'model = "deepseek-v4-pro"' in text
        assert 'name = "DeepSeek V4 Pro"' in text
        assert restart_calls == []
    finally:
        await shim_client.close()


async def test_switch_model_triggers_restart_when_requested(
    monkeypatch, tmp_path, auth_missing
):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": True},
            headers=_picker_headers(shim),
        )
        assert resp.status == 200
        payload = await resp.json()
        assert payload["restarted"] is True
        assert restart_calls == [True]
    finally:
        await shim_client.close()


async def test_switch_model_rejects_missing_picker_token(monkeypatch, tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    config = _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": True},
        )
        assert resp.status == 403
        assert await resp.json() == {"error": "forbidden"}
        assert 'model = "kimi-k2.6"' in config.read_text()
        assert restart_calls == []
    finally:
        await shim_client.close()


async def test_switch_model_rejects_bad_picker_token(monkeypatch, tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    config = _stub_codex_config(monkeypatch, tmp_path, model="kimi-k2.6")
    restart_calls = []
    monkeypatch.setattr(server_module, "_restart_codex_app", lambda: restart_calls.append(True))

    shim_client = TestClient(TestServer(ShimServer(settings).app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post(
            "/api/switch",
            json={"slug": "deepseek-v4-pro", "restart_codex": True},
            headers={PICKER_TOKEN_HEADER: "wrong"},
        )
        assert resp.status == 403
        assert await resp.json() == {"error": "forbidden"}
        assert 'model = "kimi-k2.6"' in config.read_text()
        assert restart_calls == []
    finally:
        await shim_client.close()


async def test_switch_model_rejects_unknown_slug(monkeypatch, tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    _stub_codex_config(monkeypatch, tmp_path)
    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/api/switch", json={"slug": "nope"}, headers=_picker_headers(shim))
        assert resp.status == 404
    finally:
        await shim_client.close()


async def test_switch_model_requires_slug(tmp_path, auth_missing):
    settings = _picker_settings_file(tmp_path)
    shim = ShimServer(settings)
    shim_client = TestClient(TestServer(shim.app()))
    await shim_client.start_server()
    try:
        resp = await shim_client.post("/api/switch", json={}, headers=_picker_headers(shim))
        assert resp.status == 400
    finally:
        await shim_client.close()


@pytest.mark.parametrize(
    ("base_url", "suffix", "expected"),
    [
        ("https://api.openai.com/v1", "", "https://api.openai.com/v1/responses"),
        ("https://api.example.invalid/oai", "", "https://api.example.invalid/oai/responses"),
        ("https://api.example.invalid/oai/", "", "https://api.example.invalid/oai/responses"),
        ("https://api.example.invalid/oai/responses", "", "https://api.example.invalid/oai/responses"),
        ("https://api.example.invalid/oai/responses/", "/compact", "https://api.example.invalid/oai/responses/compact"),
        (
            "https://api.example.invalid/oai?api-version=2026-01",
            "",
            "https://api.example.invalid/oai/responses?api-version=2026-01",
        ),
    ],
)
def test_join_responses_url_appends_responses_once(base_url, suffix, expected):
    assert _join_responses_url(base_url, suffix) == expected


@pytest.fixture
def isolated_cache(monkeypatch, tmp_path):
    missing_cache = tmp_path / "missing-models-cache.json"
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", missing_cache)
    return missing_cache


async def test_native_responses_non_stream_headers_fields_and_model_rewrite(
    monkeypatch, tmp_path, auth_present, isolated_cache
):
    seen = {}

    async def upstream_responses(request: web.Request):
        seen["path"] = request.path
        seen["headers"] = {k.lower(): v for k, v in request.headers.items()}
        seen["body"] = await request.json()
        return web.json_response(
            {
                "id": "resp_ext_1",
                "object": "response",
                "model": "vendor/model-20261201",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "direct ok"}],
                    }
                ],
            }
        )

    async def unexpected_chat(_request: web.Request):
        seen["chat_called"] = True
        return web.json_response({"error": "should not translate"}, status=500)

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    upstream_app.router.add_post("/oai/chat/completions", unexpected_chat)

    monkeypatch.setenv("ROUTE_SECRET_KEY", "route-key-123")
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-direct",
                            "model": "vendor/model-v1",
                            "display_name": "External Direct",
                            "provider": "openai",
                            "wire_api": "responses",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key_env": "ROUTE_SECRET_KEY",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post(
                "/v1/responses",
                headers={
                    "Authorization": "Bearer chatgpt-session-token",
                    "chatgpt-account-id": "acct-leak",
                    "session_id": "sess-leak",
                    "OpenAI-Beta": "responses=2026-02-06",
                    "originator": "codex_cli_rs",
                    "Cookie": "secret=cookie",
                },
                json={
                    "model": "ext-direct",
                    "input": [{"type": "message", "role": "user", "content": "@image draw something"}],
                    "tools": [{"type": "image_generation", "name": "image_generation"}],
                    "reasoning": {"effort": "high", "summary": "auto"},
                    "prompt_cache_key": "cache-1",
                    "service_tier": "auto",
                    "stream": False,
                },
            )
            assert resp.status == 200
            data = await resp.json()

    assert "chat_called" not in seen
    assert seen["path"] == "/oai/responses"
    assert seen["headers"]["authorization"] == "Bearer route-key-123"
    for forbidden in ("chatgpt-account-id", "session_id", "openai-beta", "originator", "cookie"):
        assert forbidden not in seen["headers"]
    assert seen["body"]["model"] == "vendor/model-v1"
    assert seen["body"]["tools"] == [{"type": "image_generation", "name": "image_generation"}]
    assert seen["body"]["reasoning"] == {"effort": "high", "summary": "auto"}
    assert seen["body"]["prompt_cache_key"] == "cache-1"
    assert seen["body"]["service_tier"] == "auto"
    assert "messages" not in seen["body"]
    assert data["model"] == "ext-direct"
    assert data["output"][0]["content"][0]["text"] == "direct ok"


async def test_native_responses_streaming_tool_deltas_and_completion(tmp_path, auth_missing, isolated_cache):
    async def upstream_responses(request: web.Request):
        body = await request.json()
        assert body["stream"] is True
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        events = [
            {
                "type": "response.created",
                "response": {"id": "resp_stream_1", "object": "response", "model": "vendor/m", "status": "in_progress"},
            },
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": "rs_1",
                "output_index": 0,
                "delta": "checking",
            },
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": ""},
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '{"path":',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '"README.md"}',
            },
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_1",
                "output_index": 1,
                "arguments": '{"path":"README.md"}',
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_stream_1",
                    "object": "response",
                    "model": "vendor/m",
                    "status": "completed",
                    "output": [
                        {
                            "id": "fc_1",
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "read_file",
                            "arguments": '{"path":"README.md"}',
                        }
                    ],
                },
            },
        ]
        for ev in events:
            await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-stream",
                            "model": "vendor/m",
                            "provider": "openai-responses",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-stream",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": "ext-stream", "input": "read readme", "stream": True},
            )
            assert resp.status == 200
            raw = await resp.text()

    events = _sse_events(raw)
    assert [ev["type"] for ev in events] == [
        "response.created",
        "response.reasoning_summary_text.delta",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.completed",
    ]
    assert events[0]["response"]["model"] == "ext-stream"
    assert events[3]["delta"] + events[4]["delta"] == '{"path":"README.md"}'
    assert events[-1]["response"]["model"] == "ext-stream"
    assert "data: [DONE]" in raw


async def test_native_responses_cancellation_closes_upstream_stream(tmp_path, auth_missing, isolated_cache):
    upstream_started = asyncio.Event()
    upstream_disconnected = asyncio.Event()

    async def upstream_responses(request: web.Request):
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        upstream_started.set()
        try:
            for _ in range(200):
                await resp.write(b'data: {"type":"response.output_text.delta","delta":"x"}\n\n')
                await asyncio.sleep(0.05)
        except (ConnectionResetError, ConnectionError, asyncio.CancelledError):
            upstream_disconnected.set()
            raise
        return resp

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-cancel",
                            "model": "vendor/m",
                            "provider": "responses",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-cancel",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": "ext-cancel", "input": "stream forever", "stream": True},
            )
            assert resp.status == 200
            await asyncio.wait_for(upstream_started.wait(), timeout=2.0)
            first_chunk = await asyncio.wait_for(resp.content.readany(), timeout=2.0)
            assert b"response.output_text.delta" in first_chunk
            resp.close()
            await asyncio.wait_for(upstream_disconnected.wait(), timeout=3.0)


async def test_native_responses_402_survives_without_retrying_other_provider(
    monkeypatch, tmp_path, auth_present, isolated_cache
):
    calls = {"responses": 0, "chat": 0, "chatgpt": 0}

    async def upstream_responses(_request: web.Request):
        calls["responses"] += 1
        return web.json_response({"error": {"message": "insufficient credit"}}, status=402)

    async def upstream_chat(_request: web.Request):
        calls["chat"] += 1
        return web.json_response({"error": "should not be called"}, status=500)

    async def unexpected_chatgpt(self, *_args, **_kwargs):
        calls["chatgpt"] += 1
        return web.json_response({"error": "should not fall back"}, status=500)

    monkeypatch.setattr(ShimServer, "_chatgpt_passthrough", unexpected_chatgpt)
    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    upstream_app.router.add_post("/oai/chat/completions", upstream_chat)

    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-402",
                            "model": "vendor/m",
                            "provider": "openai",
                            "wire_api": "responses",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-402",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": "ext-402", "input": "hello", "stream": False},
            )
            assert resp.status == 402
            data = await resp.json()
            assert data == {"error": {"message": "insufficient credit"}}

    assert calls == {"responses": 1, "chat": 0, "chatgpt": 0}


async def test_native_responses_missing_credentials_fails_closed(
    monkeypatch, tmp_path, auth_present, isolated_cache
):
    chatgpt_called = False

    async def unexpected_chatgpt(self, *_args, **_kwargs):
        nonlocal chatgpt_called
        chatgpt_called = True
        return web.json_response({"error": "must not call"}, status=500)

    cursor_key_file = tmp_path / "cursor-api-key"
    cursor_key_file.write_text("cursor-file-secret")
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CURSOR_API_KEY_FILE", cursor_key_file)
    monkeypatch.setenv("CURSOR_API_KEY", "cursor-env-secret")
    monkeypatch.delenv("MISSING_NATIVE_KEY", raising=False)
    monkeypatch.setattr(ShimServer, "_chatgpt_passthrough", unexpected_chatgpt)

    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "ext-nokey",
                        "model": "vendor/m",
                        "provider": "openai",
                        "wire_api": "responses",
                        "base_url": "http://127.0.0.1:9/oai",
                        "api_key": "${MISSING_NATIVE_KEY}",
                    }
                ]
            }
        )
    )
    shim = ShimServer(settings_path=settings)
    async with TestClient(TestServer(shim.app())) as client:
        resp = await client.post(
            "/v1/responses",
            json={
                "model": "ext-nokey",
                "input": [{"role": "user", "content": "@image draw"}],
                "tools": [{"type": "image_generation", "name": "image_generation"}],
            },
        )
        assert resp.status == 401
        text = await resp.text()
        assert "MISSING_NATIVE_KEY" in text
        assert chatgpt_called is False


async def test_chatgpt_routing_unchanged_with_native_responses_configured(
    monkeypatch, tmp_path, auth_present, isolated_cache
):
    captured = {}

    class FakeUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_gpt_1", "object": "response", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        return FakeUpstream()

    monkeypatch.setattr("codex_shim.server.ClientSession.post", fake_post)
    settings = tmp_path / "models.json"
    settings.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "ext-direct",
                        "model": "vendor/m",
                        "provider": "openai",
                        "wire_api": "responses",
                        "base_url": "http://127.0.0.1:9/oai",
                        "api_key": "sk-ext",
                    }
                ]
            }
        )
    )
    shim = ShimServer(settings_path=settings)
    async with TestClient(TestServer(shim.app())) as client:
        resp = await client.post("/v1/responses", json={"model": "gpt-5.5", "input": "hi", "stream": False})
        assert resp.status == 200

    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["body"]["model"] == "gpt-5.5"
    assert captured["headers"]["Authorization"] == "Bearer stub"
    assert captured["headers"]["chatgpt-account-id"] == "acct"


async def test_native_responses_compact_forwards_and_surfaces_501(tmp_path, auth_missing, isolated_cache):
    seen = {}

    async def upstream_compact(request: web.Request):
        seen["path"] = request.path
        seen["headers"] = {k.lower(): v for k, v in request.headers.items()}
        seen["body"] = await request.json()
        return web.json_response({"error": {"message": "compact unsupported"}}, status=501)

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses/compact", upstream_compact)

    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-compact",
                            "model": "vendor/m",
                            "provider": "generic-responses-api",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-compact",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post(
                "/v1/responses/compact",
                headers={"chatgpt-account-id": "acct-leak", "Authorization": "Bearer leak"},
                json={"model": "ext-compact", "input": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status == 501
            assert await resp.json() == {"error": {"message": "compact unsupported"}}

    assert seen["path"] == "/oai/responses/compact"
    assert seen["headers"]["authorization"] == "Bearer sk-compact"
    assert "chatgpt-account-id" not in seen["headers"]
    assert "stream" not in seen["body"]
    assert seen["body"]["model"] == "vendor/m"


async def test_native_responses_strips_only_cross_provider_previous_response_id(
    monkeypatch, tmp_path, auth_present, isolated_cache
):
    seen_prev_ids = []
    seen_chatgpt_prev_ids = []

    async def upstream_responses(request: web.Request):
        body = await request.json()
        seen_prev_ids.append(body.get("previous_response_id"))
        return web.json_response(
            {
                "id": f"resp_ext_{len(seen_prev_ids)}",
                "object": "response",
                "model": "vendor/m",
                "status": "completed",
                "output": [],
            }
        )

    class FakeChatGPTUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_chatgpt_1", "object": "response", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    real_post = server_module.ClientSession.post

    async def routing_post(self, url, json=None, headers=None, **kwargs):
        if url.startswith("https://chatgpt.com/"):
            seen_chatgpt_prev_ids.append((url, (json or {}).get("previous_response_id")))
            return FakeChatGPTUpstream()
        return await real_post(self, url, json=json, headers=headers, **kwargs)

    monkeypatch.setattr("codex_shim.server.ClientSession.post", routing_post)

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-chain",
                            "model": "vendor/m",
                            "provider": "openai",
                            "wire_api": "responses",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-chain",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            r0 = await client.post("/v1/responses", json={"model": "gpt-5.5", "input": "hi", "stream": False})
            assert r0.status == 200
            r1 = await client.post(
                "/v1/responses",
                json={"model": "ext-chain", "input": "hi", "previous_response_id": "resp_chatgpt_1"},
            )
            assert r1.status == 200
            r2 = await client.post(
                "/v1/responses",
                json={"model": "ext-chain", "input": "next", "previous_response_id": "resp_ext_1"},
            )
            assert r2.status == 200
            r3 = await client.post(
                "/v1/responses",
                json={"model": "ext-chain", "input": "unseen", "previous_response_id": "resp_unknown"},
            )
            assert r3.status == 200
            r4 = await client.post(
                "/v1/responses",
                json={"model": "gpt-5.5", "input": "back", "previous_response_id": "resp_ext_1", "stream": False},
            )
            assert r4.status == 200
            r5 = await client.post(
                "/v1/responses",
                json={"model": "gpt-5.5", "input": "same", "previous_response_id": "resp_chatgpt_1", "stream": False},
            )
            assert r5.status == 200
            r6 = await client.post(
                "/v1/responses/compact",
                json={"model": "gpt-5.5", "input": [], "previous_response_id": "resp_ext_1"},
            )
            assert r6.status == 200

    assert seen_prev_ids == [None, "resp_ext_1", "resp_unknown"]
    assert seen_chatgpt_prev_ids == [
        ("https://chatgpt.com/backend-api/codex/responses", None),
        ("https://chatgpt.com/backend-api/codex/responses", None),
        ("https://chatgpt.com/backend-api/codex/responses", "resp_chatgpt_1"),
        ("https://chatgpt.com/backend-api/codex/responses/compact", None),
    ]


@pytest.mark.parametrize("endpoint", ["responses", "responses/compact"])
async def test_native_routes_never_replay_requests_on_redirect(tmp_path, auth_missing, endpoint):
    async def redirect(request):
        raise web.HTTPTemporaryRedirect(location="/unexpected")

    async def unexpected(request):
        pytest.fail("the upstream URL changed without consent")

    app = web.Application()
    app.router.add_post("/v1/" + endpoint, redirect)
    app.router.add_post("/unexpected", unexpected)
    async with TestServer(app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(json.dumps({"models": [{
            "model": "vendor/test", "provider": "responses", "api_key": "stub",
            "base_url": str(upstream.make_url("/v1")),
        }]}))
        async with TestClient(TestServer(ShimServer(settings).app())) as client:
            response = await client.post("/v1/" + endpoint, json={"model": "vendor/test", "input": "test"})
            assert response.status == 502
            assert "redirect" in await response.text()


def test_apply_responses_reasoning_effort_does_not_mutate_input():
    original_reasoning = {"effort": "low", "summary": "auto"}
    forwarded = {"model": "vendor/m", "reasoning": original_reasoning}

    _apply_responses_reasoning_effort(forwarded, "max")

    assert forwarded["reasoning"] == {"effort": "max", "summary": "auto"}
    assert original_reasoning == {"effort": "low", "summary": "auto"}

    untouched = {"model": "vendor/m", "reasoning": {"effort": "low"}}
    _apply_responses_reasoning_effort(untouched, None)
    assert untouched["reasoning"] == {"effort": "low"}

    missing = {"model": "vendor/m"}
    _apply_responses_reasoning_effort(missing, "high")
    assert missing["reasoning"] == {"effort": "high"}


async def test_native_responses_reasoning_effort_override_applies_and_preserves_summary(
    tmp_path, auth_missing, isolated_cache
):
    seen_reasonings = []

    async def upstream_responses(request: web.Request):
        body = await request.json()
        seen_reasonings.append(body.get("reasoning"))
        return web.json_response(
            {
                "id": f"resp_eff_{len(seen_reasonings)}",
                "object": "response",
                "model": "vendor/m",
                "status": "completed",
                "output": [],
            }
        )

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-max",
                            "model": "vendor/m",
                            "provider": "openai",
                            "wire_api": "responses",
                            "reasoning_effort": "max",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-max",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            for incoming in (
                {"effort": "low", "summary": "auto"},
                {"effort": "medium", "summary": "auto"},
                None,
            ):
                payload = {"model": "ext-max", "input": "hi", "stream": False}
                if incoming is not None:
                    payload["reasoning"] = incoming
                resp = await client.post("/v1/responses", json=payload)
                assert resp.status == 200

    assert seen_reasonings == [
        {"effort": "max", "summary": "auto"},
        {"effort": "max", "summary": "auto"},
        {"effort": "max"},
    ]


async def test_native_responses_unconfigured_and_chatgpt_passthrough_preserve_effort(
    monkeypatch, tmp_path, auth_present, isolated_cache
):
    native_reasonings = []
    chatgpt_reasonings = []

    async def upstream_responses(request: web.Request):
        body = await request.json()
        native_reasonings.append(body.get("reasoning"))
        return web.json_response(
            {
                "id": f"resp_nat_{len(native_reasonings)}",
                "object": "response",
                "model": "vendor/m",
                "status": "completed",
                "output": [],
            }
        )

    class FakeChatGPTUpstream:
        status = 200
        content_type = "application/json"

        async def json(self, content_type=None):
            return {"id": "resp_gpt", "object": "response", "model": "gpt-5.5", "output": []}

        def release(self):
            pass

    real_post = server_module.ClientSession.post

    async def routing_post(self, url, json=None, headers=None, **kwargs):
        if url.startswith("https://chatgpt.com/"):
            chatgpt_reasonings.append((json or {}).get("reasoning"))
            return FakeChatGPTUpstream()
        return await real_post(self, url, json=json, headers=headers, **kwargs)

    monkeypatch.setattr("codex_shim.server.ClientSession.post", routing_post)

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "ext-plain",
                            "model": "vendor/m",
                            "provider": "openai",
                            "wire_api": "responses",
                            "base_url": f"http://127.0.0.1:{upstream.port}/oai",
                            "api_key": "sk-plain",
                        }
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            for model_slug in ("ext-plain", "gpt-5.5"):
                for incoming in (
                    {"effort": "low", "summary": "auto"},
                    {"effort": "medium"},
                    None,
                ):
                    payload = {"model": model_slug, "input": "hi", "stream": False}
                    if incoming is not None:
                        payload["reasoning"] = incoming
                    resp = await client.post("/v1/responses", json=payload)
                    assert resp.status == 200

    expected = [
        {"effort": "low", "summary": "auto"},
        {"effort": "medium"},
        None,
    ]
    assert native_reasonings == expected
    assert chatgpt_reasonings == expected


async def test_openai_chat_reasoning_effort_override(tmp_path, auth_missing, isolated_cache):
    seen = []

    async def upstream_chat(request: web.Request):
        body = await request.json()
        seen.append((body["model"], body.get("reasoning_effort")))
        return web.json_response(
            {
                "id": "chatcmpl_eff",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )

    upstream_app = web.Application()
    upstream_app.router.add_post("/v1/chat/completions", upstream_chat)
    async with TestServer(upstream_app) as upstream:
        settings = tmp_path / "models.json"
        settings.write_text(
            json.dumps(
                {
                    "models": [
                        {
                            "slug": "chat-max",
                            "model": "vendor/chat-max",
                            "provider": "openai",
                            "reasoning_effort": "max",
                            "base_url": f"http://127.0.0.1:{upstream.port}/v1",
                            "api_key": "sk-chat",
                        },
                        {
                            "slug": "chat-plain",
                            "model": "vendor/chat-plain",
                            "provider": "openai",
                            "base_url": f"http://127.0.0.1:{upstream.port}/v1",
                            "api_key": "sk-chat",
                        },
                    ]
                }
            )
        )
        shim = ShimServer(settings_path=settings)
        async with TestClient(TestServer(shim.app())) as client:
            r1 = await client.post(
                "/v1/responses",
                json={"model": "chat-max", "input": "hi", "reasoning": {"effort": "low"}},
            )
            assert r1.status == 200
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "chat-max",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "low",
                },
            )
            assert r2.status == 200
            r3 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "chat-plain",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "low",
                },
            )
            assert r3.status == 200
            r4 = await client.post(
                "/v1/messages",
                json={
                    "model": "chat-max",
                    "max_tokens": 128,
                    "messages": [{"role": "user", "content": "hi"}],
                    "output_config": {"effort": "low"},
                },
            )
            assert r4.status == 200

    assert seen == [
        ("vendor/chat-max", "max"),
        ("vendor/chat-max", "max"),
        ("vendor/chat-plain", "low"),
        ("vendor/chat-max", "max"),
    ]

