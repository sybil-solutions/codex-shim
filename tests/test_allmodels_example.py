from __future__ import annotations

import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim.server import ShimServer
from codex_shim.settings import ModelSettings


EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "allmodels-responses.models.json"


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", tmp_path / "missing-auth.json")
    monkeypatch.setattr("codex_shim.server.DEFAULT_CODEX_AUTH", tmp_path / "missing-auth.json")
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_MODELS_CACHE", tmp_path / "missing-models-cache.json")
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CURSOR_API_KEY_FILE", tmp_path / "missing-cursor-key")
    monkeypatch.delenv("CURSOR_API_KEY", raising=False)


def test_allmodels_example_loads_through_model_settings(monkeypatch, isolated_env):
    monkeypatch.setenv("ALLMODELS_API_KEY", "synthetic-allmodels-key")

    models = ModelSettings(EXAMPLE_PATH).load()

    assert [(m.slug, m.model) for m in models] == [
        ("allmodels-kimi-k3-1-pro-abliterated", "moonshotai/kimi-k3.1-pro-abliterated"),
        ("allmodels-deepseek-v4-1-flash-abliterated", "deepseek/deepseek-v4.1-flash-abliterated"),
    ]
    for model in models:
        assert model.provider == "openai"
        assert model.wire_api == "responses"
        assert model.is_responses is True
        assert model.is_openai_chat is False
        assert model.base_url == "https://api.allmodels.io/oai"
        assert model.api_key == "synthetic-allmodels-key"
        assert model.reasoning_effort == "max"


async def test_allmodels_example_routes_both_models_to_oai_responses(monkeypatch, tmp_path, isolated_env):
    seen = []

    async def upstream_responses(request: web.Request):
        body = await request.json()
        seen.append(
            {
                "path": request.path,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "model": body.get("model"),
                "reasoning": body.get("reasoning"),
            }
        )
        return web.json_response(
            {
                "id": f"resp_am_{len(seen)}",
                "object": "response",
                "model": body["model"],
                "status": "completed",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "mock ok"}],
                    }
                ],
            }
        )

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)

    monkeypatch.setenv("ALLMODELS_API_KEY", "synthetic-allmodels-key")
    raw_example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    async with TestServer(upstream_app) as upstream:
        for row in raw_example["models"]:
            row["base_url"] = f"http://127.0.0.1:{upstream.port}/oai"
        local_cfg = tmp_path / "models.json"
        local_cfg.write_text(json.dumps(raw_example), encoding="utf-8")

        shim = ShimServer(settings_path=local_cfg)
        async with TestClient(TestServer(shim.app())) as client:
            for slug in (
                "allmodels-kimi-k3-1-pro-abliterated",
                "allmodels-deepseek-v4-1-flash-abliterated",
            ):
                resp = await client.post(
                    "/v1/responses",
                    headers={
                        "Authorization": "Bearer chatgpt-leak",
                        "chatgpt-account-id": "acct-leak",
                        "session_id": "sess-leak",
                    },
                    json={
                        "model": slug,
                        "input": "hello",
                        "reasoning": {"effort": "low", "summary": "auto"},
                        "stream": False,
                    },
                )
                assert resp.status == 200
                data = await resp.json()
                assert data["model"] == slug

    assert [entry["path"] for entry in seen] == ["/oai/responses", "/oai/responses"]
    assert [entry["model"] for entry in seen] == [
        "moonshotai/kimi-k3.1-pro-abliterated",
        "deepseek/deepseek-v4.1-flash-abliterated",
    ]
    for entry in seen:
        assert entry["reasoning"] == {"effort": "max", "summary": "auto"}
        assert entry["headers"]["authorization"] == "Bearer synthetic-allmodels-key"
        assert "chatgpt-account-id" not in entry["headers"]
        assert "session_id" not in entry["headers"]


async def test_allmodels_example_surfaces_402_without_retry(monkeypatch, tmp_path, isolated_env):
    calls = 0

    async def upstream_responses(_request: web.Request):
        nonlocal calls
        calls += 1
        return web.json_response({"error": {"message": "insufficient credit"}}, status=402)

    upstream_app = web.Application()
    upstream_app.router.add_post("/oai/responses", upstream_responses)

    monkeypatch.setenv("ALLMODELS_API_KEY", "synthetic-allmodels-key")
    raw_example = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))

    async with TestServer(upstream_app) as upstream:
        for row in raw_example["models"]:
            row["base_url"] = f"http://127.0.0.1:{upstream.port}/oai"
        local_cfg = tmp_path / "models.json"
        local_cfg.write_text(json.dumps(raw_example), encoding="utf-8")

        shim = ShimServer(settings_path=local_cfg)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={
                    "model": "allmodels-kimi-k3-1-pro-abliterated",
                    "input": "hello",
                    "stream": False,
                },
            )
            assert resp.status == 402
            assert await resp.json() == {"error": {"message": "insufficient credit"}}

    assert calls == 1
