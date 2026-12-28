from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from . import router as router_module
from .settings import (
    CHATGPT_MODEL_SLUG,
    FALLBACK_CHATGPT_DISPLAY_NAMES,
    FALLBACK_CHATGPT_PASSTHROUGH_SLUGS,
    PROVIDER_NAME,
    ShimModel,
    _is_listed_gpt_model,
    _minimal_chatgpt_passthrough_entry,
    available_model_slugs,
    chatgpt_passthrough_available,
    default_model_slug,
    load_cached_chatgpt_models,
    usable_byok_models,
)
from .cursor_passthrough import cursor_catalog_entry, cursor_passthrough_available


PLAN_TIERS = ["free", "plus", "pro", "team", "business", "enterprise"]


def catalog_entry(model: ShimModel) -> dict:
    context = model.max_context_limit or _default_context(model)
    compact = max(8_000, int(context * 0.8))
    truncation = min(64_000, max(8_000, int(context * 0.32)))
    reasoning = _reasoning_effort(model)
    return {
        "slug": model.slug,
        "display_name": model.display_name,
        "description": f"{model.display_name} via local Codex shim.",
        "context_window": context,
        "max_context_window": context,
        "auto_compact_token_limit": compact,
        "truncation_policy": {"mode": "tokens", "limit": truncation},
        "default_reasoning_level": reasoning,
        "supported_reasoning_levels": [
            {"effort": "low", "description": "Faster, lighter reasoning"},
            {"effort": "medium", "description": "Balanced speed and reasoning"},
            {"effort": "high", "description": "Deeper reasoning"},
            {"effort": "xhigh", "description": "Maximum reasoning where supported"},
        ],
        "default_reasoning_summary": "none",
        "reasoning_summary_format": "none",
        "supports_reasoning_summaries": False,
        "default_verbosity": "low",
        "support_verbosity": False,
        "apply_patch_tool_type": "freeform",
        "web_search_tool_type": "text_and_image",
        "supports_search_tool": False,
        "supports_parallel_tool_calls": True,
        "experimental_supported_tools": [],
        "input_modalities": ["text"] if model.no_image_support else ["text", "image"],
        "supports_image_detail_original": not model.no_image_support,
        "shell_type": "shell_command",
        "visibility": "list",
        "minimal_client_version": "0.0.1",
        "supported_in_api": True,
        "availability_nux": None,
        "upgrade": None,
        "priority": max(1, 1000 - model.index),
        "prefer_websockets": False,
        "available_in_plans": PLAN_TIERS,
        "base_instructions": "You are a coding agent running in Codex through a local BYOK shim.",
        "model_messages": {
            "instructions_template": (
                "You are Codex running on {model_name} through a local all-model shim. "
                "Be a helpful, direct coding collaborator."
            ),
            "instructions_variables": {"model_name": model.display_name},
        },
    }


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text)
            tmp.flush()
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _is_byok_catalog_entry(entry: dict) -> bool:
    base_instructions = str(entry.get("base_instructions") or "")
    description = str(entry.get("description") or "")
    return "local BYOK shim" in base_instructions or description.endswith("via local Codex shim.")


def _load_existing_catalog_gpt_entries(
    path: Path,
    *,
    exclude_slugs: set[str] | None = None,
) -> list[dict]:
    """Extract previously written listed GPT/Codex entries from an existing catalog."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    models = data.get("models")
    if not isinstance(models, list):
        return []
    excluded = exclude_slugs or set()
    return [
        dict(model)
        for model in models
        if isinstance(model, dict)
        and _is_listed_gpt_model(model)
        and not _is_byok_catalog_entry(model)
        and str(model.get("slug") or "").strip() not in excluded
    ]


def _normalize_chatgpt_entries(raw_entries: list[dict]) -> list[dict]:
    entries: list[dict] = []
    for raw in raw_entries:
        slug = str(raw.get("slug") or "")
        display_name = str(raw.get("display_name") or slug)
        entry = {
            **_minimal_chatgpt_passthrough_entry(slug, display_name),
            **raw,
        }
        entry["visibility"] = "list"
        entry.setdefault("available_in_plans", PLAN_TIERS)
        entry.setdefault("minimal_client_version", "0.0.1")
        entry.setdefault("supported_in_api", True)
        if entry.get("slug") == CHATGPT_MODEL_SLUG:
            entry["isDefault"] = True
            entry["priority"] = max(int(entry.get("priority") or 0), 10000)
        entries.append(entry)
    return entries


def chatgpt_passthrough_entries(
    cache_path: Path | None = None,
    *,
    fallback_catalog_path: Path | None = None,
    exclude_slugs: set[str] | None = None,
) -> list[dict]:
    """Catalog entries for GPT models routed through ChatGPT passthrough."""
    raw_entries, source = load_cached_chatgpt_models(cache_path)
    if source == "cache":
        return _normalize_chatgpt_entries(raw_entries)
    if fallback_catalog_path is not None:
        existing = _load_existing_catalog_gpt_entries(
            fallback_catalog_path,
            exclude_slugs=exclude_slugs,
        )
        if existing:
            return _normalize_chatgpt_entries(existing)
    fallback = [
        _minimal_chatgpt_passthrough_entry(
            slug,
            FALLBACK_CHATGPT_DISPLAY_NAMES.get(slug, slug),
        )
        for slug in FALLBACK_CHATGPT_PASSTHROUGH_SLUGS
    ]
    return _normalize_chatgpt_entries(fallback)


def chatgpt_passthrough_entry() -> dict:
    """Catalog entry for the default GPT-5.5 ChatGPT passthrough model."""
    for entry in chatgpt_passthrough_entries():
        if entry.get("slug") == CHATGPT_MODEL_SLUG:
            return entry
    return chatgpt_passthrough_entries()[0]


def build_catalog_payload(
    models: list[ShimModel],
    *,
    router_config=None,
    cache_path: Path | None = None,
    existing_catalog_path: Path | None = None,
) -> dict:
    """Build the merged catalog payload with deterministic slug deduplication."""
    entries: list[dict] = []
    seen_slugs: set[str] = set()

    def _append(entry: dict) -> None:
        slug = str(entry.get("slug") or "").strip()
        if not slug or slug in seen_slugs:
            return
        seen_slugs.add(slug)
        entries.append(entry)

    if router_config is not None and router_module.router_is_active(router_config, available_model_slugs(models)):
        _append(router_module.router_catalog_entry(router_config))
    if chatgpt_passthrough_available():
        for entry in chatgpt_passthrough_entries(
            cache_path=cache_path,
            fallback_catalog_path=existing_catalog_path,
            exclude_slugs={m.slug for m in models},
        ):
            _append(entry)
    if cursor_passthrough_available():
        entry = cursor_catalog_entry()
        entry["isDefault"] = not chatgpt_passthrough_available()
        _append(entry)
    for model in usable_byok_models(models):
        _append(catalog_entry(model))
    return {"models": entries}


def write_catalog(
    models: list[ShimModel],
    path: Path,
    router_config=None,
    *,
    cache_path: Path | None = None,
) -> Path:
    payload = build_catalog_payload(
        models,
        router_config=router_config,
        cache_path=cache_path,
        existing_catalog_path=path,
    )
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    _atomic_write_text(path, text)
    return path


def refresh_catalog_if_changed(
    models: list[ShimModel],
    path: Path,
    router_config=None,
    *,
    cache_path: Path | None = None,
) -> bool:
    """Atomically rewrite ``path`` only when the rendered catalog text changes."""
    payload = build_catalog_payload(
        models,
        router_config=router_config,
        cache_path=cache_path,
        existing_catalog_path=path,
    )
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == text:
                return False
        except (OSError, UnicodeDecodeError):
            pass
    _atomic_write_text(path, text)
    return True


def write_config(models: list[ShimModel], path: Path, catalog_path: Path, port: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        default_slug = default_model_slug(models)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    text = f'''# Generated by codex-shim. This file is opt-in and is not ~/.codex/config.toml.
model = "{_toml_escape(default_slug)}"
model_provider = "{PROVIDER_NAME}"
model_catalog_json = "{_toml_escape(str(catalog_path))}"

[model_providers.{PROVIDER_NAME}]
name = "Codex Shim"
base_url = "http://127.0.0.1:{port}/v1"
wire_api = "responses"
experimental_bearer_token = "dummy"
request_max_retries = 3
stream_max_retries = 3
stream_idle_timeout_ms = 600000
'''
    path.write_text(text)
    return path


def codex_config_overrides(catalog_path: Path, default_slug: str, port: int) -> list[str]:
    return [
        f'model="{_toml_escape(default_slug)}"',
        f'model_provider="{PROVIDER_NAME}"',
        f'model_catalog_json="{_toml_escape(str(catalog_path))}"',
        f'model_providers.{PROVIDER_NAME}.name="Codex Shim"',
        f'model_providers.{PROVIDER_NAME}.base_url="http://127.0.0.1:{port}/v1"',
        f'model_providers.{PROVIDER_NAME}.wire_api="responses"',
        f'model_providers.{PROVIDER_NAME}.experimental_bearer_token="dummy"',
        f'model_providers.{PROVIDER_NAME}.request_max_retries=3',
        f'model_providers.{PROVIDER_NAME}.stream_max_retries=3',
        f'model_providers.{PROVIDER_NAME}.stream_idle_timeout_ms=600000',
    ]


def _default_context(model: ShimModel) -> int:
    lower = f"{model.model} {model.display_name}".lower()
    if "claude" in lower:
        return 200_000
    if "gpt-5" in lower:
        return 400_000
    if "gemini" in lower:
        return 1_000_000
    return 128_000


def _reasoning_effort(model: ShimModel) -> str:
    lower = model.display_name.lower()
    if "xhigh" in lower or "x-high" in lower:
        return "xhigh"
    if "high" in lower:
        return "high"
    if "medium" in lower:
        return "medium"
    if "low" in lower:
        return "low"
    return "medium"


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
