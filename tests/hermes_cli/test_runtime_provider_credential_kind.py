"""Resolver contract tests for credential provenance; values are never printed."""

from __future__ import annotations

import json

import pytest

from hermes_cli import runtime_provider as rp


@pytest.fixture
def runtime_home(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENROUTER_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    return home


def write_config(home, model, *, rows=()):
    (home / "config.yaml").write_text(json.dumps({"model": model}))
    if rows:
        (home / "auth.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "credential_pool": {
                        "openrouter": [
                            {
                                "id": f"row{i}",
                                "label": f"row{i}",
                                "auth_type": row.get("auth_type", "api_key"),
                                "source": "manual",
                                "priority": i,
                                **row,
                            }
                            for i, row in enumerate(rows)
                        ]
                    },
                }
            )
        )


def test_openrouter_provenance_tracks_the_winning_candidate(runtime_home, monkeypatch):
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-" + "x" * 32)
    write_config(runtime_home, {"provider": "openrouter", "default": "model-x"})
    result = rp.resolve_runtime_provider(requested="openrouter")
    assert (
        result["provider"],
        result["base_url"],
        result["api_mode"],
        result["credential_kind"],
    ) == ("openrouter", "https://openrouter.ai/api/v1", "chat_completions", "api_key")
    explicit = rp.resolve_runtime_provider(
        requested="openrouter", explicit_api_key="sk-or-v1-" + "y" * 32
    )
    assert (explicit["api_key"], explicit["credential_kind"]) == (
        "sk-or-v1-" + "y" * 32,
        "api_key",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-or-v1-" + "w" * 32)
    legacy = rp.resolve_runtime_provider(requested="openrouter")
    assert (
        legacy["provider"],
        legacy["base_url"],
        legacy["api_mode"],
        legacy["credential_kind"],
    ) == ("openrouter", "https://openrouter.ai/api/v1", "chat_completions", "unknown")


def test_pool_provenance_survives_alias_and_env_seeding(runtime_home, monkeypatch):
    from agent.credential_pool import load_pool

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-" + "z" * 32)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    write_config(runtime_home, {"provider": "openrouter", "default": "model-x"})
    pool = load_pool("openrouter")
    assert pool.has_credentials()
    result = rp.resolve_runtime_provider(requested="openrouter")
    assert (
        result["provider"],
        result["base_url"],
        result["api_mode"],
        result["credential_kind"],
    ) == ("openrouter", "https://openrouter.ai/api/v1", "chat_completions", "pool")


def test_oauth_process_and_app_server_replace_key_like_provenance(
    runtime_home, monkeypatch
):
    write_config(runtime_home, {"provider": "openai-codex", "default": "codex-x"})
    monkeypatch.setattr(
        rp,
        "resolve_codex_runtime_credentials",
        lambda: {
            "api_key": "opaque",
            "base_url": rp.DEFAULT_CODEX_BASE_URL,
            "source": "test",
        },
    )
    oauth = rp.resolve_runtime_provider(requested="openai-codex")
    assert (oauth["provider"], oauth["api_mode"], oauth["credential_kind"]) == (
        "openai-codex",
        "codex_responses",
        "oauth",
    )
    monkeypatch.setattr(
        rp,
        "_get_model_config",
        lambda: {
            "provider": "openai-codex",
            "default": "codex-x",
            "openai_runtime": "codex_app_server",
        },
    )
    app_server = rp.resolve_runtime_provider(requested="openai-codex")
    assert (
        app_server["provider"],
        app_server["api_mode"],
        app_server["credential_kind"],
    ) == ("openai-codex", "codex_app_server", "app_server")


@pytest.mark.parametrize(
    ("provider", "api_mode", "base_url", "credential_kind"),
    [
        (
            "nous",
            "chat_completions",
            "https://inference-api.nousresearch.com/v1",
            "oauth",
        ),
        ("xai-oauth", "codex_responses", rp.DEFAULT_XAI_OAUTH_BASE_URL, "oauth"),
        ("qwen-oauth", "chat_completions", rp.DEFAULT_QWEN_BASE_URL, "oauth"),
    ],
)
def test_oauth_provider_families_keep_oauth_provenance(
    runtime_home, monkeypatch, provider, api_mode, base_url, credential_kind
):
    write_config(runtime_home, {"provider": provider, "default": "model-x"})
    spec = rp._OAUTH_RUNTIME_PROVIDERS[provider]
    monkeypatch.setitem(
        rp._OAUTH_RUNTIME_PROVIDERS,
        provider,
        rp._OAuthRuntimeSpec(
            lambda: {"api_key": "fake-oauth-token", "base_url": base_url},
            api_mode,
            spec.default_source,
            spec.expiry_key,
            spec.failure_msg,
        ),
    )
    result = rp.resolve_runtime_provider(requested=provider)
    assert (
        result["provider"],
        result["base_url"],
        result["api_mode"],
        result["credential_kind"],
    ) == (provider, base_url, api_mode, credential_kind)


def test_local_and_unknown_results_do_not_certify(runtime_home, monkeypatch):
    write_config(
        runtime_home,
        {
            "provider": "custom",
            "default": "local-x",
            "base_url": "http://127.0.0.1:8765/v1",
        },
    )
    monkeypatch.setattr(
        rp,
        "_get_model_config",
        lambda: {
            "provider": "custom",
            "default": "local-x",
            "base_url": "http://127.0.0.1:8765/v1",
        },
    )
    monkeypatch.setattr(
        rp, "_try_resolve_from_custom_pool", lambda *args, **kwargs: None
    )
    result = rp.resolve_runtime_provider(requested="custom")
    assert (
        result["provider"],
        result["base_url"],
        result["api_mode"],
        result["credential_kind"],
    ) == ("custom", "http://127.0.0.1:8765/v1", "chat_completions", "no_auth")
