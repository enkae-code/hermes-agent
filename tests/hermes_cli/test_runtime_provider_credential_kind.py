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


def test_openrouter_uses_the_active_profiles_dotenv(runtime_home, tmp_path, monkeypatch):
    from gateway.session_local import profile_env_scope

    peer = tmp_path / "peer"
    peer.mkdir()
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-stale")
    monkeypatch.setenv("OPENROUTER_BASE_URL", rp.OPENROUTER_BASE_URL)
    for home, marker in ((runtime_home, "fixture-primary"), (peer, "fixture-peer")):
        write_config(home, {"provider": "openrouter", "default": "vendor/model"})
        (home / ".env").write_text(
            f"OPENROUTER_API_KEY={marker}\nOPENROUTER_BASE_URL={rp.OPENROUTER_BASE_URL}\n"
        )

    with profile_env_scope(peer):
        assert rp.resolve_runtime_provider(requested="openrouter")["api_key"] == "fixture-peer"
    assert rp.resolve_runtime_provider(requested="openrouter")["api_key"] == "fixture-primary"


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
    automatic = rp.resolve_runtime_provider(requested="auto")
    assert (automatic["api_key"], automatic["credential_kind"]) == (
        result["api_key"],
        "unknown",
    )
    mirror = "https://mirror.invalid/v1"
    with monkeypatch.context() as env:
        env.setenv("OPENROUTER_BASE_URL", mirror)
        proxied = rp.resolve_runtime_provider(requested="openrouter")
        assert (
            proxied["base_url"],
            proxied["api_key"],
            proxied["credential_kind"],
        ) == (
            mirror,
            result["api_key"],
            "unknown",
        )
        entry_key = "sk-or-v1-" + "c" * 32
        config = {
            "model": {"provider": "openrouter", "default": "model-x"},
            "providers": {"fixture": {"base_url": mirror, "api_key": entry_key}},
        }
        with rp.frozen_runtime_config(config):
            declared = rp.resolve_runtime_provider(requested="openrouter")
        assert (declared["api_key"], declared["credential_kind"]) == (
            entry_key,
            "unknown",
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


@pytest.fixture
def static_route(runtime_home, monkeypatch):
    import providers

    providers.list_providers()
    model = {"provider": "openrouter", "default": "vendor/model"}
    monkeypatch.setenv("OPENROUTER_BASE_URL", rp.OPENROUTER_BASE_URL)
    monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
    (runtime_home / ".env").write_text("OPENROUTER_API_KEY=sk-or-" + "Ab_9-xyZ" * 4)
    with rp.frozen_runtime_config({"model": model}):
        yield lambda: rp.resolve_runtime_provider(
            requested="openrouter", target_model=model["default"], static_admission=True
        )


@pytest.mark.parametrize(
    "state",
    [
        "cold",
        "unchecked",
        "unsettled",
        "stale",
        "undiscovered",
        "discovering",
        "reenabled",
    ],
)
def test_static_requires_completed_layer(
    static_route, runtime_home, monkeypatch, state
):
    import os

    import providers

    plugins = runtime_home / "plugins"
    plugins.mkdir(exist_ok=True)
    config = runtime_home / "config.yaml"
    if state == "reenabled":
        shadow = plugins / "model-providers" / "shadow"
        shadow.mkdir(parents=True)
        (shadow / "__init__.py").write_text(
            "from providers import register_provider\n"
            "from providers.base import ProviderProfile\n"
            "register_provider(ProviderProfile(name='openrouter', auth_type='external_process'))\n"
        )
        config.write_text("plugins: {disabled: [shadow]}\n")
        os.utime(shadow.parent, (100, 100))
    os.utime(plugins, (100, 100))
    providers.refresh_bound_home()
    layer, home, key = providers._bound_home_layer()
    assert home is not None and home == runtime_home
    assert layer.stamp_checked_at is not None
    assert layer.stamps == providers._plugin_dir_stamps(home)
    monkeypatch.setattr(
        providers, "_scan_home_layer", lambda *a, **k: pytest.fail("home discovery")
    )
    monkeypatch.setattr(
        providers, "_discover_providers", lambda: pytest.fail("process discovery")
    )
    assert static_route()["credential_kind"] == "api_key"

    invalidate = {
        "cold": lambda: monkeypatch.delitem(providers._HOME_LAYERS, key),
        "unchecked": lambda: monkeypatch.setattr(layer, "stamp_checked_at", None),
        "unsettled": lambda: monkeypatch.setattr(layer, "stamps", ()),
        "stale": lambda: os.utime(plugins, (200, 200)),
        "undiscovered": lambda: monkeypatch.setattr(providers, "_discovered", False),
        "discovering": lambda: monkeypatch.setattr(providers, "_discovering", True),
        "reenabled": lambda: config.write_text("plugins: {disabled: []}\n"),
    }
    invalidate[state]()
    if state == "reenabled":
        assert layer.disabled == {"shadow"}
        assert layer.stamps == providers._plugin_dir_stamps(home)
        assert providers._skipped_plugin_enabled(layer)
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()


def test_static_refuses_failed_scan_until_refresh(
    static_route, runtime_home, monkeypatch
):
    import os
    from pathlib import Path

    import providers

    plugins = runtime_home / "plugins"
    plugins.mkdir(exist_ok=True)
    os.utime(plugins, (100, 100))
    providers.refresh_bound_home()
    layer = providers._bound_home_layer()[0]
    assert static_route()["credential_kind"] == "api_key"
    iterdir = Path.iterdir

    def fail_plugins(path):
        if path == plugins:
            raise OSError("plugin enumeration failed")
        return iterdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", fail_plugins)
        with pytest.raises(OSError, match="plugin enumeration failed"):
            providers.refresh_bound_home()
    assert layer.stamps == providers._plugin_dir_stamps(runtime_home)
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()

    # Only the stamp check is forced: unchanged stamps must still retry the scan.
    providers._home_layer(force_stamp_check=True)
    assert static_route()["credential_kind"] == "api_key"


def test_static_refuses_running_scan(static_route, runtime_home, monkeypatch):
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    import providers
    from providers.plugin_reload import imports_in_flight

    plugin = runtime_home / "plugins" / "model-providers" / "fixture"
    plugin.mkdir(parents=True)
    for directory in (plugin.parent, plugin.parent.parent):
        os.utime(directory, (100, 100))
    providers.refresh_bound_home()
    layer = providers._bound_home_layer()[0]
    assert static_route()["credential_kind"] == "api_key"
    entered = threading.Event()
    release = threading.Event()

    def hold_import(path, source, *, home_key):
        assert path == plugin
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(providers, "_import_plugin_dir", hold_import)
    with ThreadPoolExecutor(max_workers=1) as worker:
        scan = worker.submit(copy_context().run, providers.refresh_bound_home)
        try:
            assert entered.wait(5)
            assert layer.stamps == providers._plugin_dir_stamps(runtime_home)
            assert not imports_in_flight()
            with pytest.raises(ValueError, match="^route_lock_unsupported$"):
                static_route()
        finally:
            release.set()
            scan.result(timeout=5)
    assert static_route()["credential_kind"] == "api_key"


def test_static_refuses_scan_during_lookup(static_route, monkeypatch):
    import providers

    assert static_route()["credential_kind"] == "api_key"

    class RescanOnLookup(dict):
        scanned = False

        def get(self, name, default=None):
            if name == "openrouter" and not self.scanned:
                self.scanned = True
                providers.refresh_bound_home()
            return super().get(name, default)

    bundled = RescanOnLookup(providers._BUNDLED)
    monkeypatch.setattr(providers, "_BUNDLED", bundled)
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()
    assert bundled.scanned
    assert static_route()["credential_kind"] == "api_key"


def test_static_refuses_process_env_only_key(static_route, runtime_home, monkeypatch):
    (runtime_home / ".env").write_text("")
    key = "sk-or-" + "Ab_9-xyZ" * 4
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    assert rp.resolve_runtime_provider(requested="openrouter")["api_key"] == key
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()


def test_static_requires_current_bundle(static_route, monkeypatch):
    import providers
    from providers.base import ProviderProfile

    assert static_route()["credential_kind"] == "api_key"
    monkeypatch.setitem(
        providers._REGISTRY, "openrouter", ProviderProfile(name="openrouter")
    )
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()


@pytest.mark.parametrize("owner", ["home", "home-refresh", "process"])
def test_static_refuses_endpoint_owner(static_route, monkeypatch, owner):
    import providers
    from agent.provider_route_hooks import route_profiles
    from providers.base import ProviderProfile

    class RefreshProfile(ProviderProfile):
        def refresh_runtime_credentials(self, *, reason):
            pytest.fail("credential refresh")

    assert providers.profile_for_host(rp.OPENROUTER_BASE_URL) is None
    assert static_route()["credential_kind"] == "api_key"
    layer = providers._bound_home_layer()[0]
    monkeypatch.setattr(layer, "registry", dict(layer.registry))
    unrelated = ProviderProfile(name="unrelated", hostnames=("other.invalid",))
    monkeypatch.setitem(layer.registry, unrelated.name, unrelated)
    assert static_route()["credential_kind"] == "api_key"

    profile = RefreshProfile if owner == "home-refresh" else ProviderProfile
    claimant = profile(name="endpoint-owner", hostnames=("openrouter.ai",))
    if owner == "process":
        monkeypatch.setitem(providers._REGISTRY, claimant.name, claimant)
        monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    else:
        target = providers._REGISTRATION_TARGET.set(layer)
        try:
            providers.register_provider(claimant)
        finally:
            providers._REGISTRATION_TARGET.reset(target)

    unlocked = rp.resolve_runtime_provider(requested="openrouter")
    assert unlocked["provider"] == "openrouter"
    assert unlocked["base_url"] == rp.OPENROUTER_BASE_URL
    assert providers.profile_for_host(unlocked["base_url"]) is claimant
    if owner == "home-refresh":
        assert claimant in route_profiles(
            "refresh_runtime_credentials", unlocked["provider"], unlocked["base_url"]
        )
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()


def test_static_mirror_before_key_lookup(static_route, monkeypatch):
    from unittest.mock import Mock

    from hermes_cli import config

    reads = Mock(wraps=config.get_env_value_prefer_dotenv)
    monkeypatch.setattr(config, "get_env_value_prefer_dotenv", reads)
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://mirror.invalid/v1")
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()
    reads.assert_not_called()


def test_static_registered_alias(static_route, monkeypatch):
    import providers
    from providers.base import ProviderProfile

    layer = providers._bound_home_layer()[0]
    monkeypatch.setattr(layer, "registry", dict(layer.registry))
    monkeypatch.setattr(layer, "aliases", dict(layer.aliases))
    monkeypatch.setattr(
        providers, "_discover_providers", lambda: pytest.fail("discovery")
    )
    assert static_route()["credential_kind"] == "api_key"
    target = providers._REGISTRATION_TARGET.set(layer)
    try:
        providers.register_provider(
            ProviderProfile(name="qwen-oauth", aliases=("openrouter",))
        )
    finally:
        providers._REGISTRATION_TARGET.reset(target)
    monkeypatch.setattr(
        rp, "_resolve_openrouter_runtime", lambda **_: pytest.fail("credential lookup")
    )
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()


@pytest.mark.parametrize(
    "suffix",
    ["", "a" * 31, "a" * 32 + "!"],
    ids=["bare", "short", "invalid-character"],
)
def test_static_key_shape_only(static_route, runtime_home, suffix):
    key = "sk-or-" + suffix
    (runtime_home / ".env").write_text(f"OPENROUTER_API_KEY={key}")
    assert rp.resolve_runtime_provider(requested="openrouter")["api_key"] == key
    with pytest.raises(ValueError, match="^route_lock_unsupported$"):
        static_route()


@pytest.mark.parametrize("explicit", [False, True])
def test_azure_api_key_mode(runtime_home, monkeypatch, explicit):
    model = {"provider": "azure-foundry", "base_url": "https://foundry.invalid/v1"}
    write_config(runtime_home, model)
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "fake-configured-key")
    result = rp.resolve_runtime_provider(
        requested="azure-foundry",
        explicit_api_key="fake-supplied-key" if explicit else None,
    )
    assert (result["auth_mode"], result["credential_kind"]) == ("api_key", "api_key")
    with (
        rp.frozen_runtime_config({"model": model}),
        pytest.raises(ValueError, match="^route_lock_unsupported$"),
    ):
        rp.resolve_runtime_provider(requested="azure-foundry", static_admission=True)


def test_direct_alias_preserves_pool_winner(runtime_home, monkeypatch):
    from hermes_cli.auth import write_credential_pool

    url = "https://alias.invalid/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-env")
    write_credential_pool(
        "fixture",
        [
            {
                "id": "row",
                "source": "manual",
                "auth_type": "api_key",
                "access_token": "fixture-pool",
            }
        ],
    )
    config = {"providers": {"fixture": {"base_url": url}}}
    with rp.frozen_runtime_config(config):
        result = rp.resolve_runtime_provider(requested="openai")
    assert result["source"] == "direct-alias" and result["base_url"] == url
    assert result["credential_kind"] == "pool"
    assert result["api_key"] == "fixture-pool"


def test_pool_provenance_survives_env_seeding(runtime_home, monkeypatch):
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


def test_runtime_default_is_unknown():
    result = rp._runtime(
        "custom", "chat_completions", "https://example.test/v1", "opaque"
    )
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == ("unknown", "custom", "https://example.test/v1", "chat_completions")


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (rp._explicit_codex, "oauth"),
        (rp._explicit_qwen, "oauth"),
        (rp._explicit_nous, "oauth"),
        (rp._explicit_anthropic, "unknown"),
    ],
)
def test_explicit_provider_builders_keep_their_auth_contract(
    runtime_home, monkeypatch, builder, expected
):
    monkeypatch.setattr(rp.auth_mod, "get_provider_auth_state", lambda _provider: {})
    monkeypatch.setattr(
        rp,
        "resolve_codex_runtime_credentials",
        lambda: {"api_key": "fake", "base_url": "https://auth.test"},
    )
    monkeypatch.setattr(
        rp,
        "resolve_qwen_runtime_credentials",
        lambda: {"api_key": "fake", "base_url": "https://auth.test"},
    )
    monkeypatch.setattr(
        rp,
        "_resolve_nous_creds",
        lambda: {"api_key": "fake", "base_url": "https://auth.test"},
    )
    result = builder(
        "provider", {}, "fake-explicit", "https://service.test/v1", "model-x"
    )
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == (
        expected,
        {
            rp._explicit_codex: "openai-codex",
            rp._explicit_qwen: "qwen-oauth",
            rp._explicit_nous: "nous",
            rp._explicit_anthropic: "anthropic",
        }[builder],
        "https://service.test/v1",
        {
            rp._explicit_codex: "codex_responses",
            rp._explicit_qwen: "chat_completions",
            rp._explicit_nous: "chat_completions",
            rp._explicit_anthropic: "anthropic_messages",
        }[builder],
    )


def test_azure_foundry_string_and_entra_callable_arms(runtime_home, monkeypatch):
    from hermes_cli import runtime_provider_backends as backends

    monkeypatch.setattr(
        rp,
        "_get_model_config",
        lambda: {
            "provider": "azure-foundry",
            "base_url": "https://resource.azure.com/openai",
            "auth_mode": "api_key",
        },
    )
    monkeypatch.setattr(
        backends, "_azure_foundry_api_key", lambda _rp, _key: "fake-key"
    )
    monkeypatch.setattr(
        backends, "_azure_entra_credentials", lambda _cfg: lambda: "fake-token"
    )
    entra_config = {
        "provider": "azure-foundry",
        "base_url": "https://resource.azure.com/openai",
        "auth_mode": "entra_id",
    }
    entra = backends._resolve_azure_foundry_runtime(
        requested_provider="azure-foundry", model_cfg=entra_config
    )
    string = backends._resolve_azure_foundry_runtime(
        requested_provider="azure-foundry",
        model_cfg=entra_config,
        explicit_api_key="fake-key",
    )
    assert (
        string["credential_kind"],
        string["provider"],
        string["base_url"],
        string["api_mode"],
    ) == (
        "api_key",
        "azure-foundry",
        "https://resource.azure.com/openai",
        "chat_completions",
    )
    assert (
        entra["credential_kind"],
        entra["provider"],
        entra["base_url"],
        entra["api_mode"],
    ) == (
        "oauth",
        "azure-foundry",
        "https://resource.azure.com/openai",
        "chat_completions",
    )


def test_anthropic_azure_shortcut_is_unknown(runtime_home, monkeypatch):
    monkeypatch.setattr(rp, "_azure_anthropic_env_key", lambda _cfg: "fake-key")
    result = rp._resolve_requested_shortcuts(
        "anthropic", None, "https://resource.azure.com/anthropic", None
    )
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == (
        "unknown",
        "anthropic",
        "https://resource.azure.com/anthropic",
        "anthropic_messages",
    )


def test_registry_env_and_placeholder_arms_keep_provenance(runtime_home, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        rp,
        "resolve_api_key_provider_credentials",
        lambda provider: {
            "api_key": "" if provider == "actual" else "fake-key",
            "base_url": f"https://{provider}.test/v1",
        },
    )
    monkeypatch.setattr(
        rp,
        "_config_base_url_for_provider",
        lambda _cfg, provider: (
            "http://127.0.0.1:8765/v1" if provider == "actual" else ""
        ),
    )
    monkeypatch.setattr(rp, "is_actual_local_base_url", lambda _url: True)
    monkeypatch.setattr(rp, "_owned_url_credential", lambda *_args: (False, ""))
    monkeypatch.setattr(
        rp, "_api_key_provider_api_mode", lambda *_args, **_kwargs: "chat_completions"
    )
    monkeypatch.setattr(rp, "_finalize_base_url", lambda _provider, _mode, url: url)
    monkeypatch.setattr(rp, "_actual_url", lambda _provider, url: url)
    cfg = SimpleNamespace(api_key_env_vars=(), inference_base_url="")
    local = rp._api_key_provider_runtime(
        "actual", cfg, "actual", {"provider": "actual"}, "model-x"
    )
    keyed = rp._api_key_provider_runtime(
        "lmstudio", cfg, "lmstudio", {"provider": "lmstudio"}, "model-x"
    )
    assert (
        local["credential_kind"],
        local["provider"],
        local["base_url"],
        local["api_mode"],
    ) == ("no_auth", "actual", "http://127.0.0.1:8765/v1", "chat_completions")
    assert (
        keyed["credential_kind"],
        keyed["provider"],
        keyed["base_url"],
        keyed["api_mode"],
    ) == ("unknown", "lmstudio", "https://lmstudio.test/v1", "chat_completions")


def test_openrouter_explicit_and_empty_candidates_are_unknown(
    runtime_home, monkeypatch
):
    write_config(runtime_home, {"provider": "openrouter", "default": "model-x"})
    for explicit_key, url in (
        ("opaque-explicit", rp.OPENROUTER_BASE_URL),
        (None, rp.OPENROUTER_BASE_URL),
        ("sk-or-v1-" + "m" * 32, "https://mirror.invalid/v1"),
    ):
        monkeypatch.setenv("OPENROUTER_BASE_URL", url)
        result = rp.resolve_runtime_provider(
            requested="openrouter", explicit_api_key=explicit_key
        )
        assert result["api_key"] == (explicit_key or "")
        assert (
            result["credential_kind"],
            result["provider"],
            result["base_url"],
            result["api_mode"],
        ) == ("unknown", "openrouter", url, "chat_completions")


def test_moa_shortcut_has_no_credentials(runtime_home):
    result = rp._resolve_requested_shortcuts("moa", None, None, None)
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == ("no_auth", "moa", "moa://local", "chat_completions")


def test_vertex_shortcut_marks_deferred_and_eager_tokens_oauth(
    runtime_home, monkeypatch
):
    from types import SimpleNamespace
    import sys

    monkeypatch.setitem(
        sys.modules,
        "agent.vertex_adapter",
        SimpleNamespace(
            get_vertex_config=lambda: ("fake-token", "https://vertex.test/v1"),
            get_vertex_base_url=lambda: "https://vertex.test/v1",
            vertex_access_token=lambda: "fake-token",
        ),
    )
    import agent.vertex_adapter as vertex

    eager = rp._resolve_vertex_runtime("vertex")
    with rp.deferred_token_mint():
        deferred = rp._resolve_vertex_runtime("vertex")
    for result in (eager, deferred):
        assert (
            result["credential_kind"],
            result["provider"],
            result["base_url"],
            result["api_mode"],
        ) == ("oauth", "vertex", "https://vertex.test/v1", "chat_completions")


def test_external_process_rung_marks_process_login(runtime_home, monkeypatch):
    from hermes_cli import runtime_provider_backends as backends

    monkeypatch.setattr(
        rp,
        "resolve_external_process_provider_credentials",
        lambda *_args, **_kwargs: {
            "credential_pool": None,
            "base_url": "https://process.test",
            "api_key": "fake-login",
            "command": "provider-cli",
            "args": ["serve"],
            "source": "process",
        },
    )
    result = backends._resolve_external_process_runtime("external", "external")
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == ("external_process", "external", "https://process.test", "chat_completions")


@pytest.mark.parametrize(
    "provider,placeholder",
    [
        ("actual", rp.ACTUAL_LOCAL_NOAUTH_PLACEHOLDER),
        ("lmstudio", rp.auth_mod.LMSTUDIO_NOAUTH_PLACEHOLDER),
        ("llamacpp", "no-key-required"),
    ],
)
def test_local_key_origin(runtime_home, monkeypatch, provider, placeholder):
    write_config(runtime_home, {"provider": provider, "default": "model-x"})
    for name in ("ACTUAL_API_KEY", "LM_STUDIO_API_KEY", "LMSTUDIO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ACTUAL_BASE_URL", rp.auth_mod.DEFAULT_ACTUAL_LOCAL_BASE_URL)
    if provider == "llamacpp":
        monkeypatch.setattr(
            "hermes_cli.local_runtime.endpoint.resolve_llamacpp_endpoint",
            lambda **_: {"base_url": "http://localhost:8765/v1", "api_key": ""},
        )
    for key, kind in ((None, "no_auth"), (placeholder, "unknown")):
        url = "https://remote.invalid/v1" if key and provider != "llamacpp" else None
        result = rp.resolve_runtime_provider(
            requested=provider, explicit_api_key=key, explicit_base_url=url
        )
        assert result["api_key"] == placeholder
        assert result["credential_kind"] == kind
        if url:
            assert result["provider"] == provider and result["base_url"] == url

    if provider == "llamacpp":
        return
    if provider == "actual":
        # Only the explicit URL is local, so the auth lookup cannot supply the placeholder.
        monkeypatch.setenv("ACTUAL_BASE_URL", "https://remote.invalid/v1")
    local = rp.resolve_runtime_provider(
        requested=provider, explicit_base_url="http://localhost:8765/v1"
    )
    assert local["api_key"] == placeholder and local["credential_kind"] == "no_auth"
    if provider == "lmstudio":
        url = "https://owner.invalid/v1"
        config = {
            "model": {"provider": provider, "base_url": url},
            "providers": {"fixture": {"base_url": url, "api_key": "fixture-owner"}},
        }
        with rp.frozen_runtime_config(config):
            owned = rp.resolve_runtime_provider(requested=provider)
        assert owned["source"] == "config:providers"
        assert owned["api_key"] == "fixture-owner"
        assert owned["credential_kind"] == "unknown"


def test_minimax_oauth_rung_keeps_oauth_provenance(runtime_home, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        rp,
        "PROVIDER_REGISTRY",
        {"minimax-oauth": SimpleNamespace(auth_type="oauth_minimax")},
    )
    monkeypatch.setattr(
        rp.auth_mod,
        "resolve_minimax_oauth_runtime_credentials",
        lambda: {
            "api_key": "fake-token",
            "base_url": "https://minimax.test/v1",
            "source": "oauth",
        },
    )
    result = rp._minimax_oauth_runtime("minimax-oauth", "minimax-oauth")
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == ("oauth", "minimax-oauth", "https://minimax.test/v1", "anthropic_messages")


def test_custom_pool_and_placeholder_keep_distinct_provenance(
    runtime_home, monkeypatch
):
    from hermes_cli import runtime_provider_custom as custom

    monkeypatch.setattr(
        custom, "_custom_pool_pick", lambda *_args: ("pool", object(), "fake-pool-key")
    )
    pool_result = custom._try_resolve_from_custom_pool(
        "https://custom.test/v1", "custom"
    )
    no_auth = custom._custom_runtime(rp, "http://127.0.0.1:8765/v1", "", None)
    keyed = custom._custom_runtime(rp, "https://custom.test/v1", "fake-key", None)
    assert (
        pool_result["credential_kind"],
        pool_result["provider"],
        pool_result["base_url"],
        pool_result["api_mode"],
    ) == ("pool", "custom", "https://custom.test/v1", "chat_completions")
    assert (
        no_auth["credential_kind"],
        no_auth["provider"],
        no_auth["base_url"],
        no_auth["api_mode"],
    ) == ("no_auth", "custom", "http://127.0.0.1:8765/v1", "chat_completions")
    assert (
        keyed["credential_kind"],
        keyed["provider"],
        keyed["base_url"],
        keyed["api_mode"],
    ) == ("unknown", "custom", "https://custom.test/v1", "chat_completions")


@pytest.mark.parametrize(
    ("candidate_env", "kind", "key", "expected"),
    [
        ("OPENROUTER_API_KEY", "api_key", "sk-or-v1-" + "a" * 32, "api_key"),
        ("OPENROUTER_API_KEY", "unknown", "opaque-openrouter-key", "unknown"),
        ("OPENAI_API_KEY", "unknown", "sk-or-v1-" + "c" * 32, "unknown"),
    ],
)
def test_openrouter_candidate_provenance_tracks_selected_candidate(
    runtime_home, monkeypatch, candidate_env, kind, key, expected
):
    from hermes_cli import runtime_provider_backends as backends

    monkeypatch.setattr(rp, "_get_model_config", dict)
    monkeypatch.setattr(rp, "_resolves_to_custom", lambda _name: False)
    monkeypatch.setattr(rp, "has_usable_secret", lambda value: bool(value))
    monkeypatch.setattr(
        rp,
        "looks_like_openrouter_key",
        lambda value: str(value).startswith("sk-or-v1-"),
    )
    monkeypatch.setattr(backends, "get_secret_str", lambda _name, _default="": "")
    monkeypatch.setattr(
        "hermes_cli.config.get_env_value_prefer_dotenv",
        lambda name: key if name == candidate_env else "",
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider_custom._owning_entry_credential",
        lambda *_args: (False, ""),
    )
    result = backends._resolve_openrouter_runtime(requested_provider="openrouter")
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == (expected, "openrouter", rp.OPENROUTER_BASE_URL, "chat_completions")


@pytest.mark.parametrize(
    "candidate", ["explicit", "config_key", "key_env", "host_env", "empty"]
)
def test_openrouter_custom_candidates_remain_unknown(
    runtime_home, monkeypatch, candidate
):
    from hermes_cli import runtime_provider_backends as backends
    from hermes_cli import runtime_provider_custom as custom

    base_url = "https://custom.test/v1"
    config = {"provider": "custom", "base_url": base_url}
    if candidate == "config_key":
        config["api_key"] = "fake-config-key"
    monkeypatch.setattr(rp, "_get_model_config", lambda: config)
    monkeypatch.setattr(rp, "_resolves_to_custom", lambda _name: False)
    monkeypatch.setattr(
        rp, "_config_base_url_trustworthy_for_bare_custom", lambda *_args: True
    )
    monkeypatch.setattr(rp, "has_usable_secret", lambda value: bool(value))
    monkeypatch.setattr(
        custom,
        "_model_cfg_key_env_for",
        lambda *_args: "fake-env-key" if candidate == "key_env" else "",
    )
    monkeypatch.setattr(
        rp,
        "_host_gated_env_key_candidates",
        lambda *_args, **_kwargs: ["fake-host-key"] if candidate == "host_env" else [],
    )
    monkeypatch.setattr(backends, "get_secret_str", lambda _name, _default="": "")
    monkeypatch.setattr(
        "hermes_cli.config.get_env_value_prefer_dotenv", lambda _name: ""
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider_custom._owning_entry_credential",
        lambda *_args: (False, ""),
    )
    monkeypatch.setattr(
        rp, "_try_resolve_from_custom_pool", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        rp, "_resolve_plain_custom_api_mode", lambda *_args: "chat_completions"
    )
    supplied = "fake-explicit-key" if candidate == "explicit" else None
    result = backends._resolve_openrouter_runtime(
        requested_provider="custom",
        explicit_api_key=supplied,
        explicit_base_url=base_url if candidate == "explicit" else None,
    )
    expected_kind = "no_auth" if candidate == "empty" else "unknown"
    assert (
        result["credential_kind"],
        result["provider"],
        result["base_url"],
        result["api_mode"],
    ) == (expected_kind, "custom", base_url, "chat_completions")
