"""Profile dotenv resolution stays paired with the active profile home."""

from contextlib import contextmanager


@contextmanager
def _empty_secret_scope(monkeypatch):
    from agent import secret_scope

    token = secret_scope.set_secret_scope(None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-stale")
    try:
        yield
    finally:
        secret_scope.reset_secret_scope(token)


def _home(path, name):
    home = path / name
    home.mkdir()
    (home / "config.yaml").write_text(
        "model:\n  provider: openrouter\n  default: vendor/model\n", encoding="utf-8"
    )
    from hermes_constants import OPENROUTER_BASE_URL

    (home / ".env").write_text(
        f"OPENROUTER_API_KEY=fixture-{name}\nOPENROUTER_BASE_URL={OPENROUTER_BASE_URL}\n",
        encoding="utf-8",
    )
    return home


def _templated_home(path, name, credential):
    home = path / name
    home.mkdir()
    (home / "config.yaml").write_text(
        "model:\n  provider: openrouter\n  default: vendor/model\n", encoding="utf-8"
    )
    from hermes_constants import OPENROUTER_BASE_URL

    (home / ".env").write_text(
        f"{credential}\nOPENROUTER_BASE_URL={OPENROUTER_BASE_URL}\n", encoding="utf-8"
    )
    return home


def test_profile_env_scope_binds_home_and_restores_it(tmp_path, monkeypatch):
    from gateway.session_local import profile_env_scope
    from hermes_cli.runtime_provider import resolve_runtime_provider

    primary = _home(tmp_path, "primary")
    peer = _home(tmp_path, "peer")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    with _empty_secret_scope(monkeypatch):
        with profile_env_scope(peer):
            assert (
                resolve_runtime_provider(requested="openrouter")["api_key"]
                == "fixture-peer"
            )
        assert (
            resolve_runtime_provider(requested="openrouter")["api_key"]
            == "fixture-primary"
        )
        with profile_env_scope(peer):
            with profile_env_scope(peer):
                assert (
                    resolve_runtime_provider(requested="openrouter")["api_key"]
                    == "fixture-peer"
                )


def test_templated_peer_credentials_resolve_in_provider_and_pool(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from gateway.session_local import profile_env_scope
    from hermes_cli.config import get_env_value_prefer_dotenv
    from hermes_cli.runtime_provider import resolve_runtime_provider

    primary = _templated_home(
        tmp_path,
        "primary",
        "PRIMARY_CRED=fixture-primary-expanded\nOPENROUTER_API_KEY=${PRIMARY_CRED}",
    )
    peer = _templated_home(
        tmp_path,
        "peer",
        "PEER_CRED=fixture-peer-expanded\nOPENROUTER_API_KEY=${PEER_CRED}",
    )
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-stale")
    with _empty_secret_scope(monkeypatch):
        with profile_env_scope(peer):
            assert (
                get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-peer-expanded"
            )
            assert (
                get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
                == "fixture-peer-expanded"
            )
            assert (
                resolve_runtime_provider(requested="openrouter")["api_key"]
                == "fixture-peer-expanded"
            )


def test_templated_primary_credential_resolves_without_scope(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.config import get_env_value_prefer_dotenv

    primary = _templated_home(
        tmp_path,
        "primary",
        "REF=fixture-rotated\nOPENROUTER_API_KEY=${REF}",
    )
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-old")
    with _empty_secret_scope(monkeypatch):
        assert get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-rotated"
        assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-rotated"


def test_literal_unmatched_template_marker_beats_stale_process_value(
    tmp_path, monkeypatch
):
    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.config import get_env_value_prefer_dotenv

    primary = _templated_home(
        tmp_path, "primary", "OPENROUTER_API_KEY=fixture-literal-${suffix"
    )
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-stale")
    with _empty_secret_scope(monkeypatch):
        assert (
            get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
            == "fixture-literal-${suffix"
        )
        assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-literal-${suffix"


def test_template_expansion_does_not_use_peer_scope_values(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from gateway.session_local import profile_env_scope
    from hermes_cli.config import get_env_value_prefer_dotenv

    primary = _templated_home(
        tmp_path,
        "primary",
        "PEER_ONLY=fixture-primary\nOPENROUTER_API_KEY=fixture-primary",
    )
    peer = _templated_home(tmp_path, "peer", "OPENROUTER_API_KEY=${PEER_ONLY}")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("PEER_ONLY", "fixture-process")
    with _empty_secret_scope(monkeypatch):
        with profile_env_scope(peer):
            assert (
                get_env_value_prefer_dotenv("OPENROUTER_API_KEY") != "fixture-primary"
            )
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") != "fixture-primary"


def test_literal_dotenv_credentials_beat_stale_process_values(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from gateway.session_local import profile_env_scope
    from hermes_cli.config import get_env_value_prefer_dotenv

    primary = _templated_home(
        tmp_path, "primary", "OPENROUTER_API_KEY=fixture-primary-literal"
    )
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-stale")
    with _empty_secret_scope(monkeypatch):
        with profile_env_scope(primary):
            assert (
                get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
                == "fixture-primary-literal"
            )
            assert (
                get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-primary-literal"
            )
