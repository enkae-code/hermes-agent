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
        with profile_env_scope(primary):
            with profile_env_scope(peer):
                assert (
                    resolve_runtime_provider(requested="openrouter")["api_key"]
                    == "fixture-primary"
                )
