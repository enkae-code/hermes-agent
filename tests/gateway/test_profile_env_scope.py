"""Profile dotenv resolution stays paired with the active profile home."""

from contextlib import contextmanager

import pytest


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


@pytest.mark.parametrize(
    ("template", "expected"),
    [("${PEER_ONLY}", ""), ("${PEER_ONLY:-fixture-default}", "fixture-default")],
)
def test_template_expansion_does_not_use_peer_scope_values(
    tmp_path, monkeypatch, template, expected
):
    from agent.credential_pool import get_env_prefer_dotenv
    from gateway.session_local import profile_env_scope
    from hermes_cli.config import get_env_value_prefer_dotenv

    primary = _templated_home(
        tmp_path,
        "primary",
        "PEER_ONLY=fixture-primary\nOPENROUTER_API_KEY=fixture-primary",
    )
    peer = _templated_home(tmp_path, "peer", f"OPENROUTER_API_KEY={template}")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("PEER_ONLY", "fixture-process")
    with _empty_secret_scope(monkeypatch):
        with profile_env_scope(peer):
            assert get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == expected
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == expected


@pytest.mark.parametrize(
    "credential",
    [
        "REF=fixture-home\nOPENROUTER_API_KEY=${REF}",
        "OPENROUTER_API_KEY=fixture-home",
        "OPENROUTER_API_KEY=fixture-home-${suffix",
    ],
)
def test_home_value_wins_over_managed_whatever_its_syntax(
    tmp_path, monkeypatch, credential
):
    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.config import get_env_value_prefer_dotenv

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / ".env").write_text("OPENROUTER_API_KEY=fixture-managed\n", encoding="utf-8")
    primary = _templated_home(tmp_path, "primary", credential)
    expected = "fixture-home-${suffix" if "${suffix" in credential else "fixture-home"
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    with _empty_secret_scope(monkeypatch):
        assert get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == expected
        assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == expected


def test_launch_scope_template_reads_keep_the_scope_lookup(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from agent.secret_scope import set_multiplex_active
    from hermes_cli.config import get_env_value_prefer_dotenv
    from tui_gateway.launch_profile_policy import (
        activate_multi_profile_hosting,
        launch_profile_runtime_scope,
    )

    primary = _templated_home(tmp_path, "primary", "OPENROUTER_API_KEY=${AMBIENT_REF}")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("AMBIENT_REF", "fixture-entry")
    activate_multi_profile_hosting()
    try:
        with launch_profile_runtime_scope(primary):
            monkeypatch.setenv("AMBIENT_REF", "fixture-later")
            assert get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-entry"
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-entry"
            (primary / ".env").write_text(
                "AMBIENT_REF=fixture-file-rotated\nOPENROUTER_API_KEY=${AMBIENT_REF}\n",
                encoding="utf-8",
            )
            assert (
                get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
                == "fixture-file-rotated"
            )
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-file-rotated"
    finally:
        set_multiplex_active(False)


def test_launch_scope_and_readers_expand_against_the_activation_env(
    tmp_path, monkeypatch
):
    from agent.credential_pool import get_env_prefer_dotenv
    from agent.secret_scope import get_secret, set_multiplex_active
    from hermes_cli.config import get_env_value_prefer_dotenv
    from tui_gateway.launch_profile_policy import (
        activate_multi_profile_hosting,
        launch_profile_runtime_scope,
    )

    primary = _templated_home(tmp_path, "primary", "OPENROUTER_API_KEY=${AMBIENT_REF}")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("AMBIENT_REF", "fixture-activation")
    activate_multi_profile_hosting()
    try:
        monkeypatch.setenv("AMBIENT_REF", "fixture-scope-entry")
        with launch_profile_runtime_scope(primary):
            assert get_secret("OPENROUTER_API_KEY") == "fixture-activation"
            assert (
                get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
                == "fixture-activation"
            )
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-activation"
    finally:
        set_multiplex_active(False)


def test_launch_home_rebuilds_expand_against_the_activation_env(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from agent.secret_scope import get_secret, set_multiplex_active
    from gateway.session_local import profile_env_scope
    from hermes_cli.config import get_env_value_prefer_dotenv
    from tui_gateway.launch_profile_policy import (
        activate_multi_profile_hosting,
        follow_launch_bridged_env,
        launch_profile_runtime_scope,
    )

    primary = _templated_home(tmp_path, "primary", "OPENROUTER_API_KEY=${AMBIENT_REF}")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("AMBIENT_REF", "fixture-activation")
    activate_multi_profile_hosting()
    try:
        monkeypatch.setenv("AMBIENT_REF", "fixture-live")
        with launch_profile_runtime_scope(primary):
            follow_launch_bridged_env()
            assert get_secret("OPENROUTER_API_KEY") == "fixture-activation"
            assert get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-activation"
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-activation"
        with _empty_secret_scope(monkeypatch), profile_env_scope(primary):
            assert get_secret("OPENROUTER_API_KEY") == "fixture-activation"
            assert get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-activation"
            assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-activation"
    finally:
        set_multiplex_active(False)


def test_a_key_gone_from_the_file_never_reads_as_its_old_template(
    tmp_path, monkeypatch
):
    from hermes_cli.env_loader import expand_home_template

    primary = _templated_home(tmp_path, "primary", "OTHER=fixture-other")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    monkeypatch.setenv("REF", "fixture-ref")
    assert expand_home_template("OPENROUTER_API_KEY") == ""


@pytest.mark.parametrize("reader", ["config", "pool"])
def test_a_failed_second_read_keeps_the_templated_credential(tmp_path, monkeypatch, reader):
    import builtins
    import errno
    import io

    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.config import get_env_value_prefer_dotenv

    read = {"config": get_env_value_prefer_dotenv, "pool": get_env_prefer_dotenv}[reader]
    primary = _templated_home(tmp_path, "primary", "REF=fixture-kept\nOPENROUTER_API_KEY=${REF}")
    env_file = str(primary / ".env")
    monkeypatch.setenv("HERMES_HOME", str(primary))
    real_open, opens = io.open, []

    def failing_second_open(file, *args, **kwargs):
        if str(file) == env_file:
            opens.append(file)
            if len(opens) == 2:
                raise OSError(errno.EIO, "injected EIO", env_file)
        return real_open(file, *args, **kwargs)

    with _empty_secret_scope(monkeypatch):
        assert read("OPENROUTER_API_KEY") == "fixture-kept"
        with monkeypatch.context() as fault:
            fault.setattr(builtins, "open", failing_second_open)
            fault.setattr(io, "open", failing_second_open)
            assert read("OPENROUTER_API_KEY") == "fixture-kept"
        assert read("OPENROUTER_API_KEY") == "fixture-kept"


def test_pool_reader_strips_an_expanded_template(tmp_path, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv

    primary = _templated_home(
        tmp_path, "primary", 'REF=" fixture-padded "\nOPENROUTER_API_KEY=${REF}'
    )
    monkeypatch.setenv("HERMES_HOME", str(primary))
    with _empty_secret_scope(monkeypatch):
        assert get_env_prefer_dotenv("OPENROUTER_API_KEY") == "fixture-padded"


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
