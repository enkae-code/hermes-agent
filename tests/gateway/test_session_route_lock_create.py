"""Fail-closed wire handling for the staged route-lock create slice."""

import pytest
from persistence_assembly import close_stores_under

from tests.gateway.test_local_create_env_refs import _owner


@pytest.mark.asyncio
async def test_locked_create_is_disabled_and_unadvertised(tmp_path, monkeypatch):
    from tui_gateway.contracts.canonical_sessions import CanonicalCreateParams

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "platform_toolsets: {cli: []}\n"
        "model: {provider: custom, default: m, base_url: http://fake.invalid/v1}\n"
    )
    authority, connection = await _owner(home, monkeypatch)
    try:
        authority.allow_route_lock_create = False
        response = await connection.dispatch(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session.create",
                "params": {
                    "fallback": "none",
                    "source": "cli",
                    "cwd": str(home),
                    "toolsets": [],
                },
            }
        )
        assert response["error"]["data"]["reason"] == "route_lock_disabled"
        assert response["error"]["data"]["reason"] != "invalid_params"
        authority.allow_route_lock_create = True
        from gateway.session_local import stage_local_session
        from persistence.core.errors import AuthorityRefusal

        with pytest.raises(AuthorityRefusal, match="route_lock_owner_required"):
            stage_local_session(
                authority,
                connection.actor,
                {"fallback": "none", "source": "cli", "cwd": str(home), "toolsets": []},
            )
        authority.allow_route_lock_create = False
        assert (
            CanonicalCreateParams.model_validate({"fallback": "none"}).fallback
            == "none"
        )
        for value in (None, True, False, 0):
            response = await connection.dispatch(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session.create",
                    "params": {
                        "fallback": value,
                        "source": "cli",
                        "cwd": str(home),
                        "toolsets": [],
                    },
                }
            )
            assert response["error"]["data"]["reason"] == "invalid_params"
        description = await connection.dispatch(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "runtime.describe",
                "params": {},
            }
        )
        assert "route-lock-v1" not in repr(description)
        assert "runtime-policy-v1" not in repr(description)
        assert "fallback" not in repr(description)
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)
