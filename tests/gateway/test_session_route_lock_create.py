"""Locked create must refuse before touching the session store or starting launch work."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio
from starlette.testclient import TestClient, WebSocketTestSession

from gateway.config import GatewayConfig
from gateway.run_api import GatewayRuntimeAPI
from gateway.runtime_bootstrap import TicketStore
from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import stage_local_session
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import policy_key, raw_holder
from tui_gateway.contracts.canonical_sessions import CanonicalCreateParams


@dataclass
class RouteOwner:
    home: Path
    authority: SessionAuthority
    remote: AuthorityConnection
    ws: WebSocketTestSession
    calls: dict

    def params(self, **fields):
        return {"source": "cli", "cwd": str(self.home), "toolsets": [], **fields}

    async def rpc(self, method, params, *, native=True):
        frame = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        if not native:
            return await self.remote.dispatch(frame)
        self.ws.send_json(frame)
        while True:
            reply = self.ws.receive_json()
            if "id" in reply:
                assert reply["id"] == frame["id"]
                return reply

    def counts(self):
        db = self.authority.persistence
        with raw_holder(db)._read_ctx() as conn:
            bindings = conn.execute(
                "SELECT count(*) FROM state_meta WHERE key GLOB ?",
                (policy_key() + "*",),
            ).fetchone()[0]
        return {
            "rows": db.sessions.count_sessions(),
            "bindings": bindings,
            "live": len(self.authority.sessions),
            "tool_inventory": len(self.authority._inventory_cache),
            "prefill": len(getattr(self.authority, "_local_prefill", {})),
            "editor": len(getattr(self.authority, "_local_editor_mcp", {})),
        }

    @contextmanager
    def no_create_work(self):
        before = self.counts()
        calls = {name: probe.call_count for name, probe in self.calls.items()}
        yield
        # Compare before the snapshot itself can charge its reads to the request.
        assert {name: probe.call_count for name, probe in self.calls.items()} == calls
        assert self.counts() == before

    async def refused(self, reason, *, native=True, **fields):
        with self.no_create_work():
            reply = await self.rpc(
                "session.create",
                self.params(**{"fallback": "none", **fields}),
                native=native,
            )
            assert reply["error"]["data"]["reason"] == reason
        return reply["error"]["data"]


@pytest_asyncio.fixture
async def route_owner(tmp_path, monkeypatch, request):
    from gateway import run, session_local_mcp
    from hermes_cli import runtime_provider
    from run_agent import AIAgent

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(run, "_hermes_home", home)
    (home / "config.yaml").write_text(
        "platform_toolsets: {cli: []}\n"
        "model: {provider: custom, default: m, base_url: http://fake.invalid/v1}\n"
    )
    runner = run.GatewayRunner(GatewayConfig(sessions_dir=home / "sessions"))
    db = runner.session_store.persistence
    options = (
        {"allow_route_lock_create": True} if getattr(request, "param", False) else {}
    )
    authority = SessionAuthority(
        runner,
        profile_id=str(home),
        instance_id="fixture",
        persistence=db,
        epoch=db.runtime.begin_epoch(instance_id="fixture"),
        **options,
    )
    runner.session_authority = authority
    runner.session_runtime_descriptor = {"state": "ready"}
    tickets = runner.session_ticket_store = TicketStore(
        authority.instance_id, [str(home)]
    )
    ticket = tickets.mint(profile_id=str(home), subject="owner", purpose="interactive")
    remote = AuthorityConnection(authority, object(), {"user_id": "owner"})

    async def not_native(*_args):
        pytest.fail("a native ticket reached the dashboard fallback")

    # A disposable socket must not start the sidecar's process-lifetime watcher threads.
    from tui_gateway import ws as socket_server

    for target, name in (
        (socket_server, "_start_backend_liveness"),
        (socket_server.server, "_ensure_skin_watcher"),
        (socket_server.server, "_ensure_lease_watcher"),
    ):
        monkeypatch.setattr(target, name, Mock(return_value=None))

    host = "127.0.0.1"
    app = GatewayRuntimeAPI(
        not_native, runner, SimpleNamespace(state=SimpleNamespace(bound_host=host))
    )
    try:
        with (
            closing(TestClient(app, client=(host, 1234))) as client,
            client.websocket_connect(
                f"ws://{host}/api/ws",
                subprotocols=["hermes-gateway-v1", "hermes-gateway-ticket." + ticket],
            ) as ws,
        ):
            assert ws.receive_json()["params"]["payload"]["session_authority"] is True
            calls = {}
            holder = raw_holder(db)
            # The store, resolver and editor binder still execute normally; only count their calls.
            for target, name in (
                (holder, "_read_ctx"),
                (holder, "_execute_write"),
                (runtime_provider, "resolve_runtime_provider"),
                (session_local_mcp, "validate_servers"),
                (session_local_mcp, "bind_editor_mcp"),
            ):
                calls[name] = Mock(wraps=getattr(target, name))
                monkeypatch.setattr(target, name, calls[name])
            for target, name in (
                (AIAgent, "run_conversation"),
                (socket.socket, "connect"),
                (subprocess, "Popen"),
            ):
                calls[name] = Mock(
                    side_effect=AssertionError(f"unexpected create edge: {name}")
                )
                monkeypatch.setattr(target, name, calls[name])
            yield RouteOwner(home, authority, remote, ws, calls)
    finally:
        await remote.close()
        close_stores_under(home)


async def _assert_unadvertised(owner):
    result = (await owner.rpc("runtime.describe", {}))["result"]
    assert all(
        word not in repr(result)
        for word in ("fallback", "route-lock-v1", "runtime-policy-v1")
    )


@pytest.mark.asyncio
async def test_locked_create_is_disabled_and_unadvertised(route_owner):
    owner = route_owner
    assert CanonicalCreateParams.model_validate({"fallback": "none"}).fallback == "none"
    await owner.refused("route_lock_disabled")
    await owner.refused("route_lock_disabled", native=False, source="gui")
    for value in (None, True, False, 0, "None", "", "NONE"):
        await owner.refused("invalid_params", fallback=value)
    # The outer handler must reject null before even validating an unlocked launch title.
    assert (await owner.refused("invalid_params", fallback=None, title=""))[
        "field"
    ] == "fallback"
    for field in (
        "client",
        "credential_kind",
        "route_lock_json",
        "seal",
        "native_bootstrap",
        "allow_route_lock_create",
    ):
        data = await owner.refused("invalid_params", native=False, **{field: "desktop"})
        assert field in data["fields"]
    await _assert_unadvertised(owner)
    assert "result" in await owner.rpc("session.create", owner.params())
    counts = owner.counts()
    assert counts["rows"] == counts["bindings"] == counts["live"] == 1
    assert owner.calls["_execute_write"].call_count > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize(
    "field,value",
    [
        ("title", "fixture"),
        ("title", ""),
        ("hidden", True),
        ("hidden", False),
        ("skills", ["fixture"]),
        ("provider", "custom"),
        ("model", "m"),
        ("base_url", "http://fake.invalid/v1"),
        ("api_key", "fixture-key"),
        ("client_env", {"LANG": "C"}),
        ("accept_hooks", True),
    ],
)
async def test_locked_create_launch_restrictions_refuse(route_owner, field, value):
    await route_owner.refused("route_lock_launch_restricted", **{field: value})


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_create_requires_native_ticket(route_owner):
    await route_owner.refused("route_lock_owner_required", native=False, source="gui")
    await route_owner.refused("invalid_params", native=False, client="desktop")
    with (
        route_owner.no_create_work(),
        pytest.raises(AuthorityRefusal, match="route_lock_owner_required"),
    ):
        stage_local_session(
            route_owner.authority,
            route_owner.remote.actor,
            route_owner.params(fallback="none"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_enabled_locked_create_fails_closed_until_admission(route_owner):
    await route_owner.refused("route_lock_unavailable")
    await _assert_unadvertised(route_owner)


@pytest.mark.asyncio
async def test_inner_create_checks_its_own_switch(route_owner):
    # Dispatch normally stops at the outer create switch; exercise the independent inner guard.
    with (
        route_owner.no_create_work(),
        pytest.raises(AuthorityRefusal, match="route_lock_disabled"),
    ):
        await route_owner.remote._create(route_owner.params(fallback="none"), None)


def test_stage_local_session_checks_its_own_switch(route_owner):
    with (
        route_owner.no_create_work(),
        pytest.raises(AuthorityRefusal, match="route_lock_disabled"),
    ):
        stage_local_session(
            route_owner.authority,
            route_owner.remote.actor,
            route_owner.params(fallback="none"),
        )
