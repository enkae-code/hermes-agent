"""Native route-lock owner, reader and off-loop race fixtures."""

import asyncio
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import json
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
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import policy_key, raw_holder


@dataclass
class RouteOwner:
    home: Path
    authority: SessionAuthority
    remote: AuthorityConnection
    ws: WebSocketTestSession
    calls: dict
    client: TestClient
    frames: list = field(default_factory=list)

    def params(self, **fields):
        return {"source": "cli", "cwd": str(self.home), "toolsets": [], **fields}

    async def rpc(self, method, params, *, native=True, ws=None):
        frame = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        if not native:
            return await self.remote.dispatch(frame)
        ws = self.ws if ws is None else ws
        ws.send_json(frame)
        while True:
            reply = ws.receive_json()
            self.frames.append(reply)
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
            routing = conn.execute("SELECT count(*) FROM gateway_routing").fetchone()[0]
        return {
            "routing": routing,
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
            yield RouteOwner(home, authority, remote, ws, calls, client)
    finally:
        await remote.close()
        close_stores_under(home)


_URL = "https://openrouter.ai/api/v1"
_KEY = "sk-or-v1-" + "x" * 32


@pytest.fixture
def admission_profile(route_owner, monkeypatch):
    from hermes_cli import config, left_core_migration, runtime_provider as rp

    for name in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "CUSTOM_BASE_URL",
    ):
        # setenv first so teardown restores the original state: a plain create's session inventory loads the
        # profile .env into os.environ (load_hermes_dotenv), which delenv alone would leave behind.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for module, name in (
        (rp, "load_pool"),
        (rp, "_auto_detect_local_model"),
        (left_core_migration, "recover_for_provider"),
    ):
        edge = Mock(side_effect=AssertionError(name))
        monkeypatch.setattr(module, name, edge)
        route_owner.calls[name] = edge
    reads = Mock(wraps=config.get_env_value_prefer_dotenv)
    monkeypatch.setattr(config, "get_env_value_prefer_dotenv", reads)

    def configure(model=None, root=None, env=None, *, home=route_owner.home):
        settings = {
            "model": {
                "provider": "openrouter",
                "default": "vendor/model",
                "context_length": 4096,
                **(model or {}),
            },
            "platform_toolsets": {"cli": []},
            **(root or {}),
        }
        (home / "config.yaml").write_text(json.dumps(settings))
        values = {
            "OPENROUTER_BASE_URL": _URL,
            "OPENROUTER_API_KEY": _KEY,
            **(env or {}),
        }
        for name, value in values.items():
            if value is None:
                monkeypatch.delenv(
                    name, raising=False
                )  # a previous snapshot may have loaded it
        (home / ".env").write_text(
            "".join(f"{k}={v}\n" for k, v in values.items() if v is not None)
        )
        reads.reset_mock()
        return reads

    return configure


@pytest_asyncio.fixture
async def native_reader(route_owner):
    from gateway.session_controls import AuthorityConnection

    owner = route_owner
    identity = dict(
        user_id="owner",
        provider="local",
        native_bootstrap=True,
        profile_id=str(owner.home),
        instance_id=owner.authority.instance_id,
    )
    connection = AuthorityConnection(owner.authority, object(), identity)
    try:
        yield connection
    finally:
        await connection.close()


@pytest_asyncio.fixture
async def locked_retry(route_owner, admission_profile, native_reader):
    import fcntl
    import os

    owner = route_owner
    admission_profile()
    params = owner.params(request_id="contention", fallback="none")
    create = dict(id=0, method="session.create", params=params)
    assert "result" in await native_reader.dispatch(create)
    fd = os.open(owner.home / "gateway", os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield native_reader, dict(create, id=1)
    finally:
        os.close(fd)


def _retry_clock(monkeypatch, ticks):
    import fcntl
    import sys
    import time
    from unittest.mock import Mock
    from gateway import session_route_lock

    clock = Mock(wraps=time)
    clock.monotonic.side_effect = ticks
    clock.sleep.return_value = None
    attempts = Mock(wraps=fcntl.flock)
    read_key = session_route_lock._profile_key

    def timed_read(*args, **kwargs):
        # Only the key reader's local import needs a clock, not asyncio's timers.
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "time", clock)
            patch.setattr(fcntl, "flock", attempts)
            return read_key(*args, **kwargs)

    monkeypatch.setattr(session_route_lock, "_profile_key", timed_read)
    return clock, attempts


async def _ping_during_verification(connection, operation, monkeypatch):
    import fcntl
    import threading

    attempted, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    owner_thread = threading.get_ident()
    real_flock = fcntl.flock
    on_loop = []

    def pause_verification(fd, flags):
        if flags & fcntl.LOCK_NB:
            # A resume can verify more than once (selector and attach). Check every attempt.
            on_loop.append(threading.get_ident() == owner_thread)
            loop.call_soon_threadsafe(attempted.set)
            assert release.wait(4)
        return real_flock(fd, flags)

    monkeypatch.setattr(fcntl, "flock", pause_verification)
    pending = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(attempted.wait(), 2)
        ping = await asyncio.wait_for(
            connection.dispatch(dict(id=22, method="ping", params={})), 2
        )
        assert ping["result"]["pong"] is True and not pending.done()
    finally:
        release.set()
        result = await pending
    assert on_loop and not any(on_loop)
    return result


async def _during_first_prepare(monkeypatch, first, second):
    from threading import Event
    from gateway import session_local_recovery as recovery

    ready, release = Event(), Event()
    prepare = recovery.prepare_local_session

    def paused(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        if not ready.is_set():
            ready.set()
            assert release.wait(5)
        return prepared

    async def overtake():
        try:
            assert await asyncio.to_thread(ready.wait, 2)
            return await second()
        finally:
            release.set()

    monkeypatch.setattr(recovery, "prepare_local_session", paused)
    return await asyncio.gather(first, overtake())


async def _read_session(owner, connection, request_id, *, locked=False):
    from gateway.session_contract import SessionRef

    params = owner.params(request_id=request_id)
    if locked:
        params["fallback"] = "none"
    created = await connection.dispatch(
        dict(id=0, method="session.create", params=params)
    )
    return SessionRef(owner.authority.profile_id, created["result"]["session_id"])


def hosted_member(owner, connection):
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from tui_gateway.hosted_room_driver import HostedRoomBinding

    service = CanonicalHostedRoomService(owner.authority, asyncio.get_running_loop())
    (profile,) = service.local_profiles()
    room = service.insert_room(
        room_id="room",
        name="Room",
        owner=connection.actor.subject,
        members=[dict(member_id="member", profile=profile, handle="member")],
    )
    binding = HostedRoomBinding(
        "room", room["authority_gateway_id"], room["authority_epoch"]
    )
    rpc = service._resolve_member_transport(
        binding,
        {"payload": dict(target_profile=profile, target_member_id="member")},
    )
    return service, binding, rpc


async def _check_hosted_read(owner, connection, monkeypatch):
    _, _, rpc = hosted_member(owner, connection)
    # Seed the seat through native create: room creation itself has no lock option.
    ref = await _read_session(owner, connection, rpc.creation_id, locked=True)
    assert rpc.ref == ref
    owner.authority.sessions.pop(ref.session_id)
    read = asyncio.to_thread(
        rpc.results, profile=rpc.profile, session_id=ref.session_id, source="bot_room"
    )
    assert await _ping_during_verification(connection, read, monkeypatch) == []
