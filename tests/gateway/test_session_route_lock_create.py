"""Locked create must refuse before touching the session store or starting launch work."""

import asyncio
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import hmac
import json
from pathlib import Path
import socket
import stat
import subprocess
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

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
from tests.gateway import test_local_create_alias_retry as retry_fixtures
from tests.gateway.test_local_create_alias_retry import (
    _check_hosted_read,
    _during_first_prepare,
    _ping_during_verification,
    _read_session,
    _retry_clock,
)
from tui_gateway.contracts.canonical_sessions import CanonicalCreateParams

native_reader = retry_fixtures.native_reader
locked_retry = retry_fixtures.locked_retry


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


def test_create_contract_fallback_is_omittable_but_not_nullable():
    schema = CanonicalCreateParams.model_json_schema(mode="serialization")
    assert "fallback" not in schema.get("required", [])
    assert schema["properties"]["fallback"].get("const") == "none"
    assert "fallback" not in CanonicalCreateParams().model_dump()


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
    for name in (
        "client",
        "credential_kind",
        "route_lock_json",
        "seal",
        "native_bootstrap",
        "allow_route_lock_create",
    ):
        data = await owner.refused("invalid_params", native=False, **{name: "desktop"})
        assert name in data["fields"]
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
        ("follow_profile_config", True),
        ("safe_mode", True),
        ("ignore_user_config", True),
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
async def test_enabled_locked_create_requires_request_id(route_owner):
    assert (await route_owner.refused("invalid_params"))["field"] == "request_id"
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


async def _check_admission(owner, reason):
    before = owner.counts()
    edges = {
        k: v.call_count
        for k, v in owner.calls.items()
        if k not in ("_read_ctx", "resolve_runtime_provider")
    }
    reply = await owner.rpc(
        "session.create", owner.params(request_id="fixture-admission", fallback="none")
    )
    assert reply["error"]["data"] == {"reason": reason, "field": "fallback"}
    assert owner.counts() == before
    assert {k: owner.calls[k].call_count for k in edges} == edges


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize(
    "case,model,root,env",
    [
        ("oauth", {"provider": "openai-codex"}, {}, {}),
        ("oauth-like", {}, {}, {"OPENROUTER_API_KEY": "fake-oauth-token"}),
        ("explicit-oauth-like", {"api_key": "fake-oauth-token"}, {}, {}),
        (
            "legacy-oauth-like",
            {},
            {},
            {
                "OPENROUTER_API_KEY": None,
                "OPENAI_API_KEY": "fake-oauth-token",
                "OPENAI_BASE_URL": _URL,
            },
        ),
        ("secret-reference", {}, {}, {"OPENROUTER_API_KEY": "op://test/item/key"}),
        ("legacy", {}, {}, {"OPENROUTER_API_KEY": None, "OPENAI_API_KEY": _KEY}),
        ("missing", {}, {}, {"OPENROUTER_API_KEY": None}),
        ("unknown", {"provider": "unknown"}, {}, {}),
        ("auto-provider", {"provider": "auto"}, {}, {}),
        ("auto-model", {"default": "openrouter/auto"}, {}, {}),
        ("local", {"provider": "custom", "base_url": "http://localhost/v1"}, {}, {}),
        ("wrong-path", {"base_url": _URL + "/wrong"}, {}, {}),
        ("userinfo", {"base_url": "https://fixture@openrouter.ai/api/v1"}, {}, {}),
        ("query", {"base_url": _URL + "?fixture"}, {}, {}),
        ("fragment", {"base_url": _URL + "#fixture"}, {}, {}),
        ("port", {"base_url": "https://openrouter.ai:443/api/v1"}, {}, {}),
        ("leading-space", {"base_url": " " + _URL}, {}, {}),
        ("mirror", {}, {}, {"CUSTOM_BASE_URL": "https://mirror.invalid/v1"}),
        ("pool-env", {}, {}, {"OPENROUTER_BASE_URL": None}),
        ("pool-manual", {"base_url": _URL}, {}, {"OPENROUTER_BASE_URL": None}),
        ("disabled", {}, {"providers": {"openrouter": {"enabled": False}}}, {}),
        (
            "process-shadow",
            {},
            {"providers": {"openrouter": {"base_url": _URL, "command": "fixture"}}},
            {},
        ),
        ("app-server", {"openai_runtime": "codex_app_server"}, {}, {}),
        (
            "app-server-shadow",
            {},
            {
                "providers": {
                    "openrouter": {"base_url": _URL, "api_mode": "codex_app_server"}
                }
            },
            {},
        ),
        ("key-cmd", {"key_cmd": "fixture"}, {}, {}),
        ("header", {"extra_headers": {"Authorization": "fixture"}}, {}, {}),
        (
            "missing-primary-with-backup",
            {},
            {"fallback_providers": [{"provider": "openai-codex", "model": "backup"}]},
            {"OPENROUTER_API_KEY": None},
        ),
        (
            "legacy-backup",
            {},
            {"fallback_model": {"provider": "custom", "model": "backup"}},
            {},
        ),
        ("malformed-backup", {}, {"fallback_providers": False}, {}),
    ],
)
async def test_locked_create_refuses_unsupported_without_provider_or_store_work(
    route_owner, admission_profile, case, model, root, env
):
    if case == "pool-manual":
        from hermes_cli.auth import write_credential_pool

        write_credential_pool(
            "openrouter",
            [
                {
                    "id": "fixture",
                    "source": "manual",
                    "auth_type": "api_key",
                    "access_token": _KEY,
                }
            ],
        )
    reads = admission_profile(model, root, env)
    await _check_admission(route_owner, "route_lock_unsupported")
    names = [c.args[0] for c in reads.call_args_list]
    if case == "legacy":
        assert "OPENAI_API_KEY" in names
    if case in ("wrong-path", "mirror", "missing-primary-with-backup"):
        assert "OPENROUTER_API_KEY" not in names and "OPENAI_API_KEY" not in names
    resolver = route_owner.calls["resolve_runtime_provider"]
    before = resolver.call_count
    assert "result" in await route_owner.rpc(
        "session.create", route_owner.params(request_id="fixture-admission")
    )
    # Resume/info may inspect the normal route. None of those calls is a lock admission.
    assert not any(
        call.kwargs.get("static_admission") for call in resolver.call_args_list[before:]
    )


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_create_freezes_unpooled_openrouter_before_staging(
    route_owner, admission_profile, monkeypatch
):
    from gateway.session_local_recovery import local_source
    from hermes_cli.lifecycle import has_hook
    from persistence.authority.bindings import local_session_id
    from tui_gateway import git_probe

    owner = route_owner
    # The CLI banner reads the local git branch; keep Popen trapped for every other subprocess.
    monkeypatch.setattr(git_probe, "branch", lambda cwd: "")
    reads = admission_profile()
    assert not has_hook("on_session_open")
    params = dict(
        request_id="fixture-positive",
        source="acp",
        toolsets=[],
        fallback="none",
        ignore_rules=True,
        accept_hooks=False,
        follow_profile_config=False,
        client={"name": "pagestone", "version": "0.1.0"},
    )
    result = (await owner.rpc("session.create", params))["result"]
    sid = result["session_id"]
    db = owner.authority.persistence
    saved = db.bindings.receipt(sid)
    assert (
        saved.profile_id == str(owner.home) and saved.request_id == params["request_id"]
    )
    assert saved.principal_id == "owner"
    assert sid == local_session_id(
        saved.profile_id, saved.principal_id, saved.request_id
    )
    source = local_source(owner.authority, sid, saved.principal_id)
    route = owner.authority.runner.session_store._generate_session_key(source)
    assert saved.route == route and saved.entry["origin"] == source.to_dict()
    assert (
        saved.current_target == sid
        and saved.lineage == (sid,)
        and saved.legacy_session_id is None
    )
    counts = owner.counts()
    assert (
        counts["rows"] == counts["routing"] == counts["bindings"] == counts["live"] == 1
    )
    assert not any(
        owner.calls[name].called for name in ("run_conversation", "connect", "Popen")
    )
    assert (
        sum(
            c.kwargs.get("static_admission") is True
            for c in owner.calls["resolve_runtime_provider"].call_args_list
        )
        == 1
    )
    assert "OPENROUTER_API_KEY" in [c.args[0] for c in reads.call_args_list]
    keyfile = owner.home / "gateway" / "route-lock.key"
    key, metadata = keyfile.read_bytes(), keyfile.stat()
    assert len(key) == 32 and stat.S_IMODE(metadata.st_mode) == 0o600
    identity = [str(owner.home), "owner", saved.request_id, sid, route]
    values = ["api_key", "openrouter", "vendor/model", _URL, "chat_completions"]

    def mac(purpose, value):
        data = json.dumps(
            [1, purpose, identity, values, value],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hmac.digest(key, data.encode(), "sha256").hex()

    tag = mac("credential", _KEY)
    expected = dict(
        zip(("credential_kind", "provider", "model", "endpoint", "api_mode"), values),
        version=1,
        credential_tag=tag,
        seal=mac("receipt", tag),
    )
    assert hmac.compare_digest(
        saved.policy["route_lock_json"],
        json.dumps(expected, sort_keys=True, separators=(",", ":")),
    )
    assert (
        saved.policy["credential_ref"] is None
        and json.loads(saved.policy["request_json"])["fallback"] == "none"
    )
    second = (await owner.rpc("session.create", dict(params, request_id="another")))[
        "result"
    ]["session_id"]
    assert (
        db.bindings.receipt(second).policy["route_lock_json"]
        != saved.policy["route_lock_json"]
    )
    assert keyfile.stat().st_ino == metadata.st_ino and hmac.compare_digest(
        keyfile.read_bytes(), key
    )
    plain = {k: v for k, v in params.items() if k != "fallback"}
    unlocked = (await owner.rpc("session.create", dict(plain, request_id="unlocked")))[
        "result"
    ]["session_id"]
    original = db.bindings.receipt(unlocked).policy
    assert original.get("route_lock_json") is None and "fallback" not in json.loads(
        original["request_json"]
    )
    admission_profile({"base_url": _URL}, env={"OPENROUTER_BASE_URL": None})
    await _check_admission(route_owner, "route_lock_unsupported")


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_create_never_echoes_credential_material(
    route_owner, admission_profile, caplog
):
    owner = route_owner
    reads = admission_profile()
    caplog.set_level("DEBUG")
    canary = "fixture-provider-exception-canary"
    private = (_KEY, canary, "fixture-userinfo", "fixture-query", "fixture-command")

    def broken(name):
        if name == "OPENROUTER_API_KEY":
            raise RuntimeError(
                f"{canary}: https://fixture-userinfo@invalid/?fixture-query fixture-command"
            )
        return DEFAULT

    reads.side_effect = broken
    before = owner.counts()
    error = (
        await owner.rpc(
            "session.create", owner.params(request_id="bad", fallback="none")
        )
    )["error"]
    assert owner.counts() == before
    assert error["data"] == {"reason": "route_lock_unsupported", "field": "fallback"}
    reads.side_effect = None
    for fields in ({"fallback": "none"}, {}):
        if not fields:
            assert "OPENROUTER_API_KEY" not in caplog.text
            # Ordinary unlocked inventory walks credentials; use a keyless fake provider as its control.
            admission_profile(
                {"provider": "custom", "base_url": "http://fake.invalid/v1"},
                env={"OPENROUTER_API_KEY": None, "OPENROUTER_BASE_URL": None},
            )
        result = (
            await owner.rpc(
                "session.create",
                owner.params(request_id="locked" if fields else "plain", **fields),
            )
        )["result"]
        sid = result["session_id"]
        info = (await owner.rpc("session.info", {"session_id": sid}))["result"]
        assert info["launch_request"]["source"] == "cli"
        assert info["launch_request"].get("fallback") == fields.get("fallback")
        if fields:
            assert info["tool_availability"] == {
                "unavailable_toolsets": [],
                "lazy_tools": [],
                "disabled_tools": [],
            }
            assert info["tool_availability_warnings"] == []
        else:
            assert info["tool_availability"]["unavailable_toolsets"]
    bindings = owner.authority.persistence.bindings
    receipts = [bindings.receipt(s) for s in bindings.local_session_ids()]
    (locked,) = [b for b in receipts if b.request_id == "locked"]
    lock = json.loads(locked.policy["route_lock_json"])
    public = repr(owner.frames) + caplog.text
    outside_lock = repr(receipts).replace(repr(locked.policy["route_lock_json"]), "")
    assert all(
        lock[name] not in public + outside_lock for name in ("credential_tag", "seal")
    )
    assert not any(word in public + repr(receipts) for word in private)
    # Only the unlocked banner may name a credential source in its own diagnostic log.
    assert "OPENROUTER_API_KEY" not in repr(owner.frames) + repr(receipts)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_symlinked_route_lock_key_refuses_before_commit(
    route_owner, admission_profile
):
    admission_profile()
    owner = route_owner
    target = owner.home / "other-key"
    target.write_bytes(b"x" * 32)
    target.chmod(0o600)
    key = owner.home / "gateway" / "route-lock.key"
    key.parent.mkdir(exist_ok=True)
    key.parent.chmod(
        0o700
    )  # a group-writable dir refuses first and would mask the symlink check
    key.symlink_to(target)
    before = owner.counts()
    reply = await owner.rpc(
        "session.create", owner.params(request_id="symlink", fallback="none")
    )
    assert owner.counts() == before
    assert reply["error"]["data"]["reason"] == "storage_unavailable"
    assert key.is_symlink() and target.read_bytes() == b"x" * 32


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize("reason", ["runtime_draining", "stale_epoch"])
async def test_locked_admission_rechecks_owner_after_key_read(
    route_owner, admission_profile, reason
):
    owner = route_owner.authority
    before = route_owner.counts()

    def change_owner(name):
        if name == "OPENROUTER_API_KEY":
            with pytest.raises(RuntimeError, match="no running event loop"):
                asyncio.get_running_loop()
            if reason == "stale_epoch":
                owner.persistence.runtime.begin_epoch(instance_id="replacement")
            else:
                owner.retiring = True
        return DEFAULT

    admission_profile().side_effect = change_owner
    key = route_owner.home / "gateway" / "route-lock.key"
    assert not key.exists()
    try:
        reply = await route_owner.rpc(
            "session.create", route_owner.params(request_id="race", fallback="none")
        )
        assert reply["error"]["data"]["reason"] == reason
        assert not key.exists()
        assert route_owner.counts() == before
    finally:
        owner.retiring = False


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_world_readable_route_lock_key_refuses(route_owner, admission_profile):
    admission_profile()
    owner = route_owner
    key = owner.home / "gateway" / "route-lock.key"
    key.parent.mkdir(exist_ok=True)
    key.parent.chmod(0o700)
    key.write_bytes(b"x" * 32)
    key.chmod(0o644)
    before = owner.counts()
    reply = await owner.rpc(
        "session.create", owner.params(request_id="mode", fallback="none")
    )
    assert reply["error"]["data"]["reason"] == "storage_unavailable"
    assert owner.counts() == before


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_missing_key_is_provisioned_only_before_first_lock(
    route_owner, admission_profile
):
    admission_profile()
    key = route_owner.home / "gateway" / "route-lock.key"
    assert not key.exists()
    params = route_owner.params(request_id="first", fallback="none")
    first = await route_owner.rpc("session.create", params)
    sid = first["result"]["session_id"]
    saved = route_owner.authority.persistence.bindings.receipt(sid)
    assert saved.policy["route_lock_json"] and key.stat().st_size == 32
    key.unlink()
    before = route_owner.counts()
    second = await route_owner.rpc("session.create", dict(params, request_id="second"))
    assert second["error"]["data"]["reason"] == "storage_unavailable"
    assert not key.exists() and route_owner.counts() == before
    assert route_owner.authority.persistence.bindings.receipt(sid) == saved


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize(
    "case", ["directory-mode", "directory-owner", "hardlink", "oversize"]
)
async def test_unsafe_lock_metadata_refuses_before_key_read(
    route_owner, admission_profile, monkeypatch, case
):
    from gateway import session_route_lock

    admission_profile()
    key = route_owner.home / "gateway" / "route-lock.key"
    key.parent.mkdir(exist_ok=True)
    key.parent.chmod(0o720 if case == "directory-mode" else 0o700)
    key.write_bytes(b"x" * (33 if case == "oversize" else 32))
    key.chmod(0o600)
    if case == "hardlink":
        (route_owner.home / "linked-key").hardlink_to(key)
    # No chown privilege is needed: substitute only the descriptor's directory uid.
    os = session_route_lock.os

    def metadata(fd):
        info = os.fstat(fd)
        if case == "directory-owner" and stat.S_ISDIR(info.st_mode):
            return SimpleNamespace(st_mode=info.st_mode, st_uid=info.st_uid + 1)
        return info

    filesystem = SimpleNamespace(
        **dict(vars(os), fstat=metadata, read=Mock(wraps=os.read))
    )
    monkeypatch.setattr(session_route_lock, "os", filesystem)
    before = route_owner.counts()
    reply = await route_owner.rpc(
        "session.create", route_owner.params(request_id="metadata", fallback="none")
    )
    assert reply["error"]["data"]["reason"] == "storage_unavailable"
    filesystem.read.assert_not_called()
    assert route_owner.counts() == before


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_commit_rechecks_staged_lock(route_owner, admission_profile):
    from gateway.session_local import commit_local_session

    admission_profile()
    owner = route_owner
    staged = await asyncio.to_thread(
        stage_local_session,
        owner.authority,
        owner.remote.actor,
        owner.params(request_id="staged", fallback="none"),
        client_local=True,
    )
    staged["policy"]["route_lock_json"] = _changed_lock(staged["policy"], seal="0" * 64)
    before = owner.counts()
    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        commit_local_session(
            owner.authority.persistence, epoch=owner.authority.epoch, receipt=staged
        )
    assert owner.counts() == before


@pytest.mark.parametrize("route_owner", [True], indirect=True)
def test_locked_stage_without_create_slot(route_owner, admission_profile, monkeypatch):
    from gateway import session_local

    admission_profile()
    owner = route_owner
    admit = session_local._admit_create_request

    def admit_then_disable(*args):
        request_id = admit(*args)
        monkeypatch.setattr(owner.authority, "allow_route_lock_create", False)
        return request_id

    monkeypatch.setattr(session_local, "_admit_create_request", admit_then_disable)
    with owner.no_create_work(), pytest.raises(AuthorityRefusal) as refused:
        stage_local_session(
            owner.authority,
            owner.remote.actor,
            owner.params(request_id="slot", fallback="none"),
            client_local=True,
        )
    assert (refused.value.reason, refused.value.field) == (
        "route_lock_unsupported",
        "fallback",
    )
    assert owner.authority.persistence.sessions.count_sessions() == 0


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("route_owner", [True], indirect=True)
def test_pending_commit_without_create_slot(route_owner, admission_profile):
    from gateway.session_local import commit_local_session

    admission_profile()
    owner = route_owner
    db = owner.authority.persistence
    staged = stage_local_session(
        owner.authority,
        owner.remote.actor,
        owner.params(request_id="slot", fallback="none"),
        client_local=True,
    )
    assert staged.pending_launch is not None
    del staged.create_slot
    with owner.no_create_work(), pytest.raises(AuthorityRefusal) as refused:
        commit_local_session(db, epoch=owner.authority.epoch, receipt=staged)
    assert (refused.value.reason, refused.value.field) == (
        "route_lock_unsupported",
        "fallback",
    )
    assert db.sessions.count_sessions() == 0


def _changed_lock(policy, **fields):
    return json.dumps(
        dict(json.loads(policy["route_lock_json"]), **fields),
        sort_keys=True,
        separators=(",", ":"),
    )


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize(
    "case",
    [
        "refresh",
        "model",
        "branch",
        "metadata",
        "version",
        "kind",
        "marker",
        "blob",
        "route",
        "frozen-route",
        "tag",
        "seal",
        "donor-lock",
        "owner",
        "lineage",
        "duplicate-route",
        "missing-key",
        "route-value",
        "policy-model",
        "noncanonical",
        "credential-ref",
        "follow-request",
        "follow-adopted",
    ],
)
async def test_locked_receipt_cannot_be_mutated_removed_or_spliced(
    route_owner, admission_profile, case, monkeypatch
):
    owner = route_owner
    authority = owner.authority
    db = authority.persistence
    admission_profile()

    async def create(request, **fields):
        reply = await owner.rpc(
            "session.create", owner.params(source="acp", request_id=request, **fields)
        )
        return reply["result"]["session_id"]

    async def mutate(sid, op, **payload):
        row = db.sessions.get(sid)
        return await owner.rpc(
            "session.mutate",
            dict(
                session_id=sid,
                request_id=op + str(row.runtime_revision) + str(payload),
                operation=op,
                payload=payload,
                expected_revision=row.runtime_revision,
                expected_generation=row.runtime_generation,
            ),
        )

    sid = await create("locked", fallback="none")
    saved = db.bindings.receipt(sid)
    policy = saved.policy
    if case == "metadata":
        assert (await mutate(sid, "edit_policy", policy="session"))["result"][
            "edit_approval_policy"
        ] == "session"
        assert (
            db.bindings.receipt(sid).policy["route_lock_json"]
            == policy["route_lock_json"]
        )
        # A physical reset advances the head, not the sealed logical owner.
        target = (await mutate(sid, "reset"))["result"]["target_session_id"]
        advanced = db.bindings.receipt(sid)
        assert advanced.lineage == (sid, target) and target != sid
        assert advanced.policy["route_lock_json"] == policy["route_lock_json"]
        assert "result" in await owner.rpc("session.resume", {"session_id": sid})
        return
    if case in {"model", "branch", "refresh"}:
        plain = await create("plain")
        unlocked = db.bindings.receipt(plain).policy
        before = owner.counts()
        if case in {"model", "branch"}:
            from gateway import session_local_mcp, session_mutation_model
            from persistence.authority.runtime import PreparedMutation, parse_mutation
            from unittest.mock import AsyncMock

            target, name = (
                (session_local_mcp, "prepare_branch_editor")
                if case == "branch"
                else (session_mutation_model, "prepare_model")
            )
            prepare = AsyncMock(wraps=getattr(target, name))
            monkeypatch.setattr(target, name, prepare)
            # The native store also refuses, even with a matching snapshot and unchanged policy.
            row = db.sessions.get(sid)
            fields = dict(
                session_id=sid,
                principal_id=saved.principal_id,
                request_id="native",
                expected_revision=row.runtime_revision,
                expected_generation=row.runtime_generation,
                command=parse_mutation(
                    case, {} if case == "branch" else {"model": policy["model"]}
                ),
            )
            prepared = None
            if case == "model":
                snapshot = db.runtime.prepare_mutation(authority.epoch, **fields)
                prepared = PreparedMutation(snapshot, {"policy": policy})
            with pytest.raises(AuthorityRefusal, match="route_lock_unsupported"):
                db.runtime.mutate(
                    authority.epoch, **fields, prepared=prepared, owner=None
                )
            assert db.sessions.get(sid) == row and db.bindings.receipt(sid) == saved
            assert owner.counts() == before
        if case == "model":
            for model in ("vendor/other", "reset"):
                reply = await mutate(sid, "model", model=model)
                assert reply["error"]["data"]["reason"] == "route_lock_unsupported"
            assert db.bindings.receipt(sid) == saved
            prepare.assert_not_called()
            # The unlocked switch takes the ordinary resolver's plugin-recovery rung.
            owner.calls["recover_for_provider"].side_effect = None
            reply = await mutate(
                plain, "model", model="vendor/other", provider="openrouter"
            )
            assert "result" in reply, reply.get("error")
            assert reply["result"]["model"] == "vendor/other"
            prepare.assert_awaited_once()
        elif case == "branch":
            reply = await mutate(sid, "branch")
            assert reply["error"]["data"]["reason"] == "route_lock_unsupported"
            assert owner.counts() == before
            prepare.assert_not_called()
            child = (await mutate(plain, "branch"))["result"]["branched_session_id"]
            prepare.assert_awaited_once()
            assert db.bindings.receipt(child).policy.get("route_lock_json") is None
        else:
            generation = db.sessions.get(plain).runtime_generation
            changed = dict(unlocked, edit_approval_policy="session")
            assert (
                db.runtime.commit_refreshed_policy(
                    authority.epoch,
                    session_id=plain,
                    old=unlocked,
                    new=changed,
                    generation=generation,
                )
                == generation + 1
            )
            assert db.bindings.receipt(plain).policy == changed
            # Both sides of an add/drop are otherwise internally consistent.
            for target, old, new in (
                (
                    sid,
                    policy,
                    dict(policy, route_lock_json=_changed_lock(policy, seal="0" * 64)),
                ),
                (
                    sid,
                    policy,
                    dict(
                        policy,
                        route_lock_json=None,
                        request_json=unlocked["request_json"],
                    ),
                ),
                (
                    plain,
                    changed,
                    dict(
                        changed,
                        route_lock_json=policy["route_lock_json"],
                        request_json=policy["request_json"],
                    ),
                ),
                (sid, policy, dict(policy, model="vendor/other")),
                (sid, policy, dict(policy, request_json=unlocked["request_json"])),
                (
                    sid,
                    policy,
                    dict(
                        policy,
                        config_json=json.dumps({"model": {"provider": "custom"}}),
                    ),
                ),
            ):
                gen = db.sessions.get(target).runtime_generation
                with pytest.raises(AuthorityRefusal):
                    db.runtime.commit_refreshed_policy(
                        authority.epoch,
                        session_id=target,
                        old=old,
                        new=new,
                        generation=gen,
                    )
                assert db.sessions.get(target).runtime_generation == gen
                assert db.bindings.receipt(target).policy == old
        return

    await _check_cold_refusal(owner, saved, case)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_reasoning_edit_preserves_frozen_base_url(
    route_owner, admission_profile
):
    from dataclasses import asdict
    from gateway.session_mutation_policy import prepare_reasoning
    from persistence.authority.runtime import PreparedMutation, parse_mutation

    owner = route_owner
    authority = owner.authority
    db = authority.persistence
    admission_profile({"base_url": _URL})
    params = owner.params(source="acp", request_id="frozen", fallback="none")
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    row = db.sessions.get(sid)
    raw = db.state_meta.get(policy_key(sid))
    payload = {"effort": "high"}
    fields = dict(
        session_id=sid,
        principal_id="owner",
        request_id="reasoning",
        expected_revision=row.runtime_revision,
        expected_generation=row.runtime_generation,
        command=parse_mutation("reasoning", payload),
    )
    snapshot = db.runtime.prepare_mutation(authority.epoch, **fields)
    edit = await prepare_reasoning(
        authority, authority.sessions[sid], payload, {"snapshot": asdict(snapshot)}
    )
    policy = edit["policy"]
    config = json.loads(policy["config_json"])
    # A trailing slash is a valid OpenRouter endpoint but is still a change to the frozen config.
    config["model"]["base_url"] += "/"

    def commit(candidate):
        return db.runtime.mutate(
            authority.epoch,
            **fields,
            owner=None,
            prepared=PreparedMutation(snapshot, {"policy": candidate}),
        )

    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        commit(dict(policy, config_json=json.dumps(config)))
    assert db.state_meta.get(policy_key(sid)) == raw
    assert db.sessions.get(sid) == row
    assert commit(policy).result["effort"] == "high"
    assert db.bindings.receipt(sid).policy["config_json"] == policy["config_json"]


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_restore_refuses_legacy_route_identity(
    route_owner, admission_profile
):
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_local_recovery import restore_local_session

    owner = route_owner
    authority = owner.authority
    db = authority.persistence
    registry = SessionAuthorities(owner.home.parent)
    registry.add(owner.home, authority, name="alpha")
    authority.runner.session_authorities = registry
    authority.runner.session_store.config.multiplex_profiles = True
    admission_profile(root={"terminal": {"cwd": str(owner.home)}})
    params = owner.params(source="acp", request_id="route-identity", fallback="none")
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    receipt = json.loads(db.state_meta.get(policy_key(sid)))
    assert receipt["route"].startswith("agent:alpha:local:")
    # Ordinary recovery promotes this matching legacy route/entry pair. A sealed receipt must not.
    receipt["entry"]["session_key"] = receipt["route"] = receipt["route"].replace(
        "agent:alpha:", "agent:main:", 1
    )
    raw_holder(db)._execute_write(
        lambda conn: conn.execute(
            "UPDATE state_meta SET value=? WHERE key=?",
            (json.dumps(receipt), policy_key(sid)),
        )
    )
    authority.sessions.pop(sid)
    before = owner.counts()
    with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
        restore_local_session(authority, sid)
    assert sid not in authority.sessions and owner.counts() == before


async def _check_cold_refusal(owner, saved, case):
    from gateway.session_policy import FOLLOW_ADOPTED
    from gateway.session_route_lock import policy_lock

    # Only these recovery cases plant corruption. The donor is a separately minted owner-bound receipt.
    authority = owner.authority
    db = authority.persistence
    sid, policy = saved.session_id, saved.policy
    holder = raw_holder(db)
    with holder._read_ctx() as conn:
        original = conn.execute(
            "SELECT value FROM state_meta WHERE key=?", (policy_key(sid),)
        ).fetchone()[0]
    receipt = json.loads(original)
    damaged = receipt["policy"]
    policy_edits = {
        "route-value": {"route_lock_json": _changed_lock(policy, provider="custom")},
        "policy-model": {"model": "vendor/other"},
        "noncanonical": {"route_lock_json": " " + policy["route_lock_json"]},
        "credential-ref": {"credential_ref": "fixture-ref"},
        "follow-request": {
            "request_json": json.dumps(
                dict(json.loads(policy["request_json"]), follow_profile_config=True)
            )
        },
        "follow-adopted": {
            "config_json": json.dumps(
                {**json.loads(policy["config_json"]), FOLLOW_ADOPTED: True}
            )
        },
    }
    if case in policy_edits:
        damaged.update(policy_edits[case])
        # Policy validation must refuse independently of the later MAC verification.
        with pytest.raises(AuthorityRefusal, match="storage_unavailable"):
            policy_lock(damaged)
    receipt_edits = {
        "route": {"route": receipt["route"] + ":other"},
        "owner": {"principal_id": receipt["principal_id"] + "-other"},
        "lineage": {"lineage": ["other", sid]},
    }
    lock_edits = {"version": {"version": 2}, "kind": {"credential_kind": "other"}}
    if case in {"tag", "seal", "donor-lock"}:
        ticket = authority.runner.session_ticket_store.mint(
            profile_id=authority.profile_id,
            subject="other-owner",
            purpose="interactive",
        )
        with owner.client.websocket_connect(
            "ws://127.0.0.1/api/ws",
            subprotocols=["hermes-gateway-v1", "hermes-gateway-ticket." + ticket],
        ) as ws:
            assert ws.receive_json()["params"]["payload"]["session_authority"] is True
            reply = await owner.rpc(
                "session.create",
                owner.params(
                    source="acp", request_id=saved.request_id, fallback="none"
                ),
                ws=ws,
            )
            donor = db.bindings.receipt(reply["result"]["session_id"])
            assert donor.principal_id != saved.principal_id
        field = "credential_tag" if case == "tag" else "seal"
        other = json.loads(donor.policy["route_lock_json"])
        fields = other if case == "donor-lock" else {field: other[field]}
        lock_edits[case] = fields
    if case in lock_edits:
        damaged["route_lock_json"] = _changed_lock(policy, **lock_edits[case])
    if case in receipt_edits:
        receipt.update(receipt_edits[case])

    def drop_marker():
        request = json.loads(damaged["request_json"])
        del request["fallback"]
        damaged["request_json"] = json.dumps(request)

    def custom_provider():
        config = json.loads(damaged["config_json"])
        config["model"]["provider"] = "custom"
        damaged["config_json"] = json.dumps(config)

    other_damage = {
        "marker": drop_marker,
        "blob": lambda: damaged.pop("route_lock_json"),
        "frozen-route": custom_provider,
        "missing-key": (owner.home / "gateway" / "route-lock.key").unlink,
    }
    if case in other_damage:
        other_damage[case]()
    raw = json.dumps(receipt)
    if case == "duplicate-route":
        raw = (
            '{"route":"other",' + raw[1:]
        )  # last-wins would silently recover the valid original
    holder._execute_write(
        lambda conn: conn.execute(
            "UPDATE state_meta SET value=? WHERE key=?", (raw, policy_key(sid))
        )
    )
    authority.sessions.pop(sid)
    from gateway.session_local_recovery import recover_local_sessions

    recover_local_sessions(authority)
    assert sid not in authority.sessions
    reply = await owner.rpc("session.resume", {"session_id": sid})
    assert reply["error"]["data"]["reason"] == "storage_unavailable"
    assert sid not in authority.sessions


@contextmanager
def _retry_socket(owner, subject):
    ticket = owner.authority.runner.session_ticket_store.mint(
        profile_id=str(owner.home), subject=subject, purpose="interactive"
    )
    with owner.client.websocket_connect(
        "ws://127.0.0.1/api/ws",
        subprotocols=["hermes-gateway-v1", "hermes-gateway-ticket." + ticket],
    ) as ws:
        assert ws.receive_json()["params"]["payload"]["session_authority"]
        yield ws


def _retry_authority(home, instance_id):
    from gateway import run

    runner = run.GatewayRunner(GatewayConfig(sessions_dir=home / "sessions"))
    db = runner.session_store.persistence
    runner.session_authority = SessionAuthority(
        runner,
        profile_id=str(home),
        instance_id=instance_id,
        persistence=db,
        epoch=db.runtime.begin_epoch(instance_id=instance_id),
        allow_route_lock_create=True,
    )
    return runner.session_authority


def _overlapping_retry(owner, params, admission_profile, rotated, discovery):
    from gateway.session_local import commit_local_session
    from persistence.authority.bindings import NewSessionBinding

    authority = owner.authority
    db = authority.persistence

    def stage(*, locked=True, **changes):
        launch = dict(params, **changes)
        if not locked:
            del launch["fallback"]
        return stage_local_session(
            authority, owner.remote.actor, launch, client_local=True
        )

    def commit(receipt):
        return commit_local_session(db, epoch=authority.epoch, receipt=receipt)

    exact = stage()
    admission_profile(env=rotated)
    winner, changed = stage(), stage(ignore_rules=True)
    admission_profile({"default": "vendor/changed"}, env=rotated)
    new_model = stage()
    assert new_model["policy"]["model"] == "vendor/changed" != winner["policy"]["model"]
    other_editor = stage(
        editor={
            "mcp_servers": [
                {"name": "other", "command": "other", "args": [], "env": []}
            ]
        }
    )
    unlocked = stage(locked=False, api_key="fixture-client-key")
    assert exact["policy"]["route_lock_json"] != winner["policy"]["route_lock_json"]
    commit(winner)
    sid = winner["session_id"]
    saved = db.bindings.receipt(sid)
    assert saved.policy["route_lock_json"] == winner["policy"]["route_lock_json"]
    held = authority._local_prefill[sid]
    for loser in (exact, new_model):
        result = commit(loser)
        assert not result.created and result.binding == saved
    wrong_route = exact["route"] + ":other"
    candidate = NewSessionBinding(
        **dict(
            exact,
            route=wrong_route,
            entry=dict(exact["entry"], session_key=wrong_route),
        ),
        created_source=None,
    )
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        db.bindings.reserve(
            epoch=authority.epoch,
            binding=candidate,
            client_request=exact.client_request,
            owner=None,
        )
    assert db.bindings.receipt(sid) == saved
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        commit(changed)
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        commit(other_editor)
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        commit(unlocked)
    assert not getattr(authority, "_local_launch_keys", {})
    discovery.assert_called_once()
    assert list(authority._local_editor_mcp.values()) == [
        params["editor"]["mcp_servers"]
    ]
    assert db.bindings.receipt(sid) == saved and authority._local_prefill[sid] is held
    assert db.sessions.count_sessions() == 1


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize("locked_wins", [True, False])
async def test_flip_after_unlocked_key_staging_keeps_only_winners_key(
    route_owner, admission_profile, locked_wins, monkeypatch
):
    from gateway.session_local import commit_local_session
    from tools.mcp import manager

    admission_profile()
    authority = route_owner.authority
    params = route_owner.params(request_id="flip", source="acp")
    servers = [{"name": "fixture", "command": "fixture", "args": [], "env": []}]
    discovery = Mock(return_value=None)
    monkeypatch.setattr(manager, "register_mcp_servers", discovery)
    plain = stage_local_session(
        authority,
        route_owner.remote.actor,
        dict(params, api_key="fixture-key", editor={"mcp_servers": servers}),
        client_local=True,
    )
    discovery.assert_called_once()
    assert list(authority._local_launch_keys.values()) == ["fixture-key"]
    locked = stage_local_session(
        authority,
        route_owner.remote.actor,
        dict(params, fallback="none"),
        client_local=True,
    )
    winner, loser = (locked, plain) if locked_wins else (plain, locked)
    db = authority.persistence
    saved = commit_local_session(db, epoch=authority.epoch, receipt=winner)
    assert saved.created
    expected = [] if locked_wins else ["fixture-key"]
    assert list(getattr(authority, "_local_launch_keys", {}).values()) == expected
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        commit_local_session(db, epoch=authority.epoch, receipt=loser)
    assert db.bindings.receipt(winner["session_id"]) == saved.binding
    assert list(getattr(authority, "_local_launch_keys", {}).values()) == expected
    assert list(authority._local_editor_mcp.values()) == (
        [] if locked_wins else [servers]
    )
    discovery.assert_called_once()


async def _cold_create(owner, saved, params):
    fresh = _retry_authority(owner.home, owner.authority.instance_id)
    assert saved.session_id not in fresh.sessions
    owner.authority.runner.session_authority = fresh
    with _retry_socket(owner, saved.principal_id) as ws:
        reply = await owner.rpc("session.create", params, ws=ws)
        assert saved.session_id in fresh.sessions
        return reply


async def _other_profile_retry(owner, saved, params, admission_profile):
    from hermes_constants import (
        get_process_hermes_home,
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    home = owner.home.parent / "second-profile"
    home.mkdir()
    peer_key = "sk-or-v1-" + "p" * 32
    model = "vendor/peer"
    admission_profile(
        {"default": model}, env={"OPENROUTER_API_KEY": peer_key}, home=home
    )
    token = set_hermes_home_override(home)
    try:
        peer = _retry_authority(home, "second")
    finally:
        reset_hermes_home_override(token)
    assert get_process_hermes_home() == owner.home
    second = peer.persistence
    assert second.scope.profile_dir == home
    connection = AuthorityConnection(
        peer,
        object(),
        dict(
            user_id=saved.principal_id,
            provider="local",
            profile_id=peer.profile_id,
            instance_id=peer.instance_id,
            native_bootstrap=True,
            capabilities=["session:create", "session:read", "session:control"],
        ),
    )
    try:
        reply = await connection.dispatch(
            {"id": 1, "method": "session.create", "params": params}
        )
        assert "result" in reply, reply.get("error")
        other = reply["result"]["session_id"]
        assert (
            other != saved.session_id
            and owner.authority.persistence.sessions.get(other) is None
        )
        assert second.sessions.get(saved.session_id) is None
        binding = second.bindings.receipt(other)
        assert (binding.profile_id, binding.principal_id) == (
            str(home),
            saved.principal_id,
        )
        lock = json.loads(binding.policy["route_lock_json"])
        assert lock["model"] == model
        identity = [
            str(home),
            saved.principal_id,
            saved.request_id,
            other,
            binding.route,
        ]
        route = ["api_key", "openrouter", model, _URL, "chat_completions"]
        signing_key = (home / "gateway" / "route-lock.key").read_bytes()

        def matches(credential):
            message = json.dumps(
                [1, "credential", identity, route, credential], separators=(",", ":")
            ).encode()
            return hmac.compare_digest(
                lock["credential_tag"],
                hmac.digest(signing_key, message, "sha256").hex(),
            )

        assert not matches(_KEY), (
            "peer receipt certified the primary profile's credential"
        )
        assert matches(peer_key), "peer receipt did not certify its own credential"
    finally:
        await connection.close()
        close_stores_under(home)


async def _replay_retry(owner, params, saved, reads, discovery, monkeypatch):
    from gateway import session_open, session_policy

    probes = []
    for module, name in (
        (session_open, "open_local"),
        (session_policy, "refresh_profile_hooks"),
    ):
        probe = Mock(wraps=getattr(module, name))
        monkeypatch.setattr(module, name, probe)
        probes.append(probe)
    bound = owner.calls["bind_editor_mcp"].call_count
    for cold in (False, True):
        reply = (
            await _cold_create(owner, saved, params)
            if cold
            else await owner.rpc("session.create", params)
        )
        assert reply["result"]["session_id"] == saved.session_id
        assert not any(
            c.args[0] == "OPENROUTER_API_KEY" for c in reads.call_args_list
        ), "retry selected a credential"
        assert owner.authority.persistence.bindings.receipt(saved.session_id) == saved
        assert owner.calls["bind_editor_mcp"].call_count == bound
        discovery.assert_called_once()
        for probe in probes:
            probe.assert_not_called()


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize("case", ["replay", "changed", "flip", "isolation", "overlap"])
async def test_locked_create_retry_returns_the_winner_and_refuses_relock(
    route_owner, admission_profile, monkeypatch, case
):
    from dataclasses import replace

    owner = route_owner
    authority = owner.authority
    db = authority.persistence
    params = owner.params(
        source="acp", request_id="retry", fallback="none", ignore_rules=False
    )
    if case in {"overlap", "replay"}:
        from tools.mcp import manager

        # The discovery edge reports an offline editor; policy, manifest and reservation are real.
        discovery = Mock(return_value=None)
        monkeypatch.setattr(manager, "register_mcp_servers", discovery)
        params["editor"] = {
            "mcp_servers": [
                {"name": "fixture", "command": "fixture", "args": [], "env": []}
            ]
        }
    rotated = {"OPENROUTER_API_KEY": "sk-or-v1-" + "y" * 32}
    reads = admission_profile()
    if case == "overlap":
        from gateway import session_worker_construct as worker

        read = Mock(wraps=worker._read_prefill)
        monkeypatch.setattr(worker, "_read_prefill", read)
        _overlapping_retry(owner, params, admission_profile, rotated, discovery)
        read.assert_called_once()
        return

    plain = {k: v for k, v in params.items() if k != "fallback"}
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    saved = db.bindings.receipt(sid)
    if case == "replay":
        assert any(c.args[0] == "OPENROUTER_API_KEY" for c in reads.call_args_list)
        admission_profile({"default": "vendor/changed"}, env=rotated)
        await _replay_retry(owner, params, saved, reads, discovery, monkeypatch)
    elif case == "changed":
        reply = await owner.rpc("session.create", dict(params, ignore_rules=True))
        assert reply["error"]["data"]["reason"] == "admission_conflict"
    elif case == "flip":
        reply = await owner.rpc("session.create", plain)
        assert reply["error"]["data"]["reason"] == "admission_conflict"
        plain = dict(plain, request_id="plain")
        assert (await owner.rpc("session.create", dict(plain, title="Other session")))[
            "result"
        ]["session_id"] != sid
        reply = await owner.rpc(
            "session.create",
            dict(plain, title="Other session", request_id=saved.request_id),
        )
        assert reply["error"]["data"]["reason"] == "admission_conflict"
        reply = await owner.rpc("session.create", dict(plain, fallback="none"))
        assert reply["error"]["data"]["reason"] == "admission_conflict"
    else:
        with pytest.raises(AuthorityRefusal, match="profile_mismatch"):
            stage_local_session(
                authority,
                replace(owner.remote.actor, profile_id="other"),
                params,
                client_local=True,
            )
        with _retry_socket(owner, "other") as ws:
            other = (await owner.rpc("session.create", params, ws=ws))["result"][
                "session_id"
            ]
            assert other != sid and db.bindings.receipt(other).principal_id == "other"
        assert (await owner.rpc("session.create", dict(params, request_id="new")))[
            "result"
        ]["session_id"] != sid
        await _other_profile_retry(owner, saved, params, admission_profile)
    assert db.bindings.receipt(sid) == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_unlocked_retry_keeps_the_frozen_alias_client_env_and_explicit_key(
    route_owner, admission_profile
):
    owner = route_owner
    alias = {
        "model": "vendor/model",
        "provider": "custom",
        "base_url": "http://fake.invalid/v1",
        "api_key": "alias-key",
    }
    admission_profile(root={"model_aliases": {"fixture-alias": alias}})
    params = owner.params(
        request_id="alias",
        model="fixture-alias",
        client_env={"HERMES_EPHEMERAL_SYSTEM_PROMPT": "first"},
    )
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    saved = owner.authority.persistence.bindings.receipt(sid)
    assert (
        json.loads(saved.policy["request_json"])["model_requested"] == "fixture-alias"
    )
    admission_profile()  # The alias no longer exists in the current profile.
    assert (await owner.rpc("session.create", params))["result"]["session_id"] == sid
    reply = await owner.rpc(
        "session.create",
        dict(params, client_env={"HERMES_EPHEMERAL_SYSTEM_PROMPT": "changed"}),
    )
    assert reply["error"]["data"]["reason"] == "invalid_params"
    assert owner.authority.persistence.bindings.receipt(sid) == saved

    explicit = owner.params(
        request_id="explicit",
        model="m",
        base_url="http://fake.invalid/v1",
        api_key="fixture-key",
    )
    sid = (await owner.rpc("session.create", explicit))["result"]["session_id"]
    assert (await owner.rpc("session.create", explicit))["result"]["session_id"] == sid
    reply = await owner.rpc("session.create", dict(explicit, api_key="different"))
    assert reply["error"]["data"]["reason"] == "admission_conflict"


@pytest.mark.asyncio
async def test_unlocked_alias_retry_normalizes_explicit_provider(
    route_owner, admission_profile
):
    owner = route_owner
    alias = {
        "model": "vendor/model",
        "provider": "custom",
        "base_url": "http://fake.invalid/v1",
    }
    admission_profile(root={"model_aliases": {"fixture-alias": alias}})
    params = owner.params(
        request_id="spaces", model="fixture-alias", provider=" custom "
    )
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    saved = owner.authority.persistence.bindings.receipt(sid)
    assert json.loads(saved.policy["request_json"])["provider"] == "custom"
    admission_profile()  # The frozen alias receipt is the only source for a retry.
    assert (await owner.rpc("session.create", params))["result"]["session_id"] == sid
    reply = await owner.rpc("session.create", dict(params, provider="different"))
    assert reply["error"]["data"]["reason"] == "invalid_params"


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_resume_after_profile_edit_skips_refresh(
    route_owner, admission_profile, monkeypatch, caplog
):
    owner = route_owner
    admission_profile()
    params = owner.params(request_id="refresh", fallback="none")
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    db = owner.authority.persistence
    saved = db.bindings.receipt(sid)
    admission_profile({"default": "vendor/changed"}, root={"agent": {"max_turns": 7}})
    cls = type(db.runtime)
    original = cls.commit_refreshed_policy
    calls = []

    def observed(self, *args, **kwargs):
        calls.append(kwargs["session_id"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, "commit_refreshed_policy", observed)
    with _retry_socket(owner, saved.principal_id) as ws:
        caplog.clear()
        reply = await owner.rpc("session.resume", {"session_id": sid}, ws=ws)
    assert reply["result"]["session_id"] == sid and db.bindings.receipt(sid) == saved
    assert not calls
    assert not [
        r
        for r in caplog.records
        if r.levelno >= 30 and r.name == "gateway.session_policy_refresh"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "locked", [False, pytest.param(True, marks=pytest.mark.platforms("posix"))]
)
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_resume_of_a_copied_chat_id_is_refused(
    route_owner, admission_profile, locked
):
    """A row naming a local session's chat_id outside its lineage resumes nothing, before any seal check."""
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession

    owner = route_owner
    admission_profile()
    lock = {"fallback": "none"} if locked else {}
    params = owner.params(request_id="copied-owner", **lock)
    sid = (await owner.rpc("session.create", params))["result"]["session_id"]
    db = owner.authority.persistence
    db.sessions.create(
        NewSession(
            session_id=SessionId("copied"), source="cli", chat_id=sid, user_id="owner"
        )
    )
    reply = await owner.rpc("session.resume", {"session_id": "copied"})
    assert reply["error"]["data"]["reason"] == "storage_unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
@pytest.mark.parametrize("operation", ["resume", "omit", "attach"])
async def test_unlocked_reconnect_during_drain(
    route_owner, native_reader, operation, monkeypatch
):
    from gateway.session_contract import SessionRef

    owner = route_owner
    params = owner.params(request_id="drain")
    create = dict(id=0, method="session.create", params=params)
    created = await native_reader.dispatch(create)
    sid = created["result"]["session_id"]
    monkeypatch.setattr(owner.authority.runner, "_draining", True)
    if operation == "attach":
        ref = SessionRef(str(owner.home), sid)
        snapshot = await owner.authority.attach(native_reader.actor, ref)
        assert snapshot.handle.ref == ref
    else:
        params = {"session_id": sid, "omit_messages": operation == "omit"}
        reply = await native_reader.dispatch(
            dict(id=1, method="session.resume", params=params)
        )
        assert reply["result"]["session_id"] == sid


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [False, True], indirect=True)
@pytest.mark.parametrize(
    "locked", [False, pytest.param(True, marks=pytest.mark.platforms("posix"))]
)
@pytest.mark.parametrize("operation", ["resolve-attach", "resume"])
async def test_concurrent_cold_reads_share_publication(
    route_owner, native_reader, admission_profile, monkeypatch, locked, operation
):
    authority, actor = route_owner.authority, native_reader.actor
    admission_profile()
    # The switch gates creation, not reading a previously locked session.
    with monkeypatch.context() as create:
        if locked:
            create.setattr(authority, "allow_route_lock_create", True)
        ref = await _read_session(route_owner, native_reader, "race", locked=locked)
    authority.sessions.pop(ref.session_id)
    if operation == "resolve-attach":
        handle, snapshot = await _during_first_prepare(
            monkeypatch,
            authority.resolve(actor, ref),
            lambda: authority.attach(actor, ref, history=False),
        )
        assert handle.ref == snapshot.handle.ref == ref
        return

    def resume(rid):
        params = {"session_id": ref.session_id}
        frame = dict(id=rid, method="session.resume", params=params)
        return native_reader.dispatch(frame)

    replies = await _during_first_prepare(monkeypatch, resume(1), lambda: resume(2))
    for reply in replies:
        assert "result" in reply, reply.get("error")
        assert reply["result"]["session_id"] == ref.session_id


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["epoch", "replace", "remove"])
async def test_read_refuses_stale_prepare(
    route_owner, native_reader, monkeypatch, change
):
    from copy import copy

    authority = route_owner.authority
    ref = await _read_session(route_owner, native_reader, "stale")
    sid = ref.session_id
    if change == "epoch":
        authority.sessions.pop(sid)

    async def invalidate():
        if change == "epoch":
            runtime = authority.persistence.runtime
            authority.epoch = runtime.begin_epoch(instance_id="next")
        elif change == "replace":
            authority.sessions[sid] = copy(authority.sessions[sid])
        else:
            authority.sessions.pop(sid)

    read = authority.attach(native_reader.actor, ref, history=False)
    with pytest.raises(AuthorityRefusal, match="stale_epoch"):
        await _during_first_prepare(monkeypatch, read, invalidate)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    (
        "resume omit title latest attach cold no-history history transcript events.since "
        "info worktrees config.get prompt.btw preview.restart handoff.state model.options hosted"
    ).split(),
)
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_contended_seal_check_does_not_block_owner_loop(
    route_owner, admission_profile, native_reader, monkeypatch, operation
):
    from tests.fixtures.storage_seed import seed_messages

    admission_profile()
    if operation == "hosted":
        await _check_hosted_read(route_owner, native_reader, monkeypatch)
        return
    authority, connection = route_owner.authority, native_reader
    ref = await _read_session(route_owner, connection, f"seal-{operation}", locked=True)
    sid = ref.session_id
    if operation in {"attach", "cold", "no-history"}:
        if operation == "cold":
            authority.sessions.pop(sid)
        read = authority.attach(
            connection.actor, ref, history=operation != "no-history"
        )
        snapshot = await _ping_during_verification(connection, read, monkeypatch)
        assert snapshot.handle.ref == ref
        return
    params = {"session_id": sid}
    if operation not in {"resume", "omit", "title", "latest"}:
        method = f"session.{operation}"
        if operation in {"prompt.btw", "preview.restart"}:
            from gateway import session_tui_side

            spawn = Mock(return_value={"task_id": "side"})
            monkeypatch.setattr(session_tui_side, "_spawn", spawn)
            method = operation
            params["text" if method == "prompt.btw" else "url"] = "http://localhost"
        elif operation != "history":
            authority.sessions.pop(sid)
            if operation in {"handoff.state", "model.options", "config.get"}:
                method = operation
            if operation == "config.get":
                params["key"] = "busy"
        read = connection.dispatch(dict(id=21, method=method, params=params))
        assert "result" in await _ping_during_verification(
            connection, read, monkeypatch
        )
        if operation in {"prompt.btw", "preview.restart"}:
            spawn.assert_called_once()
        return
    if operation == "title":
        authority.persistence.sessions.set_title(sid, "contention")
        params = {"title": "contention"}
    elif operation == "latest":
        seed_messages(authority.persistence, sid, {"role": "user", "content": "hi"})
        params = {"latest": "cli"}
    elif operation == "omit":
        params["omit_messages"] = True
    read = connection.dispatch(dict(id=21, method="session.resume", params=params))
    reply = await _ping_during_verification(connection, read, monkeypatch)
    assert reply["result"]["session_id"] == sid


@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [False, True], indirect=True)
async def test_unlocked_create_reservation_does_not_block_owner_loop(
    route_owner, monkeypatch
):
    from threading import Event
    from gateway import session_local

    owner = route_owner
    entered, release, second_stage = Event(), Event(), Event()

    original_stage = session_local.stage_local_session

    def observe_stage(*args, **kwargs):
        if entered.is_set():
            second_stage.set()
        return original_stage(*args, **kwargs)

    monkeypatch.setattr(session_local, "stage_local_session", observe_stage)
    bindings = owner.authority.persistence.bindings
    reserve = bindings.reserve

    def paused_reserve(*args, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(4)
        return reserve(*args, **kwargs)

    monkeypatch.setattr(bindings, "reserve", paused_reserve)
    params = owner.params(request_id="paused-reservation")
    create1 = asyncio.create_task(
        owner.remote.dispatch(dict(id=1, method="session.create", params=params))
    )
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        create2 = asyncio.create_task(
            owner.remote.dispatch(dict(id=2, method="session.create", params=params))
        )
        assert await asyncio.to_thread(second_stage.wait, 2)
        ping = await asyncio.wait_for(
            owner.remote.dispatch(dict(id=3, method="ping", params={})), 2
        )
        assert ping["result"]["pong"] is True and not create1.done()
    finally:
        release.set()
    assert "result" in await create1
    assert "result" in await create2


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_contended_locked_retry_keeps_authority_responsive(
    locked_retry, monkeypatch
):
    connection, request = locked_retry
    retry = connection.dispatch(request)
    reply = await _ping_during_verification(connection, retry, monkeypatch)
    assert reply["error"]["data"]["reason"] == "storage_unavailable"


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_owner", [True], indirect=True)
async def test_locked_retry_exhausts_key_lock_timeout(locked_retry, monkeypatch):
    connection, request = locked_retry
    clock, attempts = _retry_clock(monkeypatch, [0.0, 0.249, 0.250, 1.0])
    reply = await asyncio.wait_for(connection.dispatch(request), 3)
    assert attempts.call_count == 2  # retry at 249 ms, refuse at 250 ms
    assert clock.monotonic.call_count == 3
    assert reply["error"]["data"]["reason"] == "storage_unavailable"
