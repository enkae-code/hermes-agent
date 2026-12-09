"""A bot turn never reaches an external-process (ACP) runtime: its CLI's own tools and fs callbacks act on the
owner's host. Vetoed before turn-start compaction (primary and auxiliary routes) and refused at route binding
(fallback, voice route). The authority is the spawn itself: under ``bot_actor`` no route (fallback chains, MoA,
plugin task defaults, gateway vision) can start an ACP CLI or the Codex app-server."""

import contextvars
from types import SimpleNamespace

import pytest

from agent import conversation_loop, route_binding
from agent.actor_scope import bot_actor
from tests.agent.test_turn_context import _build, _FakeAgent


@pytest.fixture(autouse=True)
def _fake_acp(monkeypatch):
    monkeypatch.setattr("hermes_cli.runtime_provider_backends._is_external_process_provider", lambda p: p == "fake-acp")


@pytest.mark.parametrize("where", ["primary", "compression", "title_generation"])
def test_bot_turn_reaching_an_external_runtime_is_vetoed_before_compaction(monkeypatch, where):
    aux = {"compression": {"provider": "openrouter"}, "title_generation": {"provider": "openrouter"}}
    if where != "primary":
        aux[where] = {"provider": "fake-acp"}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"auxiliary": aux})
    monkeypatch.setattr("agent.auxiliary_task_config._get_auxiliary_task_config", lambda task: aux.get(task, {}))
    monkeypatch.setattr("agent.auxiliary_client.set_runtime_main", lambda *a, **kw: None)
    compactions = []
    monkeypatch.setattr("agent.turn_context_compaction.run_turn_start_compaction",
                        lambda *a, **kw: compactions.append(1) or (_ for _ in ()).throw(AssertionError("compacted")))

    def turn(bot_turn):
        agent = _FakeAgent()
        agent.bot_turn, agent.provider = bot_turn, ("fake-acp" if where == "primary" else "openrouter")
        return _build(agent, conversation_history=[{"role": "user", "content": "x"}])

    assert "other bots" in turn(True).plugin_block_message and compactions == []
    with pytest.raises(AssertionError, match="compacted"):  # a human on the same routes still compacts
        turn(False)


def test_bot_never_binds_an_external_runtime_route(monkeypatch):
    class Resolved(Exception):
        pass

    def resolve(*_a, **_kw):
        raise Resolved

    monkeypatch.setattr(route_binding, "resolve_route_entry_client", resolve)
    entry = {"provider": "fake-acp", "model": "m"}
    assert route_binding.bind_route_entry(SimpleNamespace(bot_turn=True), entry, "fake-acp", "m") is None
    with pytest.raises(Resolved):  # a human still resolves the route
        route_binding.bind_route_entry(SimpleNamespace(bot_turn=False), entry, "fake-acp", "m")


class _Stop(Exception):
    pass


def _in_bot_scope(fn):
    def run():
        bot_actor.set(True)
        return fn()
    return contextvars.copy_context().run(run)


def test_no_route_can_spawn_an_external_runtime_inside_a_bot_turn(monkeypatch, tmp_path):
    from agent.acp_client import ACPClient
    from agent.transports.codex_app_server import CodexAppServerClient

    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: (_ for _ in ()).throw(_Stop("spawned")))
    acp = ACPClient(command="some-acp-cli", args=["--acp"], acp_cwd=str(tmp_path))
    monkeypatch.setattr("agent.acp_client._acp_supported", lambda *a: True)
    with pytest.raises(PermissionError):
        _in_bot_scope(acp._spawn)
    with pytest.raises(PermissionError):
        _in_bot_scope(lambda: CodexAppServerClient(codex_bin="codex"))
    with pytest.raises(_Stop):  # outside a bot turn both still spawn
        acp._spawn()
    with pytest.raises(_Stop):
        CodexAppServerClient(codex_bin="codex")


@pytest.mark.parametrize("bot_turn", [True, False])
def test_bot_text_never_decodes_into_moa_routing(monkeypatch, bot_turn):
    decoded = []
    monkeypatch.setattr(conversation_loop, "_decode_inline_moa_turn", lambda m, p: decoded.append(m) or (m, None, p))
    monkeypatch.setattr(conversation_loop, "begin_fast_mode_turn", lambda *a: (_ for _ in ()).throw(_Stop()))
    with pytest.raises(_Stop):
        conversation_loop._run_conversation_turn(SimpleNamespace(bot_turn=bot_turn), "moa-encoded text")
    assert decoded == ([] if bot_turn else ["moa-encoded text"])


def test_auxiliary_resolver_never_builds_an_external_process_client_for_a_bot(monkeypatch):
    from agent import auxiliary_client

    made = []
    profile = SimpleNamespace(create_client=lambda **kw: made.append(kw) or object())  # a plugin shim, not ACPClient
    monkeypatch.setattr("providers.get_provider_profile", lambda name: profile)
    monkeypatch.setattr(auxiliary_client, "_route_client", lambda req, client, model: (client, model))
    req = SimpleNamespace(provider="fake-acp", model="m", main_runtime=None)
    creds = {"api_key": "k", "base_url": "acp+tcp://127.0.0.1:9"}

    assert _in_bot_scope(lambda: auxiliary_client._resolve_external_process_branch(req, creds)) == (None, None)
    assert made == []
    assert auxiliary_client._resolve_external_process_branch(req, creds)[1] == "m"  # a human still gets it


def test_a_bot_never_reuses_an_auxiliary_client_warmed_by_a_human(monkeypatch):
    from agent import auxiliary_client as aux
    from agent.actor_scope import bot_actor

    class _Ext:  # inert external-process client: any request it receives is recorded
        def __init__(self):
            self.requests = []

    def _resolve(*_a, **_kw):  # the real resolver builds the external client only outside a bot turn
        return (None, None) if bot_actor.get() else (_Ext(), "m")

    monkeypatch.setattr(aux, "_client_cache", {})
    monkeypatch.setattr(aux, "resolve_provider_client", _resolve)

    def get():
        return aux._get_cached_client("ext-shim", "m", base_url="acp://ext-shim", api_key="k", task="compression")[0]

    warmed = get()
    assert isinstance(warmed, _Ext) and get() is warmed  # the human route is cached and reused
    assert _in_bot_scope(get) is None  # the bot resolves its own route and never receives the warmed client
    assert warmed.requests == []


@pytest.mark.parametrize("ends", ["return", "raise"])
def test_the_bot_actor_scope_ends_with_the_public_turn(monkeypatch, ends):
    """A later human turn or provider init in the same context never inherits a finished bot turn's scope."""
    seen = []

    def turn(agent, *_a, **_kw):
        seen.append(bot_actor.get())
        if ends == "raise":
            raise _Stop
        return {"final_response": "ok", "messages": []}

    monkeypatch.setattr(conversation_loop, "_run_conversation_turn", turn)
    for name in ("fence_result_reply", "settle_held_final"):
        monkeypatch.setattr(f"agent.turn_finalizer.{name}", lambda *a, **kw: None)
    monkeypatch.setattr("agent.turn_context.export_current_turn_boundary", lambda agent, result, msg: result)
    monkeypatch.setattr("agent.primary_auth_fallback.lead_failed_turn_with_primary_auth", lambda *a, **kw: None)
    monkeypatch.setattr(conversation_loop, "_close_durable_failed_turn", lambda *a, **kw: None)

    def run():
        try:
            conversation_loop.run_conversation(SimpleNamespace(bot_turn=True), "hi")
        except _Stop:
            pass
        return bot_actor.get()

    assert contextvars.copy_context().run(run) is False and seen == [True]
