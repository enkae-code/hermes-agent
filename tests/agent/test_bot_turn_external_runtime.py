"""A bot turn never reaches an external-process (ACP) runtime: its CLI's own tools and fs callbacks act on the
owner's host. Vetoed before turn-start compaction (primary and auxiliary routes) and refused at route binding
(fallback, voice route)."""

from types import SimpleNamespace

import pytest

from agent import route_binding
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
