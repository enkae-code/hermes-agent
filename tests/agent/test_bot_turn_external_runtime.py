"""A bot turn never runs on an external-process (ACP) runtime: its CLI's own tools and fs callbacks act on the
owner's host. Refused at the turn entry (primary) and at route binding (fallback, voice route)."""

from types import SimpleNamespace

import pytest

from agent import conversation_loop, route_binding


@pytest.fixture(autouse=True)
def _fake_acp(monkeypatch):
    monkeypatch.setattr("hermes_cli.runtime_provider_backends._is_external_process_provider", lambda p: p == "fake-acp")


def test_bot_turn_on_an_external_runtime_is_refused_before_any_request(monkeypatch):
    monkeypatch.setattr(conversation_loop, "_finalize_from_state", lambda agent, s: {"final_response": s.final_response})

    def turn(bot_turn, provider="fake-acp"):
        agent = SimpleNamespace(bot_turn=bot_turn, provider=provider, api_mode="chat_completions")
        return conversation_loop._turn_without_loop(agent, SimpleNamespace(), "")

    assert "other bots" in turn(True)["final_response"]
    assert turn(False) is None  # a human on the same route enters the loop
    assert turn(True, provider="openrouter") is None  # a bot on an HTTP provider is unaffected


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
