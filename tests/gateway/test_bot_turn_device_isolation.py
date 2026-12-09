"""A bot turn never inherits the session's user device: no device cache key, no device build scope."""

from contextlib import contextmanager
from types import SimpleNamespace
import threading

import pytest

from gateway import session_execution
from gateway.run_agent_cache import GatewayAgentCacheMixin
from gateway.session import SessionSource
from gateway.session_execution import GatewaySessionAgentMixin


@pytest.mark.parametrize("is_bot", [False, True])
def test_device_reaches_only_the_human_turn(monkeypatch, is_bot):
    seen = {}

    @contextmanager
    def scope(device):
        seen["device"] = device
        yield

    monkeypatch.setattr(session_execution, "api_runtime_locked", lambda: None)
    monkeypatch.setattr(session_execution, "turn_device", lambda turn: {"id": "laptop"})
    monkeypatch.setattr(session_execution, "device_fingerprint", lambda d: "fp-laptop")
    monkeypatch.setattr(session_execution, "user_device_build_scope", scope)
    monkeypatch.setattr("gateway.run._checkpoint_agent_kwargs", lambda config: {})
    monkeypatch.setattr("gateway.session_policy.policy_for_source", lambda runner, source: None)
    keys = []

    class Runner:
        _agent_cache = {}
        _agent_cache_lock = threading.Lock()
        _prefill_messages = [{"role": "user", "content": "human prefill"}]

        def _skip_context_files(self, platform_key):
            return False

        def _agent_config_signature(self, *args, **kwargs):
            keys.append(kwargs["cache_keys"])
            return GatewayAgentCacheMixin._agent_config_signature(*args, **kwargs)

        def _extract_cache_busting_config(self, config):
            return {}

        def _apply_fallback_chain_to_agent(self, agent, fallback):
            pass

        def _refresh_fallback_model(self):
            return None

        def _enforce_agent_cache_cap(self):
            pass

        def _idle_compact_after_for_source(self, source, user_config):
            return 0

    source = SessionSource(platform="webhook", chat_id="c", user_id="u", is_bot=is_bot)
    ctx = SimpleNamespace(
        session_id="s", session_key="k", user_config={}, enabled_toolsets=["web"], disabled_toolsets=[],
        _interrupt_depth=0, interim_assistant_messages_enabled=False, AIAgent=lambda **kw: SimpleNamespace(**kw),
        source=source,
    )
    mixin = GatewaySessionAgentMixin()
    mixin._runner, mixin._ctx = Runner(), ctx
    agent, _ = mixin._resolve_turn_agent({"model": "m", "runtime": {}}, "webhook", "", 2, None, {})

    assert (seen["device"] is None) is is_bot
    assert ("user_device.fingerprint" in keys[0]) is (not is_bot)
    assert bool(agent.enabled_toolsets) is (not is_bot)
    assert bool(agent.prefill_messages) is (not is_bot)
