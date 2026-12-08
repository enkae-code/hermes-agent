"""Bot turns use a distinct, capability-free gateway agent configuration."""

from types import SimpleNamespace
import threading

from gateway.run_agent_cache import GatewayAgentCacheMixin
from gateway.session_execution import GatewaySessionAgentMixin
from gateway.session import SessionSource


def test_bot_and_human_turn_build_distinct_agents(monkeypatch):
    from gateway import session_execution

    built = []
    evicted = []

    def construct(**kwargs):
        agent = SimpleNamespace(**kwargs)
        built.append(agent)
        return agent

    monkeypatch.setattr(session_execution, "api_runtime_locked", lambda: None)
    monkeypatch.setattr("gateway.run._checkpoint_agent_kwargs", lambda config: {})
    monkeypatch.setattr("gateway.session_policy.policy_for_source", lambda runner, source: None)
    monkeypatch.setattr("gateway.session_worker_construct.session_prefill", lambda *args: [])

    class Runner:
        _agent_cache = {}
        _agent_cache_lock = threading.Lock()
        _prefill_messages = []

        def _skip_context_files(self, platform_key):
            return False

        def _agent_config_signature(self, *args, **kwargs):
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

        def _spawn_release_thread(self, fn, args, name, **kwargs):
            evicted.extend(args)

        def _release_evicted_agent_soft(self, agent):
            pass

    runner = Runner()
    agents = []
    for is_bot in (False, True, False):
        source = SessionSource(
            platform="webhook", chat_id="webhook:shared", user_id="user", is_bot=is_bot
        )
        ctx = SimpleNamespace(
            session_id="session-shared", session_key="key-shared", user_config={},
            enabled_toolsets=["web"], disabled_toolsets=[], _interrupt_depth=0,
            interim_assistant_messages_enabled=False, AIAgent=construct, source=source,
        )
        mixin = GatewaySessionAgentMixin()
        mixin._runner = runner
        mixin._ctx = ctx
        agent, _ = mixin._resolve_turn_agent({"model": "test", "runtime": {}}, "webhook", "prefill", 2, None, {})
        agents.append(agent)

    human, bot, human_again = agents
    # One key, alternating actors: each switch evicts and rebuilds, so no actor ever runs on the
    # other's agent (a bot turn costs the human a cold agent, never their capabilities).
    assert bot is not human and human_again is not bot
    assert evicted == [human, bot]
    assert human_again.enabled_toolsets == ["web"] and getattr(human_again, "bot_turn", False) is False
    assert human.enabled_toolsets == ["web"]
    assert bot.enabled_toolsets == []
    assert bot.bot_turn is True
    assert bot.prefill_messages == []
    assert bot.skip_context_files and bot.skip_memory
    # No SOUL reaches a bot (owner prompt text is dropped earlier, in _combined_ephemeral_prompt).
    assert bot.load_soul_identity is False and human.load_soul_identity is True
    assert GatewayAgentCacheMixin._agent_config_signature("m", {}, [], "", skip_context_files=True, bot_turn=False) != GatewayAgentCacheMixin._agent_config_signature("m", {}, [], "", skip_context_files=True, bot_turn=True)
