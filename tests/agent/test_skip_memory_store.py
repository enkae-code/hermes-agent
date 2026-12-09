"""Regression test for issue #65429.

An agent built with ``skip_memory=True`` AND ``enabled_toolsets=["memory"]``
used to get a memory tool wired to ``store=None`` (the built-in
``MemoryStore`` was skipped along with the external provider), so every
memory call failed silently and the main auto-capture path was dead.

The fix creates the built-in store whenever memory is enabled in config OR the
memory toolset is explicitly enabled, while the external-provider block stays
gated on ``skip_memory``.
"""


from run_agent import AIAgent
import pytest


class _FakeOpenAI:
    def __init__(self, **kw):
        self.api_key = kw.get("api_key", "test")
        self.base_url = kw.get("base_url", "http://test")

    def close(self):
        pass


def _make_agent(
    monkeypatch, enabled_toolsets=None, disabled_toolsets=None, skip_memory=True, **kwargs
):
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kw: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    agent_kwargs = dict(
        api_key="test-key", base_url="http://test", provider="openrouter",
        api_mode="chat_completions", max_iterations=1, quiet_mode=True,
        enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets, **kwargs,
    )
    if "skip_context_files" not in kwargs:
        agent_kwargs["skip_context_files"] = True
    if "skip_memory" not in kwargs:
        agent_kwargs["skip_memory"] = skip_memory
    return AIAgent(**agent_kwargs)








def test_skip_memory_memory_tool_handler_works_and_provider_skipped(
    monkeypatch, tmp_path
):
    """End-to-end behavioral check for #65429.

    The memory tool handler must actually WORK (not return the
    "Memory is not available" store=None error) on a skip_memory=True agent
    with the memory toolset enabled, while the external memory provider
    sync/prefetch stays skipped (no MemoryManager is created).
    """
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    agent = _make_agent(monkeypatch, enabled_toolsets=["memory"], skip_memory=True)

    # Provider sync/prefetch must remain skipped: skip_memory still gates the
    # external memory provider block.
    assert agent._memory_manager is None, (
        "skip_memory=True must still skip the external memory provider"
    )

    # Dispatch through the same entry point the tool executor uses
    # (agent/tool_executor.py wires store=agent._memory_store).
    from tools.memory_tool import memory_tool

    raw = memory_tool(
        action="add",
        target="memory",
        content="User prefers concise answers.",
        store=agent._memory_store,
    )
    result = json.loads(raw)
    assert result.get("success") is True, (
        f"memory tool handler must work with skip_memory=True + memory "
        f"toolset (#65429), got: {raw}"
    )
    assert "Memory is not available" not in raw

    # The write must actually persist to the profile-scoped memories dir.
    memory_md = tmp_path / "hm" / "memories" / "MEMORY.md"
    assert memory_md.exists()
    assert "User prefers concise answers." in memory_md.read_text()


def test_skip_memory_disabled_toolset_does_not_load_store(monkeypatch, tmp_path):
    """Cron shape: skip_memory=True, memory named in enabled AND disabled.

    #65429 must not load MEMORY.md just because the default cron toolset
    still lists memory while the denylist hides the tool.
    """
    home = tmp_path / "hm"
    monkeypatch.setenv("HERMES_HOME", str(home))
    mem_dir = home / "memories"
    mem_dir.mkdir(parents=True)
    secret = "cron-should-never-see-this-memory"
    (mem_dir / "MEMORY.md").write_text(secret + "\n")
    (mem_dir / "USER.md").write_text("cron-should-never-see-this-profile\n")

    agent = _make_agent(
        monkeypatch,
        enabled_toolsets=["memory", "file"],
        disabled_toolsets=["memory"],
        skip_memory=True,
    )
    assert agent._memory_store is None
    assert agent._memory_manager is None
    assert agent._memory_enabled is False
    assert agent._user_profile_enabled is False

    from agent.system_prompt import build_system_prompt_parts

    parts = build_system_prompt_parts(agent)
    blob = " ".join(str(v) for v in parts.values())
    assert secret not in blob
    assert "cron-should-never-see-this-profile" not in blob


def test_inbound_bot_cannot_load_store_even_with_an_explicit_memory_selection(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    (tmp_path / "hm").mkdir()
    (tmp_path / "hm" / "SOUL.md").write_text("profile-identity-marker\n")
    provider_resolutions = []
    monkeypatch.setattr(
        "agent.agent_init.resolve_memory_provider",
        lambda *args, **kwargs: provider_resolutions.append((args, kwargs)),
    )
    agent = _make_agent(
        monkeypatch, enabled_toolsets=["memory"], bot_turn=True, load_soul_identity=True,
        skip_context_files=False, skip_memory=False, prefill_messages=[{"role": "user", "content": "marker"}],
    )
    from agent.system_prompt import build_system_prompt_parts

    def prompt(a):
        return " ".join(str(v) for v in build_system_prompt_parts(a).values())
    assert agent._memory_store is None
    assert agent._memory_manager is None
    assert provider_resolutions == []
    assert agent.enabled_toolsets == []
    assert agent.skip_context_files is True
    assert agent.prefill_messages == []
    assert agent.load_soul_identity is False and "profile-identity-marker" not in prompt(agent)
    control = _make_agent(
        monkeypatch, enabled_toolsets=["memory"], skip_context_files=False, skip_memory=False,
        prefill_messages=[{"role": "user", "content": "marker"}], load_soul_identity=True,
    )
    assert "profile-identity-marker" in prompt(control)
    assert control.bot_turn is False
    assert control.skip_context_files is False
    assert control.prefill_messages == [{"role": "user", "content": "marker"}]


def test_bot_agent_never_selects_a_plugin_context_engine(monkeypatch):
    from types import SimpleNamespace
    from agent import agent_init

    class Selected(Exception):
        pass

    class BuiltIn(Exception):
        pass

    def select(cfg):
        raise Selected

    class BotAgent:  # the built-in path reads the agent's model settings; stop there
        bot_turn = True

        def __getattr__(self, name):
            raise BuiltIn(name)

    monkeypatch.setattr(agent_init, "_select_context_engine", select)
    cfg = {"context": {"engine": "x"}}
    with pytest.raises(BuiltIn):  # a bot goes straight to the built-in compressor, never selection
        agent_init._build_context_engine(BotAgent(), cfg, None, None, 0, None)
    with pytest.raises(Selected):  # a human still consults the configured plugin engine
        agent_init._build_context_engine(SimpleNamespace(bot_turn=False), cfg, None, None, 0, None)
