"""Warm prompt refresh never rebuilds or persists a bot turn's prompt."""

from types import SimpleNamespace

from agent import prompt_refresh


def test_warm_refresh_skips_bot_agents_but_not_humans(monkeypatch):
    rebuilt = []
    monkeypatch.setattr(prompt_refresh, "requested_epoch", lambda agent: 2)
    monkeypatch.setattr(prompt_refresh, "rebuild_for_refresh", lambda agent, *a: rebuilt.append(agent))
    bot = SimpleNamespace(bot_turn=True, _prompt_refresh_epoch=1, _cached_system_prompt="p")
    human = SimpleNamespace(bot_turn=False, _prompt_refresh_epoch=1, _cached_system_prompt="p")
    prompt_refresh.refresh_warm_prompt(bot, None, [{"role": "user", "content": "x"}])
    prompt_refresh.refresh_warm_prompt(human, None, [{"role": "user", "content": "x"}])
    assert rebuilt == [human]
