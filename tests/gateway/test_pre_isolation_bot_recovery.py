"""Upgrade: a bot turn queued by a process that still gave bots the route they shared with humans.

The current process keys bots apart, so that row can neither bind nor replay. Startup recovery must
cancel it and recover the human session (mixed), and still cancel it when it is the session's only
native work (bot-only). Real runner, real admissions storage, the production binding selector and
route preflight; only the old process's key function is simulated.
"""
import dataclasses

import pytest


async def _old_process_then_recover(tmp_path, monkeypatch, *, with_human, pre_isolation=True, adapter_up=True, routing_change=False):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback, register_transport_home
    from hermes_constants import get_hermes_home
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42,7')
    monkeypatch.setenv('TELEGRAM_ALLOW_BOTS', 'all')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setattr('hermes_state.DEFAULT_DB_PATH', tmp_path / 'state.db')
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions',
                                         group_sessions_per_user=False))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.TELEGRAM)

    async def send(chat_id, content, **kwargs):
        return SendResult(success=True, message_id='sent')

    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    store = runner.session_store
    current_key = store._generate_session_key
    # The old process: a bot got the same key as a human in the same place.
    if pre_isolation:
        monkeypatch.setattr(store, '_generate_session_key',
                            lambda source: current_key(dataclasses.replace(source, is_bot=False)))
    human = adapter.build_source(chat_id='-100', chat_type='group', user_id='42')
    bot = adapter.build_source(chat_id='-100', chat_type='group', user_id='7')
    bot.is_bot = True  # set in place: build_source's transport link is not a dataclass field
    first = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='old')
    first._schedule = lambda ref: None
    first.register(human if with_human else bot)
    (sid,) = first.sessions
    if with_human:
        with native_callback(runner, ev := MessageEvent(text='human, queued', source=human, message_id='h1'),
                             get_hermes_home()):
            await first.admit_native(ev)
    with native_callback(runner, ev := MessageEvent(text='bot, queued', source=bot, message_id='b1'),
                         get_hermes_home()):
        await first.admit_native(ev)
    shared = current_key(dataclasses.replace(bot, is_bot=False))
    assert current_key(bot) != shared  # the precondition: this build keys bots apart
    # The upgraded process; a routing change re-keys every actor (e.g. a thread or namespace policy).
    monkeypatch.setattr(store, '_generate_session_key',
                        (lambda source: 'moved:' + current_key(source)) if routing_change else current_key)

    if not adapter_up:
        runner.adapters = {}  # the platform has not reconnected yet at recovery
    recovered = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='new')
    scheduled = []
    recovered._schedule = lambda ref: scheduled.append(ref.session_id)
    outcome = await recover_profile_native_sessions(runner, recovered)
    rows = {row.request_id: row for row in recovered.persistence.admissions.list(session_id=sid, pending_only=False)}
    return runner, outcome, scheduled, rows, sid


@pytest.mark.asyncio
async def test_a_queued_pre_upgrade_bot_row_is_cancelled_and_the_human_session_recovers(tmp_path, monkeypatch):
    runner, outcome, scheduled, rows, sid = await _old_process_then_recover(tmp_path, monkeypatch, with_human=True)
    try:
        assert outcome == {sid: 'ready'}, outcome
        assert scheduled == [sid]
        bot_row = next(row for row in rows.values() if row.payload['text'] == 'bot, queued')
        human_row = next(row for row in rows.values() if row.payload['text'] == 'human, queued')
        assert (bot_row.status, bot_row.outcome) == ('terminal', 'cancelled')
        assert human_row.status == 'queued'
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_bot_only_pre_upgrade_queue_is_still_cancelled(tmp_path, monkeypatch):
    runner, outcome, scheduled, rows, _sid = await _old_process_then_recover(tmp_path, monkeypatch, with_human=False)
    try:
        (bot_row,) = rows.values()
        assert (bot_row.status, bot_row.outcome) == ('terminal', 'cancelled'), outcome
        assert scheduled == []
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("pre_isolation", [False, True])
async def test_a_bot_row_whose_adapter_is_not_up_yet_stays_queued_for_the_next_recovery(tmp_path, monkeypatch, pre_isolation):
    runner, outcome, scheduled, rows, sid = await _old_process_then_recover(
        tmp_path, monkeypatch, with_human=False, pre_isolation=pre_isolation, adapter_up=False)
    try:
        (bot_row,) = rows.values()
        assert bot_row.status == 'queued', outcome  # as on base: refused now, retried at reconnect
        assert outcome[sid] != 'ready' and scheduled == []
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_current_bot_row_survives_a_routing_change_instead_of_being_cancelled(tmp_path, monkeypatch):
    runner, outcome, scheduled, rows, _sid = await _old_process_then_recover(
        tmp_path, monkeypatch, with_human=False, pre_isolation=False, routing_change=True)
    try:
        (bot_row,) = rows.values()
        assert bot_row.status == 'queued', outcome  # as on base: the route check refuses, the row is kept
        assert scheduled == []
    finally:
        runner.session_store.close_all_db_handles()
