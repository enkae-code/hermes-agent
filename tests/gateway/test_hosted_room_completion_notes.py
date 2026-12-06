"""Native room members retain background results for their next room turn."""
import asyncio
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from gateway import hosted_rooms
from gateway.hosted_room_context import post_completion_wake, post_scheduled_message, set_room_context
from gateway.platforms.event import MessageEvent
from gateway.session_authority import SessionAuthority
from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
from gateway.session_hosted_service import CanonicalHostedRoomService
from persistence.gateway.hosted_rooms import EventCursorConflictError
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.gateway.test_completion_admission import pending
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _target, _turns
from tests.gateway.test_unviewed_delegation_failure_turn import _batch, _notes
from tests.waiting import async_wait_until


@pytest_asyncio.fixture
async def room_member(tmp_path, monkeypatch):
    runner, authority, _, actor = await _local(tmp_path, monkeypatch)
    try:
        # As in the hosted RPC component tests, supply the room service's allow decision.
        rpc = HostedRoomAuthorityRPC(
            authority, asyncio.get_running_loop(), room_id='room', member_id='member',
            profile='default', principal=actor, authorize=lambda *_: True,
        )
        created = await asyncio.to_thread(rpc.create, profile='default', source='bot_room', title='Group: room')
        stored = session_row(authority.persistence, created['session_id'])
        assert stored is not None and stored['source'] == 'bot_room'
        yield runner, authority, rpc.ref, actor
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize('producer', ['delegation', 'process'])
async def test_room_member_completion_is_a_note_not_a_turn(room_member, producer):
    runner, authority, ref, _actor = room_member
    route = authority.sessions[ref.session_id].route
    target = _target(runner, authority, ref)
    marker = f'{producer}_room'
    seen = _turns(runner, authority, target, marker)
    if producer == 'delegation':
        event = dict(pending(route, marker), parent_session_id=target)
        accepted = await runner._deliver_async_delegation_group([event])
    else:
        event = _process_event(authority, ref, target, marker)
        accepted = await runner._deliver_completion_notification(f'[finished] RESULT_{marker}', event)
    assert accepted is True
    await authority._drain(ref)
    assert seen == [], 'a background result must not start a standalone room member turn'
    assert len(_notes(authority, target, marker)) == 1
    admission, = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
    assert admission.outcome == 'completed'


@pytest.mark.asyncio
async def test_watched_room_member_watch_match_still_runs_its_turn(room_member):
    runner, authority, ref, actor = room_member
    target = _target(runner, authority, ref)
    live = authority.sessions[ref.session_id]
    live.subscribers['watching'] = actor
    event = MessageEvent(text='[watch] RESULT_watch_match', source=live.source, internal=True, metadata={
        'gateway_session_key': live.route, 'gateway_session_id': target})
    seen = _turns(runner, authority, target)
    await authority.admit_automation(runner._adapter_for_source(live.source), event, '["watch_match","proc_watch","evt-1"]')
    await authority._drain(ref)
    assert seen == [(event.text, 0)]
    assert _notes(authority, target, 'RESULT_watch_match') == []


@pytest_asyncio.fixture
async def lead_room(tmp_path, monkeypatch):
    schedule = SessionAuthority._schedule
    runner, authority, _, _ = await _local(tmp_path, monkeypatch, profile_id=str(tmp_path.resolve()))
    service = CanonicalHostedRoomService(authority, asyncio.get_running_loop())
    monkeypatch.setattr(authority, 'hosted_room_service', service, raising=False)
    # The launch profile is seated by name, but its authority is keyed by its absolute home.
    monkeypatch.setattr(service, 'profile_homes', lambda: {'default': Path(authority.profile_id), 'other': tmp_path / 'other'})
    monkeypatch.setattr(authority, '_schedule', schedule.__get__(authority))
    # Room handles trigger @-reference preparation; don't resolve a live model for its context budget.
    monkeypatch.setattr(runner, '_inbound_model_context_length', AsyncMock(return_value=32_768))
    try:
        service.create_room(room_id='room', name='Room', owner='test-owner', members=[
            {'member_id': 'lead', 'profile': 'default', 'handle': 'lead'},
            {'member_id': 'other', 'profile': 'other', 'handle': 'other'},
        ])
        set_room_context(service.store, placement='profile', room_id='room', event_id='ctx',
                         purpose='', notes='', routing='lead', lead_member_id='lead')
        service.start()
        yield runner, authority, service
    finally:
        try:
            assert await asyncio.to_thread(service.stop, timeout=5)
        finally:
            close_stores_under(tmp_path)


def _wakes(service):
    return [e for e in service._events('room') if e['kind'] == 'message.user' and e['actor']['id'] == 'cron:background-completion']


async def _settle_round(service, text):
    service.send(room_id='room', event_id='ask', payload={'text': text, 'thread_id': 'thread'})
    await async_wait_until(lambda: any(e['kind'] == 'room.activity' and e['payload']['status'] == 'settled'
                                       for e in service._events('room')),
                           timeout=8, what='hosted room discussion to settle')
    return tuple(service._events('room'))


def _agent_result(text, history, session_id):
    return {'final_response': text, 'messages': [], 'api_calls': 1, 'tools': [],
            'history_offset': len(history), 'session_id': session_id, 'agent_persisted': False}


@pytest.mark.asyncio
async def test_late_completion_wakes_a_settled_room_once(lead_room, monkeypatch):
    runner, authority, service = lead_room
    prompts = []

    async def model(message, history, session_id, **_kwargs):
        prompts.append(message)
        return _agent_result('I started the check.', history, session_id)

    monkeypatch.setattr(runner, '_run_agent', model)
    events = await _settle_round(service, '@lead Start the check.')
    prompt, = prompts
    assert any(e['kind'] == 'message.member' for e in events)
    room_tasks = service.store.hosted_room_driver.list_tasks
    tasks = room_tasks(placement=service.placement, room_id='room')
    assert tasks
    rpc, = service.member_rpcs.values()
    target = _target(runner, authority, rpc.ref)
    marker = 'late_room_check'
    event = _process_event(authority, rpc.ref, target, marker)
    live = authority.sessions[rpc.ref.session_id]
    assert Path(authority.profile_id).is_absolute() and live.source.profile is None
    for _ in range(2):  # Offer the same identity again only after its first wake discussion settled.
        assert await runner._deliver_completion_notification(f'[finished] RESULT_{marker}', dict(event)) is True
        await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=rpc.ref.session_id)
                               and sum(e['kind'] == 'room.activity' and e['payload']['status'] == 'settled'
                                       for e in service._events('room')) == 2, timeout=8, what='settled wake')
    assert len(_notes(authority, target, marker)) == 1
    completion, = (a for a in authority.persistence.admissions.list(session_id=rpc.ref.session_id, pending_only=False)
                   if a.principal_id.startswith('automation:'))
    assert completion.outcome == 'completed'
    wake, = _wakes(service)
    assert '@lead' in wake['payload']['text'] and len(prompts) == 2
    assert 'a background job you started has finished' in prompts[1]
    assert ('- Results of background jobs and delegations you start reach you here, either through an automated wake post '
            'or on your next room turn. If your reply depends on one, say it is pending.') in prompt.splitlines()


@pytest.mark.asyncio
@pytest.mark.parametrize('append_failures', [0, 2])
async def test_reply_executed_before_note_does_not_cover_it(lead_room, monkeypatch, append_failures):
    runner, authority, service = lead_room
    marker = 'busy_member_result'
    seen = []
    attempts = []
    append = hosted_rooms.append_event

    def append_after_recovery(store, **kwargs):
        if kwargs['actor'].get('id') == 'cron:background-completion':
            attempts.append(kwargs['event_id'])
            if len(attempts) <= append_failures:
                raise OSError('temporary write failure')
        return append(store, **kwargs)

    monkeypatch.setattr(hosted_rooms, 'append_event', append_after_recovery)

    async def model(message, history, session_id, **_kwargs):
        seen.append(any(marker in str(m.get('content')) for m in history))
        if len(seen) == 1:
            rpc, = service.member_rpcs.values()
            event = _process_event(authority, rpc.ref, _target(runner, authority, rpc.ref), marker)
            assert await runner._deliver_completion_notification(f'[finished] RESULT_{marker}', event)
        return _agent_result('Finished.' if seen[-1] else 'Started.', history, session_id)

    monkeypatch.setattr(runner, '_run_agent', model)
    # The first turn will publish after the note, but could not have read it.
    with monkeypatch.context() as hold:
        hold.setattr(service, '_publish_terminal_tasks', lambda room: False)
        service.send(room_id='room', event_id='ask', payload={'text': '@lead Start.', 'thread_id': 'thread'})
        await async_wait_until(lambda: seen and not authority.persistence.admissions.list(
            session_id=next(iter(service.member_rpcs.values())).ref.session_id), timeout=8, what='note settlement')
    service.wakeup()
    await async_wait_until(lambda: any(e['kind'] == 'message.member' and e['payload']['text'] == 'Finished.'
                                       for e in service._events('room')), timeout=8, what='reply that saw the note')
    assert seen == [False, True]
    wake, = _wakes(service)
    assert attempts == [wake['event_id']] * (append_failures + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize('deferred', [False, True], ids=['queued-note', 'deferred-wake'])
async def test_stop_retires_completion_wake(lead_room, monkeypatch, deferred):
    runner, authority, service = lead_room
    queued, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def model(message, history, session_id, **_kwargs):
        calls.append(message)
        if len(calls) == 1:
            rpc, = service.member_rpcs.values()
            event = _process_event(authority, rpc.ref, _target(runner, authority, rpc.ref), 'stopped_job')
            assert await runner._deliver_completion_notification('[finished] RESULT_stopped_job', event)
            queued.set()
            await release.wait()
        return _agent_result('Started.', history, session_id)

    monkeypatch.setattr(runner, '_run_agent', model)
    with monkeypatch.context() as hold:
        if deferred:
            hold.setattr(service, '_publish_terminal_tasks', lambda room: False)
        service.send(room_id='room', event_id='ask', payload={'text': '@lead Start.', 'thread_id': 'thread'})
        try:
            await asyncio.wait_for(queued.wait(), timeout=8)
            rpc, = service.member_rpcs.values()
            if deferred:
                release.set()
                await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=rpc.ref.session_id),
                                       timeout=8, what='note settled before Stop')
            await asyncio.to_thread(service.stop_room, 'room', cancel_id='user-stop')
        finally:
            release.set()
    binding, = service.bindings()
    await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=rpc.ref.session_id),
                           timeout=8, what='seat admissions settled')
    await asyncio.to_thread(service.prepare_room, binding)
    assert len(_notes(authority, _target(runner, authority, rpc.ref), 'stopped_job')) == 1
    assert not _wakes(service)
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['transient', 'moved-cursor', 'unavailable', 'persistent', 'stale-cursor'])
async def test_wake_append_retries_once_without_a_new_admission(lead_room, monkeypatch, caplog, fault):
    runner, authority, service = lead_room
    async def model(message, history, session_id, **_kwargs):
        return _agent_result('Started the check.', history, session_id)
    monkeypatch.setattr(runner, '_run_agent', model)
    await _settle_round(service, '@lead Start the check.')
    rpc, = service.member_rpcs.values()
    target = _target(runner, authority, rpc.ref)
    event = _process_event(authority, rpc.ref, target, 'wake_retry')
    async def completion_model(message, history, session_id, **_kwargs):
        return _agent_result('Done.', history, session_id)
    monkeypatch.setattr(runner, '_run_agent', completion_model)
    append = hosted_rooms.append_event
    attempts = []

    binding, = service.bindings()
    drive_prepare = fault in {'unavailable', 'persistent', 'stale-cursor'}
    if drive_prepare:
        assert await asyncio.to_thread(service.stop, timeout=5)  # drive prepare retries explicitly

    def transient(store, **kwargs):
        if kwargs['actor'].get('id') == 'cron:background-completion':
            attempts.append((kwargs['event_id'], kwargs['expected_latest_seq']))
            if drive_prepare or (fault == 'transient' and len(attempts) == 1):
                raise OSError(kwargs['payload']['text'])
            if fault == 'moved-cursor' and len(attempts) == 1:
                set_room_context(store, placement='profile', room_id='room', event_id='concurrent-edit', purpose='', notes='updated')
        return append(store, **kwargs)

    monkeypatch.setattr(hosted_rooms, 'append_event', transient)
    assert await runner._deliver_completion_notification('[finished] RESULT_wake_retry', event) is True
    await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=rpc.ref.session_id),
                           timeout=8, what='durable note settlement')
    assert len(_notes(authority, target, 'wake_retry')) == 1
    first, second = attempts
    assert first[0] == second[0]
    if fault == 'moved-cursor':
        assert second[1] > first[1]
    if drive_prepare:
        assert not _wakes(service)
        if fault == 'stale-cursor':
            for i in range(hosted_rooms.MAX_LOG_LIMIT + 1):
                set_room_context(service.store, placement=service.placement, room_id='room', event_id=f'edit-{i}',
                                 purpose='', notes=str(i))
        if fault == 'persistent':
            for _ in range(5):
                await asyncio.to_thread(service.prepare_room, binding)
            assert len(attempts) == 12  # initial pair plus two appends per failed prepare
            warnings = [r for r in caplog.records if r.name == 'gateway.session_hosted_service' and r.levelname == 'WARNING']
            warning, = warnings
            assert warning.exc_info and warning.exc_info[2] is not None
            assert 'room_id=room' in warning.getMessage() and 'OSError' in caplog.text
            assert '@lead a background job you started has finished' not in caplog.text
        monkeypatch.setattr(hosted_rooms, 'append_event', append)
        await asyncio.to_thread(service.prepare_room, binding)
        await asyncio.to_thread(service.prepare_room, binding)
        assert len(_wakes(service)) == (1 if fault == 'unavailable' else 0)
        assert len(_notes(authority, target, 'wake_retry')) == 1
        return
    await async_wait_until(lambda: any(e['kind'] == 'message.member' and e['payload']['text'] == 'Done.'
                                       for e in service._events('room')), timeout=8, what='retry publishes the room reply')
    assert len(_wakes(service)) == 1


@pytest.mark.asyncio
async def test_old_stop_does_not_cancel_wake_after_room_read_recovers(lead_room, monkeypatch):
    runner, authority, service = lead_room

    async def model(message, history, session_id, **_kwargs):
        return _agent_result('Started.', history, session_id)

    monkeypatch.setattr(runner, '_run_agent', model)
    service.stop_room('room', cancel_id='old-stop')
    assert any(e['kind'] == 'room.stop_requested' for e in service._events('room'))
    await _settle_round(service, '@lead Start the check.')  # new human message reopens the room
    assert await asyncio.to_thread(service.stop, timeout=5)  # drive prepare explicitly
    binding, = service.bindings()
    rpc, = service.member_rpcs.values()
    target = _target(runner, authority, rpc.ref)
    event = _process_event(authority, rpc.ref, target, 'read_retry')
    with monkeypatch.context() as outage:
        read = Mock(side_effect=OSError('temporary room read failure'))
        outage.setattr(service, '_room', read)
        assert await runner._deliver_completion_notification('[finished] RESULT_read_retry', event)
        await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=rpc.ref.session_id),
                               timeout=8, what='durable note settlement')
        assert read.call_count == 2
    assert len(_notes(authority, target, 'read_retry')) == 1
    assert not _wakes(service)
    await asyncio.to_thread(service.prepare_room, binding)
    assert len(_wakes(service)) == 1


@pytest.mark.asyncio
async def test_completion_wake_budget_reopens_after_human_message(lead_room, monkeypatch):
    _runner, _authority, service = lead_room
    store = service.store
    assert await asyncio.to_thread(service.stop, timeout=5)  # only the two competing writers advance the log

    def wake(key):
        return post_completion_wake(store, placement=service.placement, room_id='room', handle='lead', run_key=key)

    wake('first')
    wake('second')
    both_budgeted = Barrier(2, timeout=5)
    append = hosted_rooms.append_event

    def race(*args, **kwargs):
        both_budgeted.wait()
        return append(*args, **kwargs)

    with monkeypatch.context() as race_patch:
        race_patch.setattr(hosted_rooms, 'append_event', race)
        results = await asyncio.gather(*(asyncio.to_thread(wake, key) for key in ('third', 'fourth')), return_exceptions=True)
    assert sum(isinstance(result, EventCursorConflictError) for result in results) == 1
    assert wake('still-full') is None
    assert len(_wakes(service)) == 3
    service.send(room_id='room', event_id='human-reopens', payload={'text': 'Checking in', 'thread_id': 'human'})
    assert wake('cap-after-human') is not None
    assert len(_wakes(service)) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize('spent', [0, 3])
async def test_completion_wake_budget_when_human_predates_tail(lead_room, spent):
    _runner, _authority, service = lead_room
    assert await asyncio.to_thread(service.stop, timeout=5)
    service.send(room_id='room', event_id='ask', payload={'text': 'Checking in', 'thread_id': 'thread'})
    def wake(i):
        return post_completion_wake(service.store, placement=service.placement, room_id='room',
                                    handle='lead', run_key=str(i))
    for i in range(spent):
        assert wake(i) is not None
    for i in range(500):
        post_scheduled_message(service.store, placement=service.placement, room_id='room', job_id='ordinary',
                               job_name='Update', run_key=str(i), text='Update')
    for i in range(spent, 4):
        assert (wake(i) is not None) == (i < 3)


@pytest.mark.asyncio
async def test_interim_child_failure_is_only_a_note_until_the_batch_finishes(lead_room, monkeypatch):
    runner, authority, service = lead_room
    async def model(message, history, session_id, **_kwargs):
        return _agent_result('Acknowledged.', history, session_id)
    monkeypatch.setattr(runner, '_run_agent', model)
    await _settle_round(service, '@lead Start the check.')
    rpc, = service.member_rpcs.values()
    live = authority.sessions[rpc.ref.session_id]
    target = _target(runner, authority, rpc.ref)
    final = dict(_batch(live.route, 'batch_work', 'error'), parent_session_id=target)
    interim = dict(final, task_failure_notice=True, status='running')
    interim.pop('completed_at')
    assert await runner._deliver_async_delegation_group([interim])
    await async_wait_until(lambda: not authority.persistence.admissions.list(session_id=rpc.ref.session_id),
                           timeout=8, what='interim notice settlement')
    assert len(_notes(authority, target, 'batch_work')) == 1
    assert not _wakes(service)
    assert await runner._deliver_async_delegation_group([final])
    await async_wait_until(lambda: len(_wakes(service)) == 1,
                           timeout=8, what='final batch result wakes the room')


@pytest.mark.asyncio
async def test_ordinary_session_control_completion_still_resumes(tmp_path, monkeypatch):
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_end_delegations import _local as ordinary_local
    runner, authority, ref, actor = await ordinary_local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        live = authority.sessions[ref.session_id]
        live.subscribers['watching'] = actor
        event = _process_event(authority, ref, target, 'ordinary_control')
        assert await runner._deliver_completion_notification('[finished] RESULT_ordinary_control', event) is True
        seen = _turns(runner, authority, target, 'RESULT_ordinary_control')
        await authority._drain(ref)
        assert seen
        assert len(_notes(authority, target, 'RESULT_ordinary_control')) == 0
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_lead_posts_its_room_reply_after_delegation(lead_room, monkeypatch):
    runner, authority, service = lead_room
    answer = 'The delegated check passed.'
    marker = 'deleg_between_room_turns'
    calls = []

    async def model(message, history, session_id, **_kwargs):
        if '{"assign": ["handle"]}' in message:
            calls.append('routing')
            rpc, = service.member_rpcs.values()
            route = authority.sessions[rpc.ref.session_id].route
            producer_event = dict(pending(route, marker), parent_session_id=_target(runner, authority, rpc.ref))
            # Queue the result behind routing, before publication can schedule the member reply.
            assert await runner._deliver_async_delegation_group([producer_event]) is True
            text = '{"assign": ["lead"]}'
        elif marker in message:
            calls.append('automation')
            text = answer
        else:
            calls.append('reply')
            # Use the real model input. Reproduce the incident's pass if an earlier turn already answered.
            saw_result = any(marker in str(m.get('content')) for m in history if m['role'] == 'user')
            already_answered = any(m.get('content') == answer for m in history if m['role'] == 'assistant')
            text = answer if saw_result and not already_answered else '(pass)'
        return _agent_result(text, history, session_id)

    monkeypatch.setattr(runner, '_run_agent', model)
    await _settle_round(service, 'Did the check pass?')
    binding, = service.bindings()
    await asyncio.to_thread(service.prepare_room, binding)  # include the idle pass after publication
    events = service._events('room')
    replies = [e for e in events if e['kind'] == 'message.member']
    assert [e['payload']['text'] for e in replies] == [answer], (calls, events)
    assert not _wakes(service)
    assert calls == ['routing', 'reply']
    reply, = replies
    assert reply['payload']['member_id'] == 'lead'
    assert any(e['kind'] == 'turn.settled'
               and e['payload']['task_id'] == reply['payload']['task_id']
               and e['payload']['message_event_id'] == reply['event_id'] for e in events)
