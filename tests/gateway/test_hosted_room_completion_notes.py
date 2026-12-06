"""Native room members retain background results for their next room turn."""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from gateway.hosted_room_context import set_room_context
from gateway.platforms.event import MessageEvent
from gateway.session_authority import SessionAuthority
from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
from gateway.session_hosted_service import CanonicalHostedRoomService
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.gateway.test_completion_admission import pending
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _target, _turns
from tests.gateway.test_unviewed_delegation_failure_turn import _notes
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
    runner, authority, _, _ = await _local(tmp_path, monkeypatch)
    service = CanonicalHostedRoomService(authority, asyncio.get_running_loop())
    monkeypatch.setattr(authority, 'hosted_room_service', service, raising=False)
    # The fixture has a symbolic default profile ID; no second gateway is needed for a lead self-assignment.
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
async def test_late_completion_does_not_restart_a_settled_room(lead_room, monkeypatch):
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
    admissions = authority.persistence.admissions
    before = admissions.list(session_id=rpc.ref.session_id, pending_only=False)
    for _ in range(2):  # The same producer identity is offered again after its first delivery settled.
        assert await runner._deliver_completion_notification(f'[finished] RESULT_{marker}', dict(event)) is True
        await asyncio.wait_for(asyncio.shield(live.task), timeout=8)
        assert prompts == [prompt], 'a late result must not start standalone inference'
        assert len(_notes(authority, target, marker)) == 1
        completion, = admissions.list(session_id=rpc.ref.session_id, pending_only=False)[len(before):]
        assert completion.outcome == 'completed'
        assert room_tasks(placement=service.placement, room_id='room') == tasks
        assert tuple(service._events('room')) == events  # Includes message.member.
    assert ('- Results of background jobs and delegations you start do not wake you here; they reach you on your next '
            'room turn. If your reply depends on one, say it is pending and ask to be called back.') in prompt.splitlines()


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
    events = await _settle_round(service, 'Did the check pass?')
    replies = [e for e in events if e['kind'] == 'message.member']
    assert [e['payload']['text'] for e in replies] == [answer], (calls, events)
    assert calls == ['routing', 'reply']
    reply, = replies
    assert reply['payload']['member_id'] == 'lead'
    assert any(e['kind'] == 'turn.settled'
               and e['payload']['task_id'] == reply['payload']['task_id']
               and e['payload']['message_event_id'] == reply['event_id'] for e in events)
