"""Native room members retain background results for their next room turn."""
import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from gateway.hosted_room_context import set_room_context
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
        yield runner, authority, rpc.ref
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize('producer', ['delegation', 'process'])
async def test_room_member_completion_is_a_note_not_a_turn(room_member, producer):
    runner, authority, ref = room_member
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
async def test_lead_posts_its_room_reply_after_delegation(tmp_path, monkeypatch):
    schedule = SessionAuthority._schedule
    runner, authority, _, _ = await _local(tmp_path, monkeypatch)
    service = CanonicalHostedRoomService(authority, asyncio.get_running_loop())
    monkeypatch.setattr(authority, 'hosted_room_service', service, raising=False)
    # The fixture has a symbolic default profile ID; no second gateway is needed for a lead self-assignment.
    monkeypatch.setattr(service, 'profile_homes', lambda: {'default': Path(authority.profile_id), 'other': tmp_path / 'other'})
    monkeypatch.setattr(authority, '_schedule', schedule.__get__(authority))
    answer = 'The delegated check passed.'
    marker = 'deleg_between_room_turns'
    calls = []

    async def handle(event):
        rpc, = service.member_rpcs.values()
        if '{"assign": ["handle"]}' in event.text:
            route = authority.sessions[rpc.ref.session_id].route
            producer_event = dict(pending(route, marker), parent_session_id=_target(runner, authority, rpc.ref))
            # Queue the result behind routing, before publication can schedule the member reply.
            assert await runner._deliver_async_delegation_group([producer_event]) is True
            return '{"assign": ["lead"]}'
        if event.internal:
            calls.append('automation')
            return answer
        calls.append('reply')
        notes = _notes(authority, _target(runner, authority, rpc.ref), marker)
        return answer if notes else '(pass)'

    monkeypatch.setattr(runner, '_handle_message', handle)
    try:
        service.create_room(room_id='room', name='Room', owner='test-owner', members=[
            {'member_id': 'lead', 'profile': 'default', 'handle': 'lead'},
            {'member_id': 'other', 'profile': 'other', 'handle': 'other'},
        ])
        set_room_context(service.store, placement='profile', room_id='room', event_id='ctx',
                         purpose='', notes='', routing='lead', lead_member_id='lead')
        service.start()
        service.send(room_id='room', event_id='ask', payload={'text': 'Did the check pass?', 'thread_id': 'thread'})
        await async_wait_until(lambda: any(e['kind'] == 'room.activity' for e in service._events('room')),
                               timeout=8, what='hosted room discussion to settle')
        events = service._events('room')
        replies = [e for e in events if e['kind'] == 'message.member']
        assert [e['payload']['text'] for e in replies] == [answer], events
        assert calls == ['reply']
        reply, = replies
        assert reply['payload']['member_id'] == 'lead'
        assert any(e['kind'] == 'turn.settled'
                   and e['payload']['task_id'] == reply['payload']['task_id']
                   and e['payload']['message_event_id'] == reply['event_id'] for e in events)
    finally:
        try:
            assert await asyncio.to_thread(service.stop, timeout=5)
        finally:
            close_stores_under(tmp_path)
