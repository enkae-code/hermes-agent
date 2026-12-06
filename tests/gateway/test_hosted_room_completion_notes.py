"""A background result in a native room member's session is a note, never its own turn.

The standalone turn's answer is not a room reply, so the room's queued reply turn then said "(pass)"
and the answer never reached the room. Ordinary chats keep resuming (test_unviewed_completion_resumes_parent).
"""

from dataclasses import replace

import pytest

from persistence_assembly import close_stores_under
from tests.gateway.test_completion_admission import pending
from tests.gateway.test_session_end_delegations import _admissions, _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _target, _turns
from tests.gateway.test_unviewed_delegation_failure_turn import _notes


def _as_room_member(runner, authority, ref):
    """Give the session the launch policy `session_hosted_rpc._create` freezes for a room member."""
    live = authority.sessions[ref.session_id]
    adapter = runner._adapter_for_source(live.source)
    policy = adapter.policies[live.source.chat_id]
    adapter.policies[live.source.chat_id] = replace(policy, source='bot_room', platform='bot_room')


@pytest.mark.asyncio
async def test_room_member_delegation_result_is_a_note_not_a_turn(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        _as_room_member(runner, authority, ref)
        route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
        evt = dict(pending(route, 'deleg_room'), parent_session_id=target)
        assert await runner._deliver_async_delegation_group([evt]) is True
        seen = _turns(runner, authority, target, 'deleg_room')
        await authority._drain(ref)
        assert seen == [], 'a room member must not answer a background result outside a room turn'
        assert len(_notes(authority, target, 'deleg_room')) == 1
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_room_member_process_result_is_a_note_not_a_turn(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        _as_room_member(runner, authority, ref)
        target = _target(runner, authority, ref)
        evt = _process_event(authority, ref, target, 'proc_room')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_room', evt) is True
        seen = _turns(runner, authority, target, 'proc_room')
        await authority._drain(ref)
        assert seen == []
        assert len(_notes(authority, target, 'proc_room')) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
