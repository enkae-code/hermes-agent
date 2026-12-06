"""Hosted member completions stay notes; ordinary local parents still resume."""

import pytest

from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import (
    _DELEGATION,
    _admissions,
    _deliver,
    _local,
    _notes,
)


@pytest.mark.asyncio
async def test_hosted_completion_between_room_tasks_is_not_an_automation_turn(tmp_path, monkeypatch):
    """The narrow seam: an authorized hosted policy makes producer output a note, not model input."""
    from types import SimpleNamespace

    from gateway import session_policy

    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        # The policy is the server-restored launch policy for this exact session; the producer still
        # enters through the real automation admission path. This stands in for the native room's
        # bot_room policy while keeping this test at note_if_unviewed's narrow decision seam.
        monkeypatch.setattr(session_policy, 'policy_for_source', lambda _runner, _source:
                            SimpleNamespace(source='bot_room', platform='bot_room'))
        calls = []

        async def automation_turn(event):
            calls.append(event.text)
            return 'AUTOMATION_ANSWER_MUST_NOT_BECOME_ROOM_REPLY'

        runner._handle_message = automation_turn
        target = await _deliver(runner, authority, ref, _DELEGATION)
        await authority._drain(ref)

        assert calls == [], 'the completion must not run an autonomous hosted-member turn'
        assert len(_notes(authority, target)) == 1
        assert [row['outcome'] for row in _admissions(authority, ref)] == ['completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_idle_hosted_completion_is_idempotent_and_ordinary_parent_still_resumes(tmp_path, monkeypatch):
    """No hosted room task is opened by a result; ordinary CLI resume semantics are unchanged."""
    from types import SimpleNamespace

    from gateway import session_policy

    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        monkeypatch.setattr(session_policy, 'policy_for_source', lambda _runner, _source:
                            SimpleNamespace(source='bot_room', platform='bot_room'))
        calls = []

        async def automation_turn(event):
            calls.append(event.text)
            return 'ordinary resumed turn'

        runner._handle_message = automation_turn
        target = await _deliver(runner, authority, ref, _DELEGATION)
        await authority._drain(ref)
        assert calls == []
        assert len(_notes(authority, target)) == 1
        assert len(_admissions(authority, ref)) == 1

        # A normal local session receives the same producer result and keeps its existing resume path.
        monkeypatch.setattr(session_policy, 'policy_for_source', lambda _runner, _source:
                            SimpleNamespace(source='cli', platform='local'))
        target = await _deliver(runner, authority, ref, ('async_delegation', 'ordinary', ''))
        await authority._drain(ref)
        assert calls == ['[finished] RESULT_ordinary']
        assert not any('RESULT_ordinary' in str(row.get('content')) for row in _notes(authority, target))
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
