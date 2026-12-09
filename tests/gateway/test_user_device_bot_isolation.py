"""User-device routes are available only to human turns."""

from types import SimpleNamespace

import pytest

from gateway import session_authorities, session_persistence, user_device_bridge
from gateway.run_turn_runner import TurnRunner
from gateway.session import Platform, SessionSource
from tools.user_device.binding import route_for_task


@pytest.mark.parametrize("is_bot", [False, True])
def test_user_device_route_is_human_only(monkeypatch, is_bot):
    task_id = "device-isolation-task"
    owner_id = "device-isolation-session"
    authority = SimpleNamespace(
        profile_id="device-isolation-profile",
        sessions={owner_id: object()},
        logical_owner=lambda _: owner_id,
    )
    store = SimpleNamespace(sessions={owner_id: SimpleNamespace(runtime_generation=1)})
    monkeypatch.setattr(session_authorities, "active_authority", lambda _: authority)
    monkeypatch.setattr(session_persistence, "authority_persistence", lambda _: store)
    transport = SimpleNamespace(
        user_device={"device_id": "fixture-device", "mode": "always"}
    )
    token = None
    try:
        user_device_bridge.note_connection(authority, owner_id, transport)
        source = SessionSource(platform=Platform.WEBHOOK, chat_id="fixture", is_bot=is_bot)
        turn = TurnRunner(object(), SimpleNamespace(source=source, session_id=task_id))
        token = user_device_bridge.bind_turn(turn)
        expected = None if is_bot else transport.user_device
        assert user_device_bridge.turn_device(turn) == expected
        assert (route_for_task(task_id) is None) is is_bot
    finally:
        user_device_bridge.release_turn(token)
        user_device_bridge.release_session_devices(authority, [owner_id])
