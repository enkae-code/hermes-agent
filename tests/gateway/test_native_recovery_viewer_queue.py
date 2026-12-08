"""Native restart recovery accepts viewer work actually admitted by the authority."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef, Submission
from gateway.config import Platform
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _runner():
    return SimpleNamespace(_draining=False, session_store=SimpleNamespace())


def _source():
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="chat",
        user_id="native-user",
        profile="default",
    )


def _native_row(db, epoch, sid, route):
    admitted, _created = db.admissions.admit(
        epoch=epoch,
        principal_id="messaging:native",
        session_id=sid,
        request_id="native",
        payload={"native_text_v1": {"source": {}, "route": route}},
    )
    started = db.admissions.claim(epoch=epoch, session_id=sid)
    db.admissions.settle(
        epoch=epoch,
        admission_id=admitted.admission_id,
        generation=started.generation,
        outcome="completed",
    )


@pytest.mark.asyncio
async def test_submit_persists_viewer_provenance_and_restart_accepts_it(monkeypatch, tmp_path):
    sid = "native-session"
    route = "telegram:default:chat"
    source = _source()
    db = storage_handle(tmp_path)
    try:
        seed_session(db, sid, "telegram")
        epoch = db.runtime.begin_epoch(instance_id="first")
        _native_row(db, epoch, sid, route)

        authority = SessionAuthority(
            _runner(), profile_id="default", instance_id="first", epoch=epoch,
            persistence=storage_handle(tmp_path))
        authority.sessions[sid] = LiveSession(source, route)
        authority._publish_pending = lambda ref: None
        authority._schedule = lambda ref: None

        actor = SessionActor(
            "authenticated-viewer", "default", frozenset({"session:submit"}), "viewer")
        await authority.submit(
            actor,
            Submission(
                request_id="viewer",
                ref=SessionRef("default", sid),
                payload={"text": "viewer follow-up"},
                intent="queue",
            ),
        )

        rows = db.admissions.list(session_id=sid, pending_only=False)
        viewer = next(row for row in rows if row.request_id == "viewer")
        assert viewer.payload["local_operator_v1"] == {
            "profile_id": "default",
            "session_id": sid,
            "principal_id": "authenticated-viewer",
        }

        async def check_native_route(runner, payload, target, available_source, adapter):
            return source, route

        monkeypatch.setattr(
            "gateway.session_envelope.check_native_route", check_native_route)

        recovered = SessionAuthority(
            _runner(), profile_id="default", instance_id="restart", epoch=epoch,
            persistence=storage_handle(tmp_path))
        scheduled = []
        recovered._schedule = lambda ref: scheduled.append(ref.session_id)

        result = await recovered.recover_native_sessions([(sid, source, object())])

        assert result == {sid: "ready"}
        assert recovered.sessions[sid].source is source
        assert recovered.sessions[sid].route == route
        assert scheduled == [sid]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_a_bot_row_queued_on_its_pre_upgrade_shared_route_is_refused_and_the_session_recovers(
        monkeypatch, tmp_path):
    from gateway.session_authority import AuthorityRefusal
    sid, shared, bot_route = "native-session", "discord:default:chan", "discord:default:chan:bot:b1"
    human = _source()
    bot = SessionSource(platform=Platform.TELEGRAM, chat_id="chat", user_id="b1", profile="default", is_bot=True)
    db = storage_handle(tmp_path)
    try:
        seed_session(db, sid, "telegram")
        epoch = db.runtime.begin_epoch(instance_id="first")
        _native_row(db, epoch, sid, shared)
        queued, _ = db.admissions.admit(
            epoch=epoch, principal_id="messaging:native", session_id=sid, request_id="bot",
            payload={"native_text_v1": {"source": {**bot.to_dict(), "is_bot": True}, "route": shared}})
        keys = lambda source: bot_route if source.is_bot else shared
        runner = SimpleNamespace(_draining=False, session_store=SimpleNamespace(_generate_session_key=keys))

        async def check_native_route(runner, payload, target, available_source, adapter):
            if payload["native_text_v1"]["source"].get("is_bot"):
                raise AuthorityRefusal("admission_conflict")  # the real check: recomputed key != stored route
            return human, shared

        monkeypatch.setattr("gateway.session_envelope.check_native_route", check_native_route)
        recovered = SessionAuthority(runner, profile_id="default", instance_id="restart", epoch=epoch,
                                     persistence=storage_handle(tmp_path))
        scheduled = []
        recovered._schedule = lambda ref: scheduled.append(ref.session_id)

        assert await recovered.recover_native_sessions([(sid, human, object())]) == {sid: "ready"}
        assert set(scheduled) == {sid}  # _schedule is idempotent: one drain task per session
        row = db.admissions.get(admission_id=queued.admission_id)
        assert (row.status, row.outcome) == ("terminal", "cancelled")
    finally:
        db.close()
