from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")

from persistence import SessionId
from persistence.core.errors import PersistenceError
from persistence.conversation.sessions import NewSession
from tests.contracts._scopes import MEDIA_ROOT


def _record(store, ids, **kwargs):
    origin_session_id = kwargs.get("origin_session_id", "sess-1")
    if store.sessions.get(SessionId(origin_session_id)) is None:
        store.sessions.create(NewSession(session_id=SessionId(origin_session_id), source="test"))
    return store.routing.record_outbound_send_receipts(
        platform=kwargs.get("platform", " Fluxer "), chat_id=kwargs.get("chat_id", " chat "),
        message_ids=ids, profile_name=kwargs.get("profile_name", "profile"),
        origin_session_id=kwargs.get("origin_session_id", "sess-1"),
        owner_subject=kwargs.get("owner_subject", "owner"), thread_id=kwargs.get("thread_id"),
    )


def test_record_lookup_normalizes_and_deduplicates(backend, scope_a):
    store = backend.open(scope_a)
    first = _record(store, [" msg-1 ", "msg-1", None, "msg-2"], thread_id=" 42 ")
    second = _record(store, ["msg-3"])
    assert [r.message_id for r in first] == ["msg-1", "msg-2"]
    assert first[0].platform == "fluxer" and first[0].thread_id == "42"
    assert second[0].thread_id is None
    assert store.routing.lookup_outbound_send_receipt(platform=" FLUXER ", chat_id="chat", message_id="msg-1", profile_name="profile") == first[0]
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="msg-1", profile_name="other") is None


def test_lookup_ignores_unknown_columns(backend, scope_a):
    store = backend.open(scope_a)
    receipt = _record(store, ["msg"])[0]
    store.holder()._execute_write(lambda conn: conn.execute("ALTER TABLE outbound_send_receipts ADD COLUMN extra_col TEXT"))
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="msg") == receipt


@pytest.mark.parametrize("kwargs,ids", [({"platform": " "}, ["x"]), ({"platform": None}, ["x"]), ({"chat_id": " "}, ["x"]), ({"profile_name": None}, ["x"]), ({"origin_session_id": None}, ["x"]), ({"owner_subject": ""}, ["x"]), ({}, []), ({}, [" "]), ({}, "msg-1")])
def test_invalid_record_inputs_write_nothing(backend, scope_a, kwargs, ids):
    store = backend.open(scope_a)
    with pytest.raises(ValueError):
        _record(store, ids, **kwargs)
    assert store.holder()._read_one("SELECT COUNT(*) AS n FROM outbound_send_receipts")["n"] == 0


def test_duplicate_primary_key_rolls_back_batch(backend, scope_a):
    store = backend.open(scope_a)
    original = _record(store, ["existing"])[0]
    with pytest.raises(PersistenceError):
        _record(store, ["new", "existing"], owner_subject="changed")
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="new") is None
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="existing") == original


def test_record_refuses_missing_or_retired_origin_without_orphan(backend, scope_a):
    store = backend.open(scope_a)
    with pytest.raises(PersistenceError) as missing:
        store.routing.record_outbound_send_receipts(
            platform="fluxer", chat_id="chat", message_ids=["missing"], profile_name="profile",
            origin_session_id="absent", owner_subject="owner")
    assert getattr(missing.value, "cause", None) == "session_row_missing"
    assert store.holder()._read_one("SELECT COUNT(*) AS n FROM outbound_send_receipts")["n"] == 0

    store.sessions.create(NewSession(session_id=SessionId("retired"), source="test"))
    store.sessions.delete(SessionId("retired"), media_root=MEDIA_ROOT)
    with pytest.raises(PersistenceError) as retired:
        store.routing.record_outbound_send_receipts(
            platform="fluxer", chat_id="chat", message_ids=["retired-msg"], profile_name="profile",
            origin_session_id="retired", owner_subject="owner")
    assert getattr(retired.value, "cause", None) == "session_row_missing"
    assert store.holder()._read_one("SELECT COUNT(*) AS n FROM outbound_send_receipts")["n"] == 0


def test_peer_row_repair_does_not_revive_receipt_owner(backend, scope_a):
    store = backend.open(scope_a)
    sid = SessionId("sess-1")
    _record(store, ["before"])
    store.sessions.delete(sid, media_root=MEDIA_ROOT)
    store.routing.record_session_peer(sid, source="telegram", session_key="telegram:7")
    assert store.sessions.get(sid).ended_at is None
    with pytest.raises(PersistenceError) as retired:
        _record(store, ["late", "second"])
    assert retired.value.cause == "session_row_missing"
    assert store.routing.delete_outbound_send_receipts_for_sessions([sid]) == 0


def test_delete_by_session(backend, scope_a):
    store = backend.open(scope_a)
    _record(store, ["a", "b"], origin_session_id="sess-1")
    _record(store, ["c"], origin_session_id="sess-2")
    assert store.routing.delete_outbound_send_receipts_for_sessions([" ", "sess-1"]) == 2
    assert store.routing.delete_outbound_send_receipts_for_sessions([]) == 0
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="c") is not None


def test_session_delete_removes_its_receipts(backend, scope_a):
    store = backend.open(scope_a)
    for sid in ("sess-1", "sess-2"):
        store.sessions.create(NewSession(session_id=SessionId(sid), source="test"))
        _record(store, [sid + "-msg"], origin_session_id=sid)
    store.sessions.delete(SessionId("sess-1"), media_root=MEDIA_ROOT)
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="sess-1-msg") is None
    assert store.routing.lookup_outbound_send_receipt(platform="fluxer", chat_id="chat", message_id="sess-2-msg") is not None


def test_profile_rekey_and_purge_are_scoped_to_exact_profile(backend, scope_a):
    store = backend.open(scope_a)
    _record(store, ["alpha-1", "alpha-2"], profile_name="alpha")
    _record(store, ["neighbor-1", "neighbor-2"], profile_name="alpha_x")

    moved = store.profile_identity.rekey_profile("alpha", "beta")
    assert moved.outbound_send_receipts == 2
    assert store.routing.lookup_outbound_send_receipt(
        platform="fluxer", chat_id="chat", message_id="alpha-1", profile_name="alpha") is None
    assert store.routing.lookup_outbound_send_receipt(
        platform="fluxer", chat_id="chat", message_id="alpha-1", profile_name="beta") is not None
    for message_id in ("neighbor-1", "neighbor-2"):
        assert store.routing.lookup_outbound_send_receipt(
            platform="fluxer", chat_id="chat", message_id=message_id, profile_name="alpha_x") is not None
    assert store.profile_identity.rekey_profile("alpha", "beta").outbound_send_receipts == 0

    purged = store.profile_identity.purge_profile("beta")
    assert purged.outbound_send_receipts == 2
    assert store.routing.lookup_outbound_send_receipt(
        platform="fluxer", chat_id="chat", message_id="alpha-1", profile_name="beta") is None
    for message_id in ("neighbor-1", "neighbor-2"):
        assert store.routing.lookup_outbound_send_receipt(
            platform="fluxer", chat_id="chat", message_id=message_id, profile_name="alpha_x") is not None
    assert store.profile_identity.purge_profile("beta").outbound_send_receipts == 0


def test_profile_identity_skips_absent_outbound_receipts_table(backend, scope_a):
    store = backend.open(scope_a)
    store.holder()._execute_write(lambda conn: conn.execute("DROP TABLE outbound_send_receipts"))

    for counts in (
        store.profile_identity.rekey_profile("alpha", "beta"),
        store.profile_identity.purge_profile("beta"),
    ):
        assert counts.outbound_send_receipts is None
        assert "outbound_send_receipts" not in counts.as_dict()
