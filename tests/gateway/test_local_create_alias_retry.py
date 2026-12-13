"""An exact retry of an alias ``session.create`` is the same request whatever the owner's ``.env`` now
expands the alias to: retry identity is what the client sent (the alias name and its own fields),
checked the same way by a retry that sees the committed session and by one that overlaps the first
create's staging. A payload the client really changed is still refused."""

import asyncio
import json

import pytest
import pytest_asyncio
from persistence_assembly import close_stores_under

from tests.fixtures.storage_holder import policy_key, raw_holder

CONFIG = (
    'platform_toolsets: {cli: []}\n'
    'model: {provider: custom, default: m, base_url: http://default.invalid/v1}\n'
    'model_aliases:\n'
    '  alias-key: {model: model-alias, provider: custom, base_url: "${P5_ENDPOINT}", api_key: "${P5_ALIAS_KEY}"}\n'
    '  twin-key: {model: model-alias, provider: custom, base_url: "${P5_ENDPOINT}", api_key: "${P5_ALIAS_KEY}"}\n'
    '  same-name: {model: same-name, provider: custom, base_url: "${P5_ENDPOINT}"}\n')


def _env(home, n):
    (home / '.env').write_text(f'P5_ENDPOINT=http://endpoint-{n}.invalid/v1\nP5_ALIAS_KEY=alias-key-{n}\n')


@pytest_asyncio.fixture(params=[False, True], ids=['lock-off', 'lock-on'])
async def owner(tmp_path, monkeypatch, request):
    from functools import partial
    from gateway import session_authority
    from hermes_cli import model_switch
    monkeypatch.setattr(session_authority, 'SessionAuthority', partial(
        session_authority.SessionAuthority, allow_route_lock_create=request.param))
    monkeypatch.setattr(model_switch, 'DIRECT_ALIASES', {})
    for name in ('P5_ENDPOINT', 'P5_ALIAS_KEY'):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'config.yaml').write_text(CONFIG)
    _env(home, 1)
    running = [home, *await _start(home, monkeypatch)]
    try:
        yield running
    finally:
        await _stop(running)


async def _start(home, monkeypatch):
    from tests.gateway.test_local_create_env_refs import _owner
    return await _owner(home, monkeypatch)


async def _stop(running):
    await running[2].close()
    close_stores_under(running[1].persistence.scope.profile_dir)


def _params(home, **fields):
    return {'request_id': 'retry', 'source': 'cli', 'cwd': str(home), 'toolsets': [], **fields}


def _create(authority, connection, params):
    from gateway.session_local import create_local_session
    return create_local_session(authority, connection.actor, dict(params))


def _stage(authority, connection, params):
    from gateway.session_local import stage_local_session
    return stage_local_session(authority, connection.actor, dict(params))


def _commit(authority, staged):
    from gateway.session_local import commit_local_session
    from gateway.session_local_recovery import restore_local_session
    commit_local_session(authority.persistence, epoch=authority.epoch, receipt=staged)
    return restore_local_session(authority, staged['session_id'])


def _policy(authority, ref):
    return authority.persistence.bindings.receipt(ref.session_id).policy


def _refusal(call, *args):
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal) as refused:
        call(*args)
    return refused.value.reason


@pytest.mark.asyncio
async def test_exact_alias_retry_after_an_owner_key_rotation_returns_the_original(owner):
    """``api_key: "${VAR}"`` rotated in ``.env`` between create and retry: the owner's new expansion is
    not the client's payload, so the retry returns the original session, which keeps its own key."""
    from gateway.session_policy import launch_key, restore_policy
    home, authority, connection = owner
    ref = _create(authority, connection, _params(home, model='alias-key'))
    saved = _policy(authority, ref)
    assert launch_key(authority, restore_policy(saved)) == 'alias-key-1'
    _env(home, 2)
    assert _create(authority, connection, _params(home, model='alias-key')) == ref
    assert _policy(authority, ref) == saved
    assert launch_key(authority, restore_policy(saved)) == 'alias-key-1'


@pytest.mark.asyncio
@pytest.mark.parametrize('changed', [{'api_key': 'alias-key-1'}, {'api_key': 'other'},
                                     {'base_url': 'http://endpoint-1.invalid/v1'}])
async def test_an_alias_retry_that_adds_a_client_route_field_is_refused(owner, changed):
    """The alias's key and endpoint were the owner's; a retry that now supplies its own is a new request,
    even when the value happens to equal what the owner expanded."""
    home, authority, connection = owner
    _create(authority, connection, _params(home, model='alias-key'))
    assert _refusal(_create, authority, connection, _params(home, model='alias-key', **changed)) in {
        'invalid_params', 'admission_conflict'}


@pytest.mark.asyncio
async def test_a_changed_client_credential_is_still_refused(owner):
    home, authority, connection = owner
    params = _params(home, model='plain-model', base_url='http://client.invalid/v1', api_key='client-1')
    ref = _create(authority, connection, params)
    _env(home, 2)
    assert _create(authority, connection, params) == ref
    assert _refusal(_create, authority, connection, dict(params, api_key='client-2')) == 'admission_conflict'


@pytest.mark.asyncio
@pytest.mark.parametrize('alias', ['same-name', 'alias-key'])
@pytest.mark.parametrize('order', ['sequential', 'overlap-first-wins', 'overlap-second-wins'])
async def test_exact_alias_retry_after_an_endpoint_rotation_returns_the_original(owner, alias, order):
    """Same identity check whether the retry sees the committed session (sequential) or both attempts
    staged before either commits; ``same-name`` resolves to the model of its own name."""
    home, authority, connection = owner
    params = _params(home, model=alias)
    if order == 'sequential':
        ref = _create(authority, connection, params)
        saved = _policy(authority, ref)
        _env(home, 2)
        assert _create(authority, connection, params) == ref
    else:
        staged = [_stage(authority, connection, params)]
        _env(home, 2)  # the alias's key rotates too: the retry takes the key its slot holds
        staged.append(_stage(authority, connection, params))
        assert json.loads(staged[0]['policy']['config_json']) != json.loads(staged[1]['policy']['config_json'])
        ordered = staged if order == 'overlap-first-wins' else staged[::-1]
        ref = _commit(authority, ordered[0])
        saved = _policy(authority, ref)
        assert _commit(authority, ordered[1]) == ref
    assert _policy(authority, ref) == saved
    assert restore_policy_url(saved) == f'http://endpoint-{1 if order != "overlap-second-wins" else 2}.invalid/v1'


def restore_policy_url(saved):
    from gateway.session_policy import restore_policy
    return restore_policy(saved).config()['model']['base_url']


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["alias-key", "same-name"])
@pytest.mark.parametrize("provider", [None, "  "])
async def test_alias_retry_preserves_empty_provider_intent(owner, provider, model):
    """Launch reads a null or blank provider as no override; its exact retry is the same request."""
    home, authority, connection = owner
    params = _params(home, model=model, provider=provider)
    ref = _create(authority, connection, params)
    assert _create(authority, connection, params) == ref
    assert _refusal(_create, authority, connection, dict(params, provider="other")) in {
        "invalid_params",
        "admission_conflict",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag",
    [
        "safe_mode",
        "ignore_user_config",
        "ignore_rules",
        "yolo",
        "checkpoints",
        "accept_hooks",
        "pass_session_id",
        "follow_profile_config",
        "cwd_explicit",
        "verbose",
    ],
)
@pytest.mark.parametrize("value", [False, True])
async def test_alias_retry_validates_request_types_before_matching(owner, flag, value):
    home, authority, connection = owner
    params = _params(home, model="plain-model", **{flag: value})
    _create(authority, connection, params)
    assert (
        _refusal(_create, authority, connection, dict(params, **{flag: int(value)}))
        == "invalid_params"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [None, "  "])
async def test_alias_retry_after_removal_keeps_no_override(owner, provider):
    home, authority, connection = owner
    params = _params(home, model="alias-key", provider=provider)
    ref = _create(authority, connection, params)
    saved = _policy(authority, ref)
    (home / "config.yaml").write_text(CONFIG.partition("model_aliases:")[0])
    assert _create(authority, connection, params) == ref
    assert _create(authority, connection, _params(home, model="alias-key")) == ref
    assert _policy(authority, ref) == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["sequential", "overlap"])
@pytest.mark.parametrize("first, second", [(None, "custom"), (" custom ", None)])
async def test_alias_retry_refuses_changed_provider_intent(owner, order, first, second):
    home, authority, connection = owner
    original = _params(home, model="same-name", provider=first)
    changed = dict(original, provider=second)
    if order == "sequential":
        _create(authority, connection, original)
        assert _refusal(_create, authority, connection, changed) == "invalid_params"
    else:
        winner = _stage(authority, connection, original)
        loser = _stage(authority, connection, changed)
        _commit(authority, winner)
        assert _refusal(_commit, authority, loser) == "invalid_params"


@pytest.mark.asyncio
async def test_overlapping_alias_retry_normalizes_no_override(owner):
    home, authority, connection = owner
    params = _params(home, model="same-name")
    winner = _stage(authority, connection, params)
    retry = _stage(authority, connection, dict(params, provider="  "))
    assert _commit(authority, winner) == _commit(authority, retry)


@pytest.mark.asyncio
@pytest.mark.parametrize('order', ['sequential', 'overlap'])
@pytest.mark.parametrize('first, second', [('alias-key', 'twin-key'), ('same-name', 'm'),
                                           ('alias-key', 'model-alias'), ('same-name', 'other-model')])
async def test_a_different_alias_or_model_under_one_request_id_is_refused(owner, order, first, second):
    """Two aliases that resolve to the same model and endpoint are still two requests, and so is an
    explicit model id in place of the alias (even the one the alias resolves to)."""
    home, authority, connection = owner
    if order == 'sequential':
        _create(authority, connection, _params(home, model=first))
        assert _refusal(_create, authority, connection, _params(home, model=second)) == 'invalid_params'
    else:
        winner = _stage(authority, connection, _params(home, model=first))
        loser = _stage(authority, connection, _params(home, model=second))
        _commit(authority, winner)
        assert _refusal(_commit, authority, loser) == 'invalid_params'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "alias, old_shape, fields",
    [
        ("alias-key", lambda request: request.pop("route_derived"), {}),
        (
            "same-name",
            lambda request: [
                request.pop(key) for key in ("model_requested", "route_derived")
            ],
            {},
        ),
        *[
            (
                "alias-key",
                lambda request: request["route_derived"].remove("provider"),
                {"provider": provider},
            )
            for provider in (None, "  ", " custom ")
        ],
    ],
)
async def test_a_receipt_committed_before_this_change_still_takes_its_exact_retry(
    owner, monkeypatch, alias, old_shape, fields
):
    """An exact retry after restart works with each generation of alias provenance."""
    home, authority, connection = owner
    params = _params(home, model=alias, **fields)
    ref = _create(authority, connection, params)

    def rewrite(conn):
        key = policy_key(ref.session_id)
        receipt = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()[0])
        request = json.loads(receipt['policy']['request_json'])
        request.pop("provider_requested")
        old_shape(request)
        receipt['policy']['request_json'] = json.dumps(request, sort_keys=True)
        conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), key))
    raw_holder(authority.persistence)._execute_write(rewrite)
    await _stop(owner)
    owner[1:] = await _start(home, monkeypatch)
    authority, connection = owner[1:]
    saved = _policy(authority, ref)
    assert _create(authority, connection, params) == ref
    if alias == 'alias-key':  # model_requested already marked the alias's key and endpoint as the owner's
        _env(home, 2)
        assert _create(authority, connection, params) == ref
    assert _policy(authority, ref) == saved


def _attempt(call, *args):
    from persistence.core.errors import AuthorityRefusal
    try:
        return call(*args)
    except AuthorityRefusal as exc:
        return exc.reason


def _rotate_key(home):
    (home / '.env').write_text('P5_ENDPOINT=http://endpoint-1.invalid/v1\nP5_ALIAS_KEY=alias-key-2\n')


@pytest.mark.asyncio
@pytest.mark.parametrize('order', ['first-wins', 'second-wins'])
async def test_an_overlapping_exact_alias_retry_after_a_key_rotation_reuses_the_held_key(owner, order):
    """Both attempts share one key slot: the retry staged after ``.env`` rotated the alias's key runs with
    the key the first attempt holds, and whichever commits stores that key's fingerprint."""
    from agent.credential_persistence import fingerprint_secret_value
    from gateway.session_policy import launch_key, restore_policy
    home, authority, connection = owner
    params = _params(home, model='alias-key')
    staged = [_stage(authority, connection, params)]
    _rotate_key(home)
    staged.append(_attempt(_stage, authority, connection, params))
    assert isinstance(staged[1], dict), staged[1]
    ordered = staged if order == 'first-wins' else staged[::-1]
    ref = _commit(authority, ordered[0])
    assert _commit(authority, ordered[1]) == ref
    with raw_holder(authority.persistence)._read_ctx() as conn:
        assert conn.execute('SELECT COUNT(*) FROM sessions').fetchone()[0] == 1
    policy = restore_policy(_policy(authority, ref))
    assert launch_key(authority, policy) == 'alias-key-1'
    assert policy.credential_ref.partition('#')[2] == fingerprint_secret_value('alias-key-1')


@pytest.mark.asyncio
@pytest.mark.parametrize('first, second', [
    ({'model': 'alias-key'}, {'model': 'alias-key', 'api_key': 'other'}),
    ({'model': 'alias-key'}, {'model': 'twin-key'}),  # another request under the same id
    ({'model': 'plain-model', 'api_key': 'client-1'}, {'model': 'plain-model', 'api_key': 'client-2'}),
])
async def test_an_overlapping_retry_with_another_key_is_still_refused(owner, first, second):
    """Only the same request's owner-expanded key takes the held one: a key the client sends is compared
    exactly, and another request staged under the same id never inherits the slot's key."""
    home, authority, connection = owner
    _stage(authority, connection, _params(home, **first))
    _rotate_key(home)
    assert _attempt(_stage, authority, connection, _params(home, **second)) == 'admission_conflict'


PROMPT = 'HERMES_EPHEMERAL_SYSTEM_PROMPT'  # kept by the rules of a client the gateway did not prove local


@pytest.mark.asyncio
@pytest.mark.parametrize('first, second', [({PROMPT: 'P'}, {PROMPT: 'Q'}), ({PROMPT: 'P'}, None),
                                           (None, {PROMPT: 'P'}), ({PROMPT: 'P'}, {})])
async def test_an_overlapping_alias_retry_with_another_client_env_never_takes_the_held_key(owner, first, second):
    """The held key is for the same create request only, and a client_env the slot holder's rules tell
    apart is another request: refused at staging, so it gets neither the key nor a session, even when
    the holder never commits."""
    home, authority, connection = owner
    with_env = (lambda env: _params(home, model='alias-key', **({} if env is None else {'client_env': env})))
    _stage(authority, connection, with_env(first))
    _rotate_key(home)
    assert _attempt(_stage, authority, connection, with_env(second)) == 'admission_conflict'
    with raw_holder(authority.persistence)._read_ctx() as conn:
        assert conn.execute('SELECT COUNT(*) FROM sessions').fetchone()[0] == 0


@pytest.mark.asyncio
async def test_an_overlapping_alias_retry_differing_only_in_a_dropped_name_reuses_the_held_key(owner):
    """A name the holder's rules drop (PATH from a client not proven local) does not make another request."""
    from gateway.session_policy import launch_key, restore_policy
    home, authority, connection = owner
    staged = [_stage(authority, connection, _params(home, model='alias-key', client_env={PROMPT: 'P'}))]
    _rotate_key(home)
    staged.append(_stage(authority, connection, _params(home, model='alias-key',
                                                        client_env={PROMPT: 'P', 'PATH': '/client/bin'})))
    ref = _commit(authority, staged[1])
    assert _commit(authority, staged[0]) == ref
    assert launch_key(authority, restore_policy(_policy(authority, ref))) == 'alias-key-1'


@pytest_asyncio.fixture
async def native_reader(route_owner):
    from gateway.session_controls import AuthorityConnection

    owner = route_owner
    identity = dict(
        user_id="owner",
        provider="local",
        native_bootstrap=True,
        profile_id=str(owner.home),
        instance_id=owner.authority.instance_id,
    )
    connection = AuthorityConnection(owner.authority, object(), identity)
    try:
        yield connection
    finally:
        await connection.close()


@pytest_asyncio.fixture
async def locked_retry(route_owner, admission_profile, native_reader):
    import fcntl
    import os

    owner = route_owner
    admission_profile()
    params = owner.params(request_id="contention", fallback="none")
    create = dict(id=0, method="session.create", params=params)
    assert "result" in await native_reader.dispatch(create)
    fd = os.open(owner.home / "gateway", os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield native_reader, dict(create, id=1)
    finally:
        os.close(fd)


def _retry_clock(monkeypatch, ticks):
    import fcntl
    import sys
    import time
    from unittest.mock import Mock
    from gateway import session_route_lock

    clock = Mock(wraps=time)
    clock.monotonic.side_effect = ticks
    clock.sleep.return_value = None
    attempts = Mock(wraps=fcntl.flock)
    read_key = session_route_lock._profile_key

    def timed_read(*args, **kwargs):
        # Only the key reader's local import needs a clock, not asyncio's timers.
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "time", clock)
            patch.setattr(fcntl, "flock", attempts)
            return read_key(*args, **kwargs)

    monkeypatch.setattr(session_route_lock, "_profile_key", timed_read)
    return clock, attempts


async def _ping_during_verification(connection, operation, monkeypatch):
    import fcntl
    import threading

    attempted, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    owner_thread = threading.get_ident()
    real_flock = fcntl.flock
    on_loop = []

    def pause_verification(fd, flags):
        if flags & fcntl.LOCK_NB:
            # A resume can verify more than once (selector and attach). Check every attempt.
            on_loop.append(threading.get_ident() == owner_thread)
            loop.call_soon_threadsafe(attempted.set)
            assert release.wait(4)
        return real_flock(fd, flags)

    monkeypatch.setattr(fcntl, "flock", pause_verification)
    pending = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(attempted.wait(), 2)
        ping = await asyncio.wait_for(
            connection.dispatch(dict(id=22, method="ping", params={})), 2
        )
        assert ping["result"]["pong"] is True and not pending.done()
    finally:
        release.set()
        result = await pending
    assert on_loop and not any(on_loop)
    return result


async def _during_first_prepare(monkeypatch, first, second):
    from threading import Event
    from gateway import session_local_recovery as recovery

    ready, release = Event(), Event()
    prepare = recovery.prepare_local_session

    def paused(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        if not ready.is_set():
            ready.set()
            assert release.wait(5)
        return prepared

    async def overtake():
        try:
            assert await asyncio.to_thread(ready.wait, 2)
            return await second()
        finally:
            release.set()

    monkeypatch.setattr(recovery, "prepare_local_session", paused)
    return await asyncio.gather(first, overtake())


async def _read_session(owner, connection, request_id, *, locked=False):
    from gateway.session_contract import SessionRef

    params = owner.params(request_id=request_id)
    if locked:
        params["fallback"] = "none"
    created = await connection.dispatch(
        dict(id=0, method="session.create", params=params)
    )
    return SessionRef(owner.authority.profile_id, created["result"]["session_id"])


async def _check_hosted_read(owner, connection, monkeypatch):
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from tui_gateway.hosted_room_driver import HostedRoomBinding

    service = CanonicalHostedRoomService(owner.authority, asyncio.get_running_loop())
    (profile,) = service.local_profiles()
    room = service.insert_room(
        room_id="room",
        name="Room",
        owner=connection.actor.subject,
        members=[dict(member_id="member", profile=profile, handle="member")],
    )
    binding = HostedRoomBinding(
        "room", room["authority_gateway_id"], room["authority_epoch"]
    )
    rpc = service._resolve_member_transport(
        binding,
        {"payload": dict(target_profile=profile, target_member_id="member")},
    )
    # Seed the seat through native create: room creation itself has no lock option.
    ref = await _read_session(owner, connection, rpc.creation_id, locked=True)
    assert rpc.ref == ref
    owner.authority.sessions.pop(ref.session_id)
    read = asyncio.to_thread(
        rpc.results, profile=profile, session_id=ref.session_id, source="bot_room"
    )
    assert await _ping_during_verification(connection, read, monkeypatch) == []
