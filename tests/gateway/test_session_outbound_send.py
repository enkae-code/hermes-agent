"""Canonical outbound sends through the real authority and a temporary receipt store."""
import asyncio
import json
import logging
import re
import threading
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.authz_mixin import GatewayAuthorizationMixin
from gateway.config import GatewayConfig, Platform
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.platforms.base import SendResult
from gateway.platforms.send_targets import regex_groups_parser
from gateway.profile_routing import ProfileRoute
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection
from gateway.session_local import commit_local_session, create_local_session, stage_local_session
from gateway.session_retirement import restore_retired, retire_idle
from gateway.session_runtime_workers import join_authority_work, mutation_tasks
from hermes_cli.sqlite_safe_read import connect_tracked
from persistence import SessionId
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

pytestmark = pytest.mark.asyncio


@contextmanager
def _registered_fluxer():
    previous = platform_registry.snapshot_registration('fluxer')
    # Let the fixture plugin supply a parsed thread so dispatch can compare it with thread_id.
    entry = PlatformEntry('fluxer', 'Fluxer', adapter_factory=Mock(), check_fn=lambda: True,
                          target_ref_syntax_fn=regex_groups_parser(re.compile(r'(\d+):(\d+)')))
    platform_registry.register(entry)
    try:
        yield entry
    finally:
        platform_registry.restore_registration('fluxer', (entry, None), previous)


def _fluxer_row(channel_id, mid, content='hello', *, verified=True, readback=None):
    base = {'id': mid, 'channel_id': channel_id, 'content': content}
    if not verified:
        return {**base, 'delivery_verified': False}
    return {**base, 'delivery_verified': True, 'delivery_readback': dict(base) if readback is None else readback}


def _fluxer_result(first, *rest, channel_id='123', content='hello'):
    ids = [first, *rest]
    return SendResult(True, first, raw_response={
        'message_ids': ids,
        'responses': [_fluxer_row(channel_id, mid, content) for mid in ids],
    })


def _authority(home, runner):
    home.mkdir(parents=True, exist_ok=True)
    db = storage_handle(home)
    seed_session(db, 's', 'cli')
    authority = SessionAuthority(runner, profile_id=str(home), instance_id='test', persistence=db,
                                 epoch=db.runtime.begin_epoch(instance_id='test'))
    source = SessionSource(Platform.LOCAL, 'local-s', user_id='owner')
    authority.sessions['s'] = LiveSession(source, 'route')
    return authority


def _connect(authority, *, operator=False, **identity):
    return AuthorityConnection(authority, object(), {
        'user_id': 'owner', 'provider': 'local', 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id, 'capabilities': ['session:submit', 'session:control'],
        **identity,
    }, operator=operator)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    home = tmp_path / '.hermes'
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(home))
    runner = GatewayAuthorizationMixin()
    runner._draining = False
    adapter = SimpleNamespace(send=AsyncMock(return_value=_fluxer_result('1003')))
    with _registered_fluxer() as entry:
        runner.adapters = {Platform('fluxer'): adapter}
        authority = _authority(home, runner)
        yield SimpleNamespace(connection=_connect(authority), authority=authority, runner=runner,
                              db=authority.persistence, adapter=adapter, entry=entry)


async def _send(connection, **overrides):
    params = {'session_id': 's', 'target': 'fluxer:123', 'message': 'hello', **overrides}
    return await connection.dispatch({'id': 1, 'method': 'session.outbound_send', 'params': params})


def _receipt(db, mid, profile='default', *, chat_id='123'):
    return db.routing.lookup_outbound_send_receipt(platform='fluxer', chat_id=chat_id, message_id=mid,
                                                  profile_name=profile)


async def test_cli_owner_records_split_send_only_after_confirmation(owner):
    assert not owner.connection.native_owner
    assert owner.connection.actor.capabilities == {'session:submit', 'session:control'}

    async def deliver(**kwargs):
        assert _receipt(owner.db, '1001') is None and _receipt(owner.db, '1003') is None
        return _fluxer_result('1001', '1002', '1003')

    owner.adapter.send.side_effect = deliver
    reply = await _send(owner.connection)
    assert reply.get('result') == {
        'platform': 'fluxer', 'chat_id': '123', 'thread_id': None, 'message_id': '1001',
        'message_ids': ['1001', '1002', '1003'], 'origin_session_id': 's', 'profile': 'default',
        'receipt_recorded': True,
    }, reply
    owner.adapter.send.assert_awaited_once_with(chat_id='123', content='hello', metadata={'thread_id': '123'})
    for mid in reply['result']['message_ids']:
        receipt = _receipt(owner.db, mid)
        assert (receipt.origin_session_id, receipt.owner_subject, receipt.thread_id) == ('s', 'owner', None)


def _empty(db):
    path = db.scope.profile_dir / 'state.db'
    with closing(connect_tracked(path.as_uri() + '?mode=ro', tracking_path=path, uri=True)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM outbound_send_receipts').fetchone() == (0,)


async def _refused(owner, reason, *, connection=None, attempted=False, **params):
    reply = await _send(connection or owner.connection, **params)
    assert reply['error']['code'] == 4001, reply
    data = reply['error']['data']
    assert data['reason'] == reason, reply
    if attempted:
        owner.adapter.send.assert_awaited_once()
    else:
        owner.adapter.send.assert_not_called()
    _empty(owner.db)
    return data


@pytest.mark.parametrize('primary', [None, '   ', ' 1002 '])
async def test_continuation_ids_are_not_fluxer_confirmation(owner, primary):
    owner.adapter.send.return_value = SendResult(
        True, primary, continuation_message_ids=(' 1001 ', '1001', '', None, 42),
        raw_response={'message_ids': ['1003', ' 1001', '1003 ', None, 45, '']})
    await _refused(owner, 'delivery_unconfirmed', attempted=True)


async def test_raw_ids_alone_cannot_confirm_delivery(owner):
    owner.adapter.send.return_value = SendResult(True, raw_response={'message_ids': (' 1601 ', '1602', '1601')})
    await _refused(owner, 'delivery_unconfirmed', attempted=True)


@pytest.mark.parametrize('target, thread', [('fluxer:123', ' 7 '), ('FLuXeR:123:7', '7'), ('fluxer:123:7', None)])
async def test_route_and_send_use_the_same_thread(owner, target, thread):
    owner.adapter.send.return_value = _fluxer_result('1003', channel_id='7')
    allowed = Mock(wraps=owner.runner._shared_bot_target_allowed)
    owner.runner._shared_bot_target_allowed = allowed
    result = (await _send(owner.connection, target=target, thread_id=thread))['result']
    allowed.assert_called_once_with(Platform('fluxer'), 'default', '7', None)
    owner.adapter.send.assert_awaited_once_with(chat_id='7', content='hello', metadata={'thread_id': '7'})
    assert result['chat_id'] == result['thread_id'] == _receipt(owner.db, '1003', chat_id='7').thread_id == '7'
    assert _receipt(owner.db, '1003') is None


@pytest.mark.parametrize('target, thread', [('fluxer:789', None), ('fluxer:456', '789')])
async def test_shared_satellite_routes_only_assigned_fluxer_container(owner, target, thread):
    home = owner.db.scope.profile_dir / 'profiles' / 'work'
    satellite = _authority(home, owner.runner)
    owner.runner.config = GatewayConfig(multiplex_profiles=True, profile_routes=[
        ProfileRoute('assigned', 'fluxer', 'work', chat_id='789')])
    owner.runner.config._runtime_profile_homes = [('default', owner.db.scope.profile_dir), ('work', home)]
    owner.runner._profile_adapters = {'work': {}}
    connection = _connect(satellite)
    try:
        # A routed parent cannot authorize a different destination.
        denied = await _send(connection, target='fluxer:789', thread_id='456')
        assert denied['error']['data']['reason'] == 'permission_denied', denied
        owner.adapter.send.assert_not_called()
        _empty(satellite.persistence)
        owner.adapter.send.return_value = _fluxer_result('1004', channel_id='789')
        reply = await _send(connection, target=target, thread_id=thread)
        assert 'result' in reply, reply
        result = reply['result']
        assert (result['profile'], result['chat_id'], result['thread_id']) == ('work', '789', thread)
        owner.adapter.send.assert_awaited_once_with(chat_id='789', content='hello', metadata={'thread_id': '789'})
        receipt = _receipt(satellite.persistence, '1004', 'work', chat_id='789')
        assert (receipt.origin_session_id, receipt.owner_subject, receipt.thread_id) == ('s', 'owner', thread)
        _empty(owner.db)
    finally:
        await connection.close()


async def test_conflicting_thread_is_not_sent(owner):
    data = await _refused(owner, 'invalid_params', target='fluxer:123:7', thread_id='8')
    assert data['field'] == 'thread_id' and data['detail'] == 'conflicts with target thread'


@pytest.mark.parametrize('thread', ['SECRET-THREAD-1', '-123', '../123', '1' * 33, '１２３'])
async def test_invalid_fluxer_thread_precedes_target_authorization(owner, monkeypatch, thread):
    resolver = Mock(return_value=('123', None, None))
    monkeypatch.setattr('gateway.session_outbound_send.resolve_send_target', resolver)
    owner.runner._shared_bot_target_allowed = Mock(return_value=True)
    data = await _refused(owner, 'invalid_params', thread_id=thread)
    assert data['field'] == 'thread_id'
    resolver.assert_not_called()
    owner.runner._shared_bot_target_allowed.assert_not_called()


@pytest.mark.parametrize('target, resolved, field', [
    ('fluxer:-123', None, 'target'),
    ('fluxer:alias', ('SECRET-CHAN', '7', None), 'target'),
    ('fluxer:alias', ('123', 'SECRET-THREAD-1', None), 'thread_id'),
    ('fluxer:alias', ('123', '', None), 'thread_id'),
])
async def test_invalid_resolved_fluxer_ids_precede_authorization(owner, monkeypatch, target, resolved, field):
    if resolved is not None:
        resolver = Mock(return_value=resolved)
        monkeypatch.setattr('gateway.session_outbound_send.resolve_send_target', resolver)
    owner.runner._shared_bot_target_allowed = Mock(return_value=True)
    relay = Mock(return_value=None)
    monkeypatch.setattr('gateway.session_outbound_send._authorize_relay_target', relay)
    data = await _refused(owner, 'invalid_params', target=target)
    assert data['field'] == field
    if resolved is not None:
        resolver.assert_called_once_with('fluxer', 'alias')
    owner.runner._shared_bot_target_allowed.assert_not_called()
    relay.assert_not_called()


def _malformed_fluxer_result(source):
    result = _fluxer_result('1001')
    row = result.raw_response['responses'][0]
    builders = {
        'all': lambda: _fluxer_result('SECRET-MSG-ID'),
        'second_chunk': lambda: _fluxer_result('1001', 'SECRET-MSG-ID'),
        'primary': lambda: setattr(result, 'message_id', ' 1001') or result,
        'raw': lambda: result.raw_response['message_ids'].__setitem__(0, '1001 ') or result,
        'row': lambda: row.__setitem__('id', ' 1001') or result,
        'readback': lambda: row['delivery_readback'].__setitem__('id', '1001\n') or result,
        'row_channel': lambda: row.__setitem__('channel_id', ' 123') or result,
        'readback_channel': lambda: row['delivery_readback'].__setitem__('channel_id', '123\n') or result,
    }
    return builders[source]()


@pytest.mark.parametrize(
    'source',
    ['all', 'second_chunk', 'primary', 'raw', 'row', 'readback', 'row_channel', 'readback_channel'],
)
async def test_malformed_fluxer_message_ids_never_receipted(owner, source):
    # Even mutually consistent evidence must not turn arbitrary text into a receipt key.
    owner.adapter.send.return_value = _malformed_fluxer_result(source)
    data = await _refused(owner, 'delivery_unconfirmed', attempted=True)
    assert 'SECRET-MSG-ID' not in str(data)


async def test_fluxer_message_limit_counts_raw_unicode_code_points(owner):
    chunk = '\U0001f680' * 2000
    message = chunk * 2
    reply = await _send(owner.connection, message=message + ' ')
    assert 'error' in reply, reply
    assert reply['error']['code'] == 4001
    data = reply['error']['data']
    assert (data['reason'], data['field']) == ('invalid_params', 'message')
    owner.adapter.send.assert_not_called()
    _empty(owner.db)

    owner.adapter.send.return_value = _fluxer_result('1001', '1003', content=chunk)
    sent = await _send(owner.connection, message=message)
    assert sent['result']['receipt_recorded'] is True
    owner.adapter.send.assert_awaited_once_with(chat_id='123', content=message, metadata={'thread_id': '123'})
    for mid in ('1001', '1003'):
        assert _receipt(owner.db, mid).origin_session_id == 's'


async def test_message_is_literal_text_not_an_attachment(owner, caplog):
    content = '  a\ufffdb\nMEDIA:/etc/passwd\n'
    owner.adapter.send.return_value = _fluxer_result('1003', content=content)
    with caplog.at_level(logging.DEBUG, logger='gateway.session_outbound_send'):
        result = await _send(owner.connection, message='  a\ud800b\nMEDIA:/etc/passwd\n')
    assert result['result']['receipt_recorded'] is True
    owner.adapter.send.assert_awaited_once_with(chat_id='123', content=content, metadata={'thread_id': '123'})
    assert 'MEDIA:' not in caplog.text and 'origin_session_id=s' in caplog.text


@pytest.mark.parametrize('params', [
    {'owner_subject': 'forged'}, {'session_id': ' s'}, {'session_id': 's '}, {'session_id': ''},
    {'session_id': 2}, {'target': 'local:123'}, {'target': ' LOCAL :123'}, {'target': 'fluxer'},
    {'target': ':123'}, {'target': 'fluxer: '}, {'target': None}, {'target': 'not-a-platform:123'},
    {'message': '\t \n'}, {'message': 3}, {'thread_id': ''}, {'thread_id': '  '}, {'thread_id': 7}, {'profile': 1},
])
async def test_invalid_wire_params(owner, params):
    await _refused(owner, 'invalid_params', **params)


async def test_handler_refuses_a_mismatched_reference(owner):
    # dispatch derives ref from params; exercise a disagreement at the bound handler itself.
    handler = owner.connection.handlers()['session.outbound_send']
    with pytest.raises(AuthorityRefusal) as refusal:
        await handler(SessionRef(owner.authority.profile_id, 's'),
                      {'session_id': 'other', 'target': 'fluxer:123', 'message': 'hello'})
    assert refusal.value.reason == 'invalid_params'
    owner.adapter.send.assert_not_called()
    _empty(owner.db)


async def test_non_fluxer_target_is_refused_before_resolver(owner, monkeypatch):
    resolver = Mock(side_effect=AssertionError('non-Fluxer target must be rejected before resolution'))
    monkeypatch.setattr('gateway.session_outbound_send.resolve_send_target', resolver)
    data = await _refused(owner, 'invalid_params', target='slack:alice')
    assert data['field'] == 'target'
    resolver.assert_not_called()


@pytest.mark.parametrize('identity', [
    {'capabilities': ['session:submit']}, {'capabilities': ['session:control']}, {'user_id': 'other'},
    {'user_id': 'other', 'operator': True}, {'user_id': ''}, {'user_id': ' ', 'operator': True},
])
async def test_both_capabilities_and_owner_required_even_for_operator(owner, identity):
    await _refused(owner, 'permission_denied', connection=_connect(owner.authority, **identity))


async def test_no_implicit_restore_for_missing_live_session(owner):
    owner.authority.sessions.clear()
    await _refused(owner, 'not_found')
    assert not owner.authority.sessions


@asynccontextmanager
async def _cold_local(owner):
    home = owner.db.scope.profile_dir
    owner.runner.session_store = SessionStore(home / 'sessions', GatewayConfig())
    connection = _connect(owner.authority, capabilities=[
        'session:create', 'session:read', 'session:submit', 'session:control'])
    try:
        # Commit a native binding without publishing it into the live session map.
        staged = stage_local_session(owner.authority, connection.actor, {
            'request_id': 'cold', 'source': 'cli', 'cwd': str(home), 'model': 'm', 'toolsets': []})
        commit_local_session(owner.db, epoch=owner.authority.epoch, receipt=staged)
        yield connection, staged['session_id']
    finally:
        await connection.close()
        owner.runner.session_store.persistence.close()


async def test_refused_send_does_not_adopt_cold_compression(owner):
    async with _cold_local(owner) as (connection, sid):
        db = owner.db
        binding = db.bindings.receipt(sid)
        # A receipt-unaware compression leaves the route and binding on the parent.
        db.sessions.end(sid, 'compression')
        db.sessions.create(NewSession(session_id=SessionId('tip'), source='cli', parent_session_id=sid,
                                      session_key=binding.route, chat_id=sid, user_id=binding.principal_id))
        assert sid not in owner.authority.sessions and db.bindings.compression_adoptable(binding)
        route = db.routing.load_routing_entries()[binding.route]
        revision = db.sessions.get(sid).runtime_revision
        await _refused(owner, 'not_found', connection=connection, session_id=sid)
        assert sid not in owner.authority.sessions
        assert db.bindings.receipt(sid) == binding
        assert db.routing.load_routing_entries()[binding.route] == route
        assert db.sessions.get(sid).runtime_revision == revision

        # An ordinary owner read still adopts the tip and makes the origin live.
        read = await connection.dispatch({'id': 2, 'method': 'session.events.since', 'params': {'session_id': sid}})
        assert 'result' in read, read
        assert db.bindings.receipt(sid).current_target == 'tip'
        sent = await _send(connection, session_id=sid)
        assert sent['result']['receipt_recorded'] is True
        assert _receipt(db, '1003').origin_session_id == sid
        owner.adapter.send.assert_awaited_once()


@pytest.mark.parametrize('identity, params, reason', [
    ({'capabilities': ['session:submit']}, {}, 'permission_denied'),
    ({'user_id': 'other', 'operator': True}, {}, 'permission_denied'),
    ({}, {'profile': 1}, 'invalid_params'),
    ({}, {'profile': 'work'}, 'profile_mismatch'),
])
async def test_refused_send_does_not_extend_restored_session(owner, identity, params, reason):
    async with _cold_local(owner) as (connection, sid):
        read = await connection.dispatch({'id': 2, 'method': 'session.events.since', 'params': {'session_id': sid}})
        assert 'result' in read, read
        authority = owner.authority
        assert retire_idle(authority, sid, authority.sessions[sid], sid)
        restore_retired(authority, sid)
        timer = authority.sessions[sid].retire_timer
        assert timer is not None
        denied = _connect(authority, **identity)
        try:
            await _refused(owner, reason, connection=denied, session_id=sid, **params)
            if reason == 'profile_mismatch':
                # Dispatch also routes named profiles. The bound handler must check its own home.
                handler = denied.handlers()['session.outbound_send']
                with pytest.raises(AuthorityRefusal) as refusal:
                    await handler(SessionRef(authority.profile_id, sid), {
                        'session_id': sid, 'target': 'fluxer:123', 'message': 'hello', **params})
                assert refusal.value.reason == reason
                owner.adapter.send.assert_not_called()
            assert not timer.cancelled() and authority.sessions[sid].retire_timer is timer
        finally:
            await denied.close()
            authority.sessions[sid].retire_timer.cancel()


async def test_drain_closes_admission(owner):
    owner.runner._draining = True
    await _refused(owner, 'runtime_draining')


async def test_history_only_mount_cannot_send(owner):
    owner.authority.sessions['s'] = LiveSession(None, 'history:s')
    await _refused(owner, 'permission_denied', connection=_connect(owner.authority, operator=True))


@pytest.mark.parametrize('source', [None, SessionSource(Platform.TELEGRAM, '123', user_id='owner'),
                                    SessionSource(Platform.LOCAL, 'local-s', user_id=' '),
                                    SessionSource(Platform.LOCAL, 'local-s', user_id=None)])
async def test_live_origin_requires_a_local_owner_stamp(owner, source):
    owner.authority.sessions['s'].source = source
    await _refused(owner, 'permission_denied', connection=_connect(owner.authority, operator=True))


@pytest.mark.parametrize('sid, source, config', [
    ('missing', None, None), ('external', 'fluxer', None), ('cron_scheduled', 'cli', None),
    ('worker', 'cli', {'_delegate_from': 's'}),
])
async def test_ineligible_stored_origin(owner, sid, source, config):
    if source:
        seed_session(owner.db, sid, source, model_config=config)
    owner.authority.sessions[sid] = owner.authority.sessions['s']
    await _refused(owner, 'permission_denied' if source else 'not_found', session_id=sid)


async def test_native_reset_keeps_outbound_receipt_on_logical_owner(owner):
    home = owner.db.scope.profile_dir
    runner = object.__new__(GatewayRunner)
    runner._draining = False
    runner.adapters = owner.runner.adapters
    runner.session_store = SessionStore(home / 'sessions', GatewayConfig())
    owner.authority.runner = runner
    connection = _connect(owner.authority, capabilities=['session:create', 'session:control', 'session:submit'])
    try:
        ref = create_local_session(owner.authority, connection.actor, {
            'request_id': 'new-owner', 'source': 'cli', 'cwd': str(home), 'model': 'm', 'toolsets': []})
        sid = ref.session_id
        reset = await connection.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
            'session_id': sid, 'request_id': 'reset', 'expected_revision': 0, 'expected_generation': 0,
            'operation': 'reset', 'payload': {}}})
        assert 'result' in reset, reset
        assert reset['result']['session_id'] == sid != reset['result']['target_session_id']
        assert owner.db.sessions.get(sid).end_reason == 'session_reset'
        sent = await _send(connection, session_id=sid)
        assert 'result' in sent, sent
        assert sent['result']['receipt_recorded'] is True
        owner.adapter.send.assert_awaited_once_with(chat_id='123', content='hello', metadata={'thread_id': '123'})
        receipt = _receipt(owner.db, '1003')
        assert sent['result']['origin_session_id'] == receipt.origin_session_id == sid
        assert receipt.owner_subject == 'owner'
    finally:
        await connection.close()
        runner.session_store.persistence.close()


async def test_compression_child_records_receipt_under_root(owner):
    owner.db.lineage.publish_compression_child(
        's', CompressionChild(session_id='child', source='cli'),
        [NewMessage.from_live({'role': 'assistant', 'content': 'summary'})], require_compression_lease=False)
    owner.authority.sessions['child'] = owner.authority.sessions['s']
    assert owner.authority.logical_owner('child') == 's'
    result = (await _send(owner.connection, session_id='child', target='Fluxer:123'))['result']
    assert result['origin_session_id'] == _receipt(owner.db, '1003').origin_session_id == 's'


@pytest.mark.parametrize('profile', ['default', None, ''])
async def test_own_profile_selector(owner, profile):
    assert (await _send(owner.connection, profile=profile))['result']['profile'] == 'default'


async def test_only_host_grant_routes_to_sibling_authority_adapter_and_store(owner):
    sibling = _authority(Path(owner.authority.profile_id) / 'profiles' / 'work', owner.runner)
    owner.runner.session_authorities = [owner.authority, sibling]
    send = AsyncMock(return_value=_fluxer_result('1701'))
    owner.runner._profile_adapters = {'work': {Platform('fluxer'): SimpleNamespace(send=send)}}
    await _refused(owner, 'profile_mismatch', profile='work')
    send.assert_not_called()
    _empty(sibling.persistence)
    host = _connect(owner.authority, profile_scope='host')
    reply = await _send(host, profile='work')
    assert reply['result']['profile'] == 'work'
    assert _receipt(sibling.persistence, '1701', 'work').owner_subject == 'owner'
    send.assert_awaited_once()
    owner.adapter.send.assert_not_called()
    _empty(owner.db)


@pytest.mark.parametrize('component, attribute, reason', [
    ('authority', 'runner', 'adapter_unavailable'),
    ('runner', '_authorization_adapter', 'adapter_unavailable'),
    ('runner', 'adapters', 'adapter_unavailable'),
    ('runner', '_shared_bot_target_allowed', 'permission_denied'),
])
async def test_no_fallback_for_missing_live_authority(owner, component, attribute, reason):
    setattr(getattr(owner, component), attribute, None)
    data = await _refused(owner, reason)
    assert data['field'] == 'target'


async def test_shared_bot_denial_precedes_send(owner):
    owner.runner._shared_bot_target_allowed = Mock(return_value=False)
    data = await _refused(owner, 'permission_denied', thread_id='7')
    owner.runner._shared_bot_target_allowed.assert_called_once_with(Platform('fluxer'), 'default', '7', None)
    assert data['field'] == 'target'


async def test_relay_checks_selected_adapter_and_sanitizes_denial(owner, monkeypatch, caplog):
    owner.adapter.config = SimpleNamespace(token='fixture-only')
    check = Mock(return_value='denied access_token=fixture-only')
    monkeypatch.setattr('gateway.session_outbound_send._authorize_relay_target', check)
    data = await _refused(owner, 'permission_denied', thread_id='7')
    check.assert_called_once_with('fluxer', '7', '7', native_token='fixture-only')
    assert data['field'] == 'target' and 'denied' in data['detail']
    assert 'fixture-only' not in str(data) + caplog.text


@pytest.mark.parametrize('result, reason', [
    (RuntimeError('offline ?token=fixture-only'), 'delivery_unconfirmed'),
    ({'error': 'offline access_token=fixture-only'}, 'delivery_unconfirmed'),
    (SendResult(False, '1404', error='offline api_key=fixture-only'), 'delivery_unconfirmed'),
    (SendResult(False, error='offline access_token=fixture-only', raw_response={'code': 'egress_declined'}),
     'permission_denied'),
])
async def test_send_failure_is_sanitized_and_not_retried(owner, result, reason, caplog):
    if isinstance(result, Exception):
        owner.adapter.send.side_effect = result
    else:
        owner.adapter.send.return_value = result
    with caplog.at_level(logging.DEBUG, logger='gateway.session_controls'):
        data = await _refused(owner, reason, attempted=True)
    if reason == 'permission_denied':
        assert data['field'] == 'target'
    if isinstance(result, Exception):
        assert 'do not resend' in data['detail']
    assert 'offline' not in data['detail'] + str(data) + caplog.text
    assert 'fixture-only' not in str(data) + caplog.text


@pytest.mark.parametrize('result', [
    SendResult(True), SendResult(True, ' ', continuation_message_ids='1504', raw_response={'message_ids': b'1505'}),
    SendResult(True, 42, raw_response={'message_ids': [None, 42, ' ']}),
])
async def test_success_without_confirmed_ids_is_not_receipted(owner, result):
    owner.adapter.send.return_value = result
    data = await _refused(owner, 'delivery_unconfirmed', attempted=True)
    assert 'retry' not in data['detail'].lower()


async def test_cancellation_propagates_without_receipt(owner):
    owner.adapter.send.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await _send(owner.connection)
    owner.adapter.send.assert_awaited_once()
    _empty(owner.db)


async def test_plugin_target_parser_failure_refuses_without_sending(owner, monkeypatch):
    parser = Mock(side_effect=ValueError('unusable target'))
    monkeypatch.setattr('gateway.outbound.targets._target_syntax_fn', lambda platform: parser)
    data = await _refused(owner, 'invalid_params', target='fluxer:123')
    parser.assert_called_once_with('123')
    assert data['field'] == 'target'


async def test_send_runs_on_the_separate_gateway_loop(owner):
    owner.runner._gateway_loop = asyncio.get_running_loop()

    async def deliver(**kwargs):
        assert asyncio.get_running_loop() is owner.runner._gateway_loop
        return _fluxer_result('1003')

    owner.adapter.send.side_effect = deliver
    reply = await asyncio.to_thread(asyncio.run, _send(owner.connection))
    assert reply['result']['receipt_recorded'] is True
    owner.adapter.send.assert_awaited_once()
    assert _receipt(owner.db, '1003').origin_session_id == 's'


async def test_stopped_gateway_loop_cannot_confirm_a_send(owner):
    owner.runner._gateway_loop = SimpleNamespace(is_running=lambda: False)
    data = await _refused(owner, 'delivery_failed')
    assert 'loop is not running' in data['detail']


async def test_failed_receipt_batch_never_reports_success_or_resends(owner):
    owner.db.routing.record_outbound_send_receipts(
        platform='fluxer', chat_id='123', message_ids=['1003'], profile_name='default',
        origin_session_id='s', owner_subject='owner')
    owner.adapter.send.return_value = _fluxer_result('1001', '1003')
    reply = await _send(owner.connection)
    assert reply['result']['receipt_recorded'] is False
    owner.adapter.send.assert_awaited_once()
    assert _receipt(owner.db, '1001') is None
    assert _receipt(owner.db, '1003').origin_session_id == 's'


async def test_registered_fluxer_plugin_uses_only_the_live_adapter(owner):
    owner.adapter.send.return_value = _fluxer_result('1101', channel_id='456')
    result = (await _send(owner.connection, target='Fluxer:456'))['result']
    assert result['platform'] == 'fluxer' and result['thread_id'] is None
    assert result['message_id'] == '1101' and result['message_ids'] == ['1101']
    owner.adapter.send.assert_awaited_once_with(chat_id='456', content='hello', metadata={'thread_id': '456'})
    receipt = owner.db.routing.lookup_outbound_send_receipt(platform='fluxer', chat_id='456', message_id='1101')
    assert (receipt.origin_session_id, receipt.owner_subject, receipt.thread_id) == ('s', 'owner', None)
    owner.entry.adapter_factory.assert_not_called()


async def test_fluxer_explicit_thread_and_ordered_split_confirm_destination(owner):
    allowed = Mock(wraps=owner.runner._shared_bot_target_allowed)
    owner.runner._shared_bot_target_allowed = allowed
    owner.adapter.send.return_value = _fluxer_result('1201', channel_id='789')
    threaded = (await _send(owner.connection, target='Fluxer:456', thread_id='789'))['result']
    allowed.assert_called_once_with(Platform('fluxer'), 'default', '789', None)
    owner.adapter.send.assert_awaited_once_with(chat_id='789', content='hello', metadata={'thread_id': '789'})
    assert (threaded['chat_id'], threaded['thread_id'], threaded['message_ids']) == ('789', '789', ['1201'])
    t_receipt = owner.db.routing.lookup_outbound_send_receipt(platform='fluxer', chat_id='789', message_id='1201')
    assert (t_receipt.origin_session_id, t_receipt.thread_id) == ('s', '789')
    assert owner.db.routing.lookup_outbound_send_receipt(
        platform='fluxer', chat_id='456', message_id='1201') is None

    owner.adapter.send.reset_mock()
    owner.adapter.send.return_value = SendResult(
        True, '1301', raw_response={'message_ids': ['1301', '1302'],
                                   'responses': [_fluxer_row('456', '1301', 'p1'), _fluxer_row('456', '1302', 'p2')]})
    split = (await _send(owner.connection, target='Fluxer:456'))['result']
    assert (split['message_id'], split['message_ids'], split['thread_id']) == ('1301', ['1301', '1302'], None)
    for mid in ('1301', '1302'):
        rec = owner.db.routing.lookup_outbound_send_receipt(platform='fluxer', chat_id='456', message_id=mid)
        assert (rec.origin_session_id, rec.thread_id) == ('s', None)


@pytest.mark.parametrize('result', [
    SendResult(True, '1101'),
    SendResult(True, None, raw_response={'message_ids': [], 'responses': [{'channel_id': '456'}]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101'],
                                            'responses': [_fluxer_row('456', '1101'), {'channel_id': '456'}]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101'],
                                            'responses': [_fluxer_row('456', '1101', verified=False)]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101'], 'responses': [
        _fluxer_row('456', '1101', readback={'id': '1101', 'channel_id': '456',
                                              'delivery_verification_warnings': ['content_mismatch']})]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101'], 'responses': [_fluxer_row('999', '1101')]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101'], 'responses': [
        _fluxer_row('456', '1101', readback={'id': '1101', 'channel_id': '999'})]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101'], 'responses': [
        _fluxer_row('456', '1101', readback={'id': '1102', 'channel_id': '456'})]}),
    SendResult(True, '1101', raw_response={'message_ids': ['1101', '1101'],
                                            'responses': [_fluxer_row('456', '1101'), _fluxer_row('456', '1101')]}),
    SendResult(True, '1102', raw_response={'message_ids': ['1101', '1102'],
                                            'responses': [_fluxer_row('456', '1101'), _fluxer_row('456', '1102')]}),
    SendResult(True, '1101', continuation_message_ids=('1405',),
               raw_response={'message_ids': ['1101'], 'responses': [_fluxer_row('456', '1101')]}),
    {'success': True, 'message_id': '1101', 'message_ids': ['1101']},
])
async def test_fluxer_rejects_incomplete_unverified_or_redirected_ack(owner, result):
    owner.adapter.send.return_value = result
    data = await _refused(owner, 'delivery_unconfirmed', attempted=True, target='Fluxer:456')
    assert 'retry' not in data['detail'].lower()


async def test_fluxer_egress_decline_returns_permission_denied(owner):
    owner.adapter.send.return_value = SendResult(False, raw_response={'code': 'egress_declined'})
    data = await _refused(owner, 'permission_denied', attempted=True, target='Fluxer:456')
    assert data['field'] == 'target'


@pytest.mark.parametrize('target', ['relay:123', 'RELAY:123'])
async def test_generic_relay_target_is_refused_before_send(owner, target):
    inert = SimpleNamespace(send=AsyncMock(side_effect=AssertionError('must not send')))
    owner.runner.adapters[Platform.RELAY] = inert
    data = await _refused(owner, 'invalid_params', target=target)
    assert data['field'] == 'target'
    inert.send.assert_not_called()


@pytest.mark.parametrize('result, reason', [
    ({'success': True, 'message_id': ' 1501 '}, 'delivery_unconfirmed'),
    ({'success': True, 'message_id': '1503', 'message_ids': ['1502', '1503']}, 'delivery_unconfirmed'),
    ({'success': True, 'message_id': 42, 'message_ids': ['1501']}, 'delivery_unconfirmed'),
    ({'success': True, 'message_id': '1503', 'message_ids': ['1501', '1502']}, 'delivery_unconfirmed'),
    ({'success': True, 'message_ids': ['1501', '1501']}, 'delivery_unconfirmed'),
    ({'success': True, 'message_ids': []}, 'delivery_unconfirmed'),
    ({'success': True, 'message_id': '1501', 'message_ids': ['1501'], 'partial_overflow': True}, 'delivery_unconfirmed'),
    ({'success': True, 'message_id': '1501', 'message_ids': ['1501'], 'delivery_unconfirmed': 'ack lost'}, 'delivery_unconfirmed'),
    ({'success': True}, 'delivery_unconfirmed'),
    ({'success': False, 'code': 'egress_declined', 'error': 'denied'}, 'permission_denied'),
])
async def test_mapping_acknowledgement_cannot_confirm_fluxer_delivery(owner, result, reason):
    owner.adapter.send.return_value = result
    data = await _refused(owner, reason, attempted=True)
    if reason == 'permission_denied':
        assert data['field'] == 'target'


@asynccontextmanager
async def _socket(authority):
    from starlette.websockets import WebSocket
    from tui_gateway.ws import handle_ws

    incoming, replies = asyncio.Queue(), asyncio.Queue()
    incoming.put_nowait({'type': 'websocket.connect'})

    async def send(event):
        if event['type'] == 'websocket.send':
            frame = json.loads(event['text'])
            if 'id' in frame:
                replies.put_nowait(frame)

    def request(rid, method='session.outbound_send', **params):
        if method == 'session.outbound_send':
            params = {'session_id': 's', 'target': 'fluxer:123', 'message': 'hello', **params}
        rpc = {'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': params}
        incoming.put_nowait({'type': 'websocket.receive', 'text': json.dumps(rpc)})

    ws = WebSocket({'type': 'websocket', 'hermes.session_authority': authority}, incoming.get, send)
    task = asyncio.create_task(handle_ws(ws, auth_identity={
        'user_id': 'owner', 'provider': 'local', 'profile_id': authority.profile_id,
        'instance_id': authority.instance_id, 'capabilities': ['session:submit', 'session:control'],
    }))
    try:
        request('ready', 'ping')
        ready = await asyncio.wait_for(replies.get(), 20)
        assert ready.get('result') == {'pong': True}, ready
        yield request, replies
    finally:
        incoming.put_nowait({'type': 'websocket.disconnect', 'code': 1000})
        await asyncio.wait_for(task, 5)


def _writer_connection(owner, send_text):
    from tui_gateway.ws import WSTransport, _authority_connection

    ws = SimpleNamespace(scope={'hermes.session_authority': owner.authority}, send_text=send_text)
    transport = WSTransport(ws, asyncio.get_running_loop())
    return _authority_connection(ws, transport, {
        'user_id': 'owner', 'provider': 'local', 'profile_scope': 'host',
        'profile_id': owner.authority.profile_id, 'instance_id': owner.authority.instance_id,
        'capabilities': ['session:submit', 'session:control'],
    }, False)


async def test_ws_outbound_capacity_held_through_reply_write(owner):
    entered, release = asyncio.Event(), asyncio.Event()
    written, other = asyncio.Queue(), asyncio.Queue()

    async def paused_writer(line):
        entered.set()
        await release.wait()
        written.put_nowait(json.loads(line))

    async def ready_writer(line):
        other.put_nowait(json.loads(line))

    async def deliver(content, **kwargs):
        return _fluxer_result(content, content=content)

    async def submit(connection, mid):
        return await connection.dispatch({'id': mid, 'method': 'session.outbound_send', 'params': {
            'session_id': 's', 'target': 'fluxer:123', 'message': mid}})

    owner.adapter.send.side_effect = deliver
    slow = _writer_connection(owner, paused_writer)
    fast = _writer_connection(owner, ready_writer)
    try:
        # Drive the internal dispatch seam: inline replies on the actual socket
        # would themselves have to wait for the paused writer to drain.
        for mid in ('1801', '1802', '1803', '1804'):
            assert await submit(slow, mid) is None
            await join_authority_work(owner.authority, timeout=5)
            assert _receipt(owner.db, mid).origin_session_id == 's'
        await asyncio.wait_for(entered.wait(), 5)
        assert not mutation_tasks(owner.authority) and written.empty()
        busy = await submit(slow, '1805')
        assert busy is not None and busy['id'] == '1805'
        assert busy['error']['data']['reason'] == 'outbound_busy'
        assert busy['error']['data']['admitted'] is False
        assert owner.adapter.send.await_count == 4
        assert await submit(fast, '1806') is None
        reply = await asyncio.wait_for(other.get(), 5)
        assert reply['id'] == '1806' and reply['result']['receipt_recorded']
        assert _receipt(owner.db, '1805') is None and written.empty()
        release.set()
        for mid in ('1801', '1802', '1803', '1804'):
            reply = await asyncio.wait_for(written.get(), 5)
            assert reply['id'] == reply['result']['message_id'] == mid
        assert await submit(slow, '1807') is None
        assert (await asyncio.wait_for(written.get(), 5))['id'] == '1807'
        assert other.empty() and written.empty()
    finally:
        release.set()
        for connection in (slow, fast):
            connection.transport.close()
            await connection.close()
        await join_authority_work(owner.authority, timeout=5)


async def test_ws_interrupt_completes_while_outbound_send_waits(owner):
    started, release = asyncio.Event(), asyncio.Event()

    async def deliver(**kwargs):
        started.set()
        await asyncio.wait_for(release.wait(), 15)
        return _fluxer_result('1401')

    owner.adapter.send.side_effect = deliver
    async with _socket(owner.authority) as (request, replies):
        try:
            request('send')
            await asyncio.wait_for(started.wait(), 10)
            request('stop', 'session.interrupt', session_id='s', execution_generation=0)
            control = await asyncio.wait_for(replies.get(), 5)
            assert control['id'] == 'stop' and 'result' in control, control
            _empty(owner.db)
        finally:
            release.set()
        sent = await asyncio.wait_for(replies.get(), 5)
        assert sent['id'] == 'send' and sent['result']['receipt_recorded'] is True, sent
        assert sent['result']['message_id'] == '1401'
        receipt = _receipt(owner.db, '1401')
        assert (receipt.origin_session_id, receipt.owner_subject) == ('s', 'owner')
    owner.adapter.send.assert_awaited_once()
    assert replies.empty()


async def test_ws_disconnected_sends_hold_authority_capacity_until_receipted(owner):
    started, release = asyncio.Queue(), asyncio.Event()

    async def deliver(content, **kwargs):
        started.put_nowait(content)
        await asyncio.wait_for(release.wait(), 20)
        return _fluxer_result(content, content=content)

    owner.adapter.send.side_effect = deliver
    try:
        async with _socket(owner.authority) as (request, gone):
            for n in range(4):
                request(n, message=f'190{n}')
                assert await asyncio.wait_for(started.get(), 5) == f'190{n}'
        assert mutation_tasks(owner.authority)
        async with _socket(owner.authority) as (request, replies):
            request('full')
            busy = await asyncio.wait_for(replies.get(), 5)
            assert busy['id'] == 'full' and busy['error']['code'] == 4001, busy
            assert busy['error']['data']['reason'] == 'outbound_busy'
            assert busy['error']['data']['admitted'] is False
            assert owner.adapter.send.await_count == 4
            _empty(owner.db)
    finally:
        release.set()
        await join_authority_work(owner.authority, timeout=5)
    assert gone.empty() and not mutation_tasks(owner.authority)
    for n in range(4):
        assert _receipt(owner.db, f'190{n}').origin_session_id == 's'
    async with _socket(owner.authority) as (request, replies):
        owner.adapter.send.side_effect = RuntimeError('confirmation unavailable')
        request('new')
        failed = await asyncio.wait_for(replies.get(), 5)
        assert failed['id'] == 'new' and failed['error']['data']['reason'] == 'delivery_unconfirmed', failed
        assert 'do not resend' in failed['error']['data']['detail']
    assert owner.adapter.send.await_count == 5


async def test_deadline_settles_disconnected_and_observed_sends_and_restores_capacity(owner, monkeypatch):
    monkeypatch.setattr('gateway.session_outbound_send._OUTBOUND_SEND_TIMEOUT_S', 0.05, raising=False)
    started, cancelled = [], []
    full, release = asyncio.Event(), asyncio.Event()

    async def hang(content, **kwargs):
        started.append(content)
        if len(started) == 4:
            full.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.append(content)
            raise

    owner.adapter.send.side_effect = hang
    async with _socket(owner.authority) as (request, replies):
        try:
            async with _socket(owner.authority) as (disconnecting, gone):
                for n in range(4):
                    submit = disconnecting if n < 2 else request
                    submit(n, message=str(n))
                await asyncio.wait_for(full.wait(), 5)
                deliveries = mutation_tasks(owner.authority)
                assert len(deliveries) == 4
            request('full')
            busy = await asyncio.wait_for(replies.get(), 5)
            assert busy['id'] == 'full' and busy['error']['data']['reason'] == 'outbound_busy', busy
            assert busy['error']['data']['admitted'] is False
            done, pending = await asyncio.wait(deliveries, timeout=2)
            assert not pending, 'hung deliveries retained authority slots past the deadline'
            for task in done:
                exc = task.exception()
                assert isinstance(exc, AuthorityRefusal) and exc.reason == 'delivery_unconfirmed'
                assert exc.detail == 'delivery could not be confirmed; do not resend'
            observed = [await asyncio.wait_for(replies.get(), 5) for _ in range(2)]
            assert {reply['id'] for reply in observed} == {2, 3}
            for reply in observed:
                assert reply['error']['data'] == {
                    'reason': 'delivery_unconfirmed', 'detail': 'delivery could not be confirmed; do not resend'}
            assert gone.empty() and not mutation_tasks(owner.authority)
            assert sorted(started) == sorted(cancelled) == ['0', '1', '2', '3']
            assert owner.adapter.send.await_count == 4
            _empty(owner.db)

            owner.adapter.send.side_effect = None
            request('recovered')
            sent = await asyncio.wait_for(replies.get(), 5)
            assert sent['id'] == 'recovered' and sent['result']['receipt_recorded'] is True, sent
            assert _receipt(owner.db, '1003').origin_session_id == 's'
            assert owner.adapter.send.await_count == 5
        finally:
            release.set()
            await join_authority_work(owner.authority, timeout=5)


async def test_deadline_cancels_adapter_on_background_gateway_loop(owner, monkeypatch):
    monkeypatch.setattr('gateway.session_outbound_send._OUTBOUND_SEND_TIMEOUT_S', 0.05, raising=False)
    caller_loop = asyncio.get_running_loop()
    ready = caller_loop.create_future()
    stop = asyncio.Event()
    cancelled_on = []

    async def gateway():
        caller_loop.call_soon_threadsafe(ready.set_result, asyncio.get_running_loop())
        await stop.wait()

    async def hang(**kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_on.append(asyncio.get_running_loop())
            raise

    owner.adapter.send.side_effect = hang
    worker = asyncio.create_task(asyncio.to_thread(asyncio.run, gateway()))
    gateway_loop = owner.runner._gateway_loop = await asyncio.wait_for(ready, 5)
    try:
        data = await asyncio.wait_for(_refused(owner, 'delivery_unconfirmed', attempted=True), 2)
        assert data['detail'] == 'delivery could not be confirmed; do not resend'
        assert gateway_loop is not caller_loop and cancelled_on == [gateway_loop]
        assert not mutation_tasks(owner.authority)
        slots = owner.authority._outbound_send_slots
        for _ in range(4):
            assert slots.acquire(blocking=False)
        for _ in range(4):
            slots.release()
    finally:
        gateway_loop.call_soon_threadsafe(stop.set)
        await asyncio.wait_for(worker, 5)
        await join_authority_work(owner.authority, timeout=5)


async def test_confirmed_receipt_write_can_outlast_network_deadline(owner, monkeypatch):
    monkeypatch.setattr('gateway.session_outbound_send._OUTBOUND_SEND_TIMEOUT_S', 0.05, raising=False)
    record = owner.db.routing.record_outbound_send_receipts
    entered, release = threading.Event(), threading.Event()

    def slow_record(**kwargs):
        entered.set()
        release.wait(0.12)
        return record(**kwargs)

    monkeypatch.setattr(owner.db.routing, 'record_outbound_send_receipts', slow_record)
    reply = await asyncio.wait_for(_send(owner.connection), 5)
    assert entered.is_set() and reply['result']['receipt_recorded'] is True, reply
    owner.adapter.send.assert_awaited_once()
    assert _receipt(owner.db, '1003').origin_session_id == 's'


async def test_caller_cancellation_after_handoff_still_records_receipt(owner):
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_send(**kwargs):
        started.set()
        await release.wait()
        return _fluxer_result('1402')

    owner.adapter.send.side_effect = slow_send
    caller = asyncio.create_task(_send(owner.connection))
    await asyncio.wait_for(started.wait(), timeout=5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert mutation_tasks(owner.authority)
    release.set()
    await join_authority_work(owner.authority, timeout=5.0)
    assert not mutation_tasks(owner.authority)
    receipt = _receipt(owner.db, '1402')
    assert receipt is not None and (receipt.origin_session_id, receipt.owner_subject) == ('s', 'owner')


async def test_origin_retirement_racing_receipt_write_leaves_no_orphan_receipt(owner):
    media_root = str(owner.db.scope.profile_dir / 'media')

    async def retire_during_send(**kwargs):
        owner.db.sessions.delete(SessionId('s'), media_root=media_root)
        return _fluxer_result('1403')

    owner.adapter.send.side_effect = retire_during_send
    reply = await _send(owner.connection)
    assert reply['result']['receipt_recorded'] is False
    assert (reply['result']['message_id'], reply['result']['message_ids']) == ('1403', ['1403'])
    _empty(owner.db)


async def test_origin_retirement_after_receipt_removes_it(owner):
    media_root = str(owner.db.scope.profile_dir / 'media')
    reply = await _send(owner.connection)
    assert reply['result']['receipt_recorded'] is True and _receipt(owner.db, '1003') is not None
    owner.db.sessions.delete(SessionId('s'), media_root=media_root)
    _empty(owner.db)
