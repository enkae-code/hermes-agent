"""Owner-bound text sends through a live gateway adapter, never a standalone sender."""
import asyncio
import logging
import re
from functools import partial
from threading import BoundedSemaphore

from agent.message_sanitization import _sanitize_surrogates
from gateway.config import Platform
from gateway.outbound.send import (
    _authorize_relay_target, _dispatch_on_gateway_loop, _platform_enum,
    prepare_send_message_platforms,
)
from gateway.outbound.senders import _sanitize_error_text
from gateway.outbound.targets import resolve_send_target
from gateway.owner_identity import same_owner
from gateway.relay.egress import declined_send, is_egress_decline
from gateway.session_busy_controls import validate_profile
from gateway.session_history_mount import is_history_mount
from gateway.session_llm_oneshot import DeferredReply
from gateway.session_persistence import authority_persistence
from gateway.session_runtime_workers import track_mutation, tracked_write
from hermes_constants import profile_name_for_home
from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)
_FLUXER_ID_RE = re.compile(r'\A[0-9]{1,32}\Z')
_OUTBOUND_SEND_TIMEOUT_S = 60.0


def _fluxer_id(value: object) -> str | None:
    return value if isinstance(value, str) and bool(_FLUXER_ID_RE.fullmatch(value)) else None


def _parse_params(ref, params):
    if set(params) - {'session_id', 'target', 'message', 'thread_id', 'profile'}:
        raise AuthorityRefusal('invalid_params')
    sid = params.get('session_id')
    if not isinstance(sid, str) or not sid or sid != sid.strip() or sid != ref.session_id:
        raise AuthorityRefusal('invalid_params', field='session_id')
    target = params.get('target')
    if not isinstance(target, str):
        raise AuthorityRefusal('invalid_params', field='target')
    platform_name, sep, target_ref = target.strip().partition(':')
    platform_name = platform_name.strip().lower()
    if platform_name != 'fluxer':
        raise AuthorityRefusal('invalid_params', field='target')
    if not sep or not target_ref.strip():
        raise AuthorityRefusal('invalid_params', field='target')
    message = params.get('message')
    if not isinstance(message, str) or len(message) > 4_000:
        raise AuthorityRefusal('invalid_params', field='message')
    message = _sanitize_surrogates(message)
    if not message.strip():
        raise AuthorityRefusal('invalid_params', field='message')
    thread_id = params.get('thread_id')
    if thread_id is not None:
        if not isinstance(thread_id, str):
            raise AuthorityRefusal('invalid_params', field='thread_id')
        thread_id = thread_id.strip()
        if _fluxer_id(thread_id) is None:
            raise AuthorityRefusal('invalid_params', field='thread_id')
    return platform_name, target_ref.strip(), message, thread_id


def _authorize_origin(connection, ref, params):
    authority, actor = connection.authority, connection.actor
    # Generic authorization can restore a session or refresh its retirement timer.
    # Require the live owner first, even on an operator connection.
    if not {'session:submit', 'session:control'} <= actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    live = authority.sessions.get(ref.session_id)
    if live is None:
        raise AuthorityRefusal('not_found')
    source = live.source
    if (is_history_mount(live) or source is None or source.platform != Platform.LOCAL
            or not isinstance(source.user_id, str) or not source.user_id.strip()
            or not isinstance(actor.subject, str) or not actor.subject.strip()
            or not same_owner(source.user_id, actor.subject)):
        raise AuthorityRefusal('permission_denied')
    validate_profile(connection, params)
    authority.authorize(actor, ref, 'session:submit')
    if getattr(authority, 'runner', None) is None:  # the admission gate reads runner._draining
        raise AuthorityRefusal('adapter_unavailable', field='target', detail='live gateway runner unavailable')
    authority._require_admission_open()
    store = authority_persistence(authority)
    origin_session_id = authority.logical_owner(ref.session_id)
    record = store.sessions.get(origin_session_id)
    if record is None:
        raise AuthorityRefusal('not_found')
    if (record.source not in LEGACY_LOCAL_SOURCES | {Platform.LOCAL.value}
            or str(origin_session_id).startswith('cron_')
            or (isinstance(record.model_config, dict) and record.model_config.get('_delegate_from'))):
        raise AuthorityRefusal('permission_denied')
    return store, origin_session_id, actor.subject.strip()


def _resolved_ids(platform_name, target_ref, explicit_thread_id):
    try:
        prepare_send_message_platforms()
        chat_id, thread_id, error = resolve_send_target(platform_name, target_ref)
    except Exception:  # health: allow BLE001 -- plugin target parsers can raise platform-specific errors
        raise AuthorityRefusal('invalid_params', field='target') from None
    if error or _fluxer_id(chat_id) is None:
        raise AuthorityRefusal('invalid_params', field='target')
    if thread_id is not None and _fluxer_id(thread_id) is None:
        raise AuthorityRefusal('invalid_params', field='thread_id')
    if thread_id is not None and explicit_thread_id and thread_id != explicit_thread_id:
        raise AuthorityRefusal('invalid_params', field='thread_id', detail='conflicts with target thread')
    thread_id = thread_id or explicit_thread_id
    if thread_id is not None and _fluxer_id(thread_id) is None:
        raise AuthorityRefusal('invalid_params', field='thread_id')
    return chat_id, thread_id


def _resolve_and_authorize_target(authority, platform_name, target_ref, explicit_thread_id):
    chat_id, thread_id = _resolved_ids(platform_name, target_ref, explicit_thread_id)
    platform, error = _platform_enum(platform_name)
    if error or platform is None or platform in {Platform.LOCAL, Platform.RELAY}:
        raise AuthorityRefusal('invalid_params', field='target')
    profile_name = profile_name_for_home(authority.profile_id) or 'default'
    runner = getattr(authority, 'runner', None)
    resolve = getattr(runner, '_authorization_adapter', None)
    if not callable(resolve):
        raise AuthorityRefusal('adapter_unavailable', field='target', detail='live gateway runner unavailable')
    adapter = resolve(platform, profile_name)
    if adapter is None:
        raise AuthorityRefusal('adapter_unavailable', field='target', detail='live adapter unavailable')
    destination = thread_id or chat_id if platform.value == 'fluxer' else chat_id
    if _fluxer_id(destination) is None:
        raise AuthorityRefusal('invalid_params', field='thread_id' if thread_id is not None else 'target')
    allowed = getattr(runner, '_shared_bot_target_allowed', None)
    # Fluxer routes the thread container itself as chat_id, with no second discriminator.
    if not callable(allowed) or not allowed(platform, profile_name, destination, None):
        raise AuthorityRefusal('permission_denied', field='target', detail='target is not routed to this profile')
    denial = _authorize_relay_target(platform.value, destination, thread_id,
                                     native_token=getattr(getattr(adapter, 'config', None), 'token', None))
    if denial:
        raise AuthorityRefusal('permission_denied', field='target', detail=_sanitize_error_text(denial))
    return adapter, platform, profile_name, destination, thread_id


def _has_incomplete_evidence(mapping):
    return isinstance(mapping, dict) and bool(
        mapping.get('partial_overflow') or mapping.get('partial_success')
        or mapping.get('ambiguous') or mapping.get('delivery_unconfirmed')
        or mapping.get('warnings') or mapping.get('delivery_verification_warnings')
        or mapping.get('delivery_verified') is False
    )


def _fluxer_chunk_id(raw_mid, row, expected_destination):
    mid = _fluxer_id(raw_mid)
    if not mid or not isinstance(row, dict) or _has_incomplete_evidence(row) or row.get('delivery_verified') is not True:
        return None
    if _fluxer_id(row.get('id')) != mid or _fluxer_id(row.get('channel_id')) != expected_destination:
        return None
    readback = row.get('delivery_readback')
    if not isinstance(readback, dict) or _has_incomplete_evidence(readback):
        return None
    if _fluxer_id(readback.get('id')) != mid or _fluxer_id(readback.get('channel_id')) != expected_destination:
        return None
    return mid


def _fluxer_confirmed_ids(result, expected_destination):
    if isinstance(result, dict):
        if is_egress_decline(result):
            raise AuthorityRefusal('permission_denied', field='target', detail='target is not authorized')
        raise AuthorityRefusal('delivery_unconfirmed', detail='adapter did not confirm destination-bound delivery')
    if getattr(result, 'success', False) is not True:
        if declined_send(result):
            raise AuthorityRefusal('permission_denied', field='target', detail='target is not authorized')
        raise AuthorityRefusal('delivery_unconfirmed', detail='adapter did not confirm complete delivery')
    if getattr(result, 'continuation_message_ids', None):
        raise AuthorityRefusal('delivery_unconfirmed', detail='adapter reported incomplete delivery evidence')
    raw = getattr(result, 'raw_response', None)
    if not isinstance(raw, dict) or _has_incomplete_evidence(raw):
        raise AuthorityRefusal('delivery_unconfirmed', detail='adapter reported incomplete delivery evidence')
    raw_ids, responses = raw.get('message_ids'), raw.get('responses')
    if (not isinstance(raw_ids, (list, tuple)) or not isinstance(responses, (list, tuple))
            or not responses or len(raw_ids) != len(responses)):
        raise AuthorityRefusal('delivery_unconfirmed', detail='adapter did not confirm destination-bound delivery')
    message_ids = []
    for raw_mid, row in zip(raw_ids, responses):
        mid = _fluxer_chunk_id(raw_mid, row, expected_destination)
        if mid is None:
            raise AuthorityRefusal('delivery_unconfirmed', detail='adapter did not confirm destination-bound delivery')
        message_ids.append(mid)
    primary = _fluxer_id(getattr(result, 'message_id', None))
    if len(set(message_ids)) != len(message_ids) or primary != message_ids[0]:
        raise AuthorityRefusal('delivery_unconfirmed', detail='adapter returned contradictory message identifiers')
    return primary, message_ids


def _confirmed_ids(result, *, expected_destination):
    return _fluxer_confirmed_ids(result, expected_destination)


def _busy():
    busy = AuthorityRefusal('outbound_busy', detail='Outbound capacity full; no send was dispatched')
    busy.admitted = False
    return busy


def _start_delivery(authority, send_and_record):
    # Reserve on the serial lane, without queuing. Only settlement returns the slot,
    # even when the caller has disconnected or cancelled its wait.
    slots = vars(authority).setdefault('_outbound_send_slots', BoundedSemaphore(4))
    if not slots.acquire(blocking=False):
        raise _busy()
    try:
        delivery = track_mutation(authority, send_and_record())
    except RuntimeError:
        slots.release()
        raise
    delivery.add_done_callback(lambda _: slots.release())
    return delivery


class _OutboundReply(DeferredReply):
    """Reserve the originating socket before handing delivery to the authority."""

    def start(self, connection, rid, check=None):
        from gateway.session_controls import _refusal_data

        transport = connection.transport
        def current():
            return connection.authority.events.get(connection.actor.transport_id) is transport

        def answer(done):
            frame = {'jsonrpc': '2.0', 'id': rid}
            try:
                result = done.result()
                if check is not None:
                    check(result)
                frame['result'] = result
            except AuthorityRefusal as exc:
                frame['error'] = {'code': 4001, 'message': exc.reason, 'data': _refusal_data(exc)}
            except (asyncio.CancelledError, Exception) as exc:  # health: allow BLE001 -- no safe retry after handoff
                logger.warning('session.outbound_send completion failed error_type=%s', type(exc).__name__)
                frame['error'] = {'code': 4001, 'message': 'delivery_unconfirmed', 'data': {
                    'reason': 'delivery_unconfirmed', 'detail': 'delivery could not be confirmed; do not resend'}}
            return frame

        if not current() or not transport.defer_outbound_reply(self.work, answer, current):
            raise _busy()


async def outbound_send(connection, ref, params):
    authority = connection.authority
    platform_name, target_ref, message, explicit_thread_id = _parse_params(ref, params)
    store, origin_session_id, owner_subject = _authorize_origin(connection, ref, params)
    adapter, platform, profile_name, chat_id, thread_id = _resolve_and_authorize_target(
        authority, platform_name, target_ref, explicit_thread_id)
    expected_destination = thread_id or chat_id
    metadata = {'thread_id': expected_destination}
    async def send_and_record():
        gateway_loop = getattr(authority.runner, '_gateway_loop', None)
        if gateway_loop is not None and gateway_loop is not asyncio.get_running_loop() and not gateway_loop.is_running():
            raise AuthorityRefusal('delivery_failed', detail='Gateway loop is not running; no send was dispatched')
        async def _run_adapter_send():
            async with asyncio.timeout(_OUTBOUND_SEND_TIMEOUT_S):
                return await adapter.send(chat_id=chat_id, content=message, metadata=metadata)

        try:
            result = await _dispatch_on_gateway_loop(
                authority.runner,
                _run_adapter_send,
                f'session.outbound_send: failed to schedule {platform.value} send on gateway loop')
        except asyncio.CancelledError:
            raise
        except Exception:  # health: allow BLE001 -- post-handoff outcome may be ambiguous
            raise AuthorityRefusal('delivery_unconfirmed', detail='delivery could not be confirmed; do not resend') from None
        primary, message_ids = _confirmed_ids(result, expected_destination=expected_destination)
        try:
            await tracked_write(authority, partial(
                store.routing.record_outbound_send_receipts, platform=platform.value, chat_id=chat_id,
                message_ids=message_ids, profile_name=profile_name, origin_session_id=origin_session_id,
                owner_subject=owner_subject, thread_id=thread_id))
        except Exception as exc:  # health: allow BLE001 -- delivery already confirmed; return non-retryable unrecorded response
            logger.warning('session.outbound_send receipt persistence failed error_type=%s', type(exc).__name__)
            return {'platform': platform.value, 'chat_id': chat_id, 'thread_id': thread_id,
                    'message_id': primary, 'message_ids': message_ids,
                    'origin_session_id': origin_session_id, 'profile': profile_name, 'receipt_recorded': False}
        logger.debug('session.outbound_send platform=%s origin_session_id=%s ids=%d chars=%d',
                     platform.value, origin_session_id, len(message_ids), len(message))
        return {'platform': platform.value, 'chat_id': chat_id, 'thread_id': thread_id,
                'message_id': primary, 'message_ids': message_ids,
                'origin_session_id': origin_session_id, 'profile': profile_name, 'receipt_recorded': True}

    start = partial(_start_delivery, authority, send_and_record)
    if connection.defer_outbound_replies:
        return _OutboundReply(start)
    return await asyncio.shield(start())
