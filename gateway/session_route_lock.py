"""Private v1 creation receipt. Neither the selected secret nor its tags are wire fields."""

import hmac
import json
import os
import re
import secrets
import stat
import threading
import weakref
from contextlib import ExitStack

from hermes_constants import OPENROUTER_BASE_URL
from persistence.core.errors import AuthorityRefusal

_ROUTE = ("credential_kind", "provider", "model", "endpoint", "api_mode")
_KEY_FILE = "route-lock.key"


class _CreateSlot:
    def __init__(self):
        self.commit = threading.Lock()
        self.key = self.owner_request = None


_SLOTS = weakref.WeakValueDictionary()
_SLOTS_LOCK = threading.Lock()


def stage_launch(authority, sid, policy, key, private, owner_key, client_request):
    """Share a key claim between live attempts, never the editor or the loser's private config.
    Only staged receipts retain the slot, so an abandoned create leaves no owner state."""
    from gateway.session_policy import same_launch_key
    with _SLOTS_LOCK:
        slot = _SLOTS.setdefault((id(authority), sid), _CreateSlot())
        key = same_launch_key(slot.key, slot.owner_request, policy, key, owner_key, client_request)
        if key is not None and slot.key is None:
            slot.key = key
            if owner_key:
                slot.owner_request = {k: getattr(policy, k) for k in (
                    'request_json', 'client_env_json', 'client_env_rules_json')}
    return slot, authority, key, private, owner_key


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def unique_members(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate receipt member")
    return fields


def policy_lock(policy):
    """Check both independent markers, including on reads before compression catch-up."""
    try:
        request = json.loads(policy["request_json"], object_pairs_hook=unique_members)
        if isinstance(request, dict):
            lock = checked_lock(policy.get("route_lock_json"), request, policy.get("model"))
            if lock is not None:
                from gateway.session_policy import FOLLOW_ADOPTED
                from hermes_cli.runtime_provider import static_openrouter_model

                config = json.loads(policy["config_json"], object_pairs_hook=unique_members)
                if (not isinstance(config, dict) or config.get(FOLLOW_ADOPTED) is True
                        or request.get("follow_profile_config") is True or policy.get("credential_ref") is not None
                        or static_openrouter_model(config) != lock["model"]):
                    raise ValueError("invalid locked route")
            return lock
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    raise AuthorityRefusal("storage_unavailable")


def require_unlocked(policy):
    if policy_lock(policy) is not None:
        raise AuthorityRefusal("route_lock_unsupported")


def check_create_retry(saved, retry_json, client_request):
    from session_rules.local_create import same_create_retry

    if saved.get("route_lock_json") is not None or "fallback" in json.loads(retry_json):
        # Locked requests have no alias expansion, client key or client env. Compare their
        # canonical JSON, not Python dict equality (which equates False and 0).
        if saved["request_json"] != retry_json or "client_env" in client_request or "api_key" in client_request:
            raise AuthorityRefusal("admission_conflict")
    elif not same_create_retry(saved, retry_json, client_request):
        raise AuthorityRefusal("invalid_params", field="request_id",
                               detail="a resumed request_id must carry the same frozen request")


def _mac(key, purpose, owner, route, value):
    message = _canonical([1, purpose, owner, route, value]).encode("utf-8")
    return hmac.digest(key, message, "sha256").hex()


def _profile_key(store, *, create=False):
    """The first writer provisions once. All key readers serialize with that write; a crash
    before the key is complete leaves an invalid file, never permission to mint a replacement.
    """
    try:
        import fcntl

        with ExitStack() as stack:

            def opened(path, flags, *, parent=None):
                fd = os.open(path, flags | os.O_NOFOLLOW, 0o600, dir_fd=parent)
                stack.callback(os.close, fd)
                return fd

            dirs = os.O_RDONLY | os.O_DIRECTORY
            home = store.scope.profile_dir
            directory = opened(home.anchor, dirs)
            for part in home.parts[1:]:
                directory = opened(part, dirs, parent=directory)
            if create:
                try:
                    os.mkdir("gateway", 0o700, dir_fd=directory)
                except FileExistsError:
                    pass
            gateway = opened("gateway", dirs, parent=directory)
            info = os.fstat(gateway)
            if info.st_uid != os.geteuid() or info.st_mode & 0o022:  # windows-footgun: ok — fcntl import refuses Windows first
                raise AuthorityRefusal("storage_unavailable")
            import time
            operation = (fcntl.LOCK_EX if create else fcntl.LOCK_SH) | fcntl.LOCK_NB
            deadline = time.monotonic() + 0.25
            while True:
                try:
                    fcntl.flock(gateway, operation)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise AuthorityRefusal("storage_unavailable") from None
                    time.sleep(0.01)
            try:
                fd = opened(_KEY_FILE, os.O_RDONLY | os.O_NONBLOCK, parent=gateway)
            except FileNotFoundError:
                if not create:
                    raise
                # Only on first provisioning. A missing file is not a rotation mechanism.
                for sid in store.bindings.local_session_ids():
                    policy = store.bindings.receipt(sid).policy
                    if policy.get(
                        "route_lock_json"
                    ) is not None or "fallback" in json.loads(policy["request_json"]):
                        raise AuthorityRefusal("storage_unavailable")
                fd = opened(
                    _KEY_FILE, os.O_CREAT | os.O_EXCL | os.O_RDWR, parent=gateway
                )
                os.fchmod(fd, 0o600)
                if os.write(fd, secrets.token_bytes(32)) != 32:
                    raise AuthorityRefusal("storage_unavailable")
                os.fsync(fd)
                os.fsync(gateway)
                os.lseek(fd, 0, os.SEEK_SET)
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or stat.S_IMODE(info.st_mode) != 0o600
                or info.st_uid != os.geteuid()  # windows-footgun: ok — fcntl import refuses Windows first
                or info.st_nlink != 1
                or info.st_size != 32
            ):
                raise AuthorityRefusal("storage_unavailable")
            key = os.read(fd, 33)
            if len(key) == 32:
                return key
    except (OSError, ImportError, AttributeError, KeyError, ValueError, TypeError):
        pass
    raise AuthorityRefusal("storage_unavailable")


def seal_route(store, owner, model, runtime):
    key = _profile_key(store, create=True)
    route = [
        runtime["credential_kind"],
        runtime["provider"],
        model,
        runtime["base_url"],
        runtime["api_mode"],
    ]
    tag = _mac(key, "credential", owner, route, runtime["api_key"])
    return _canonical(
        dict(
            zip(_ROUTE, route),
            version=1,
            credential_tag=tag,
            seal=_mac(key, "receipt", owner, route, tag),
        )
    )


def checked_lock(raw, request, model):
    if raw is None and "fallback" not in request:
        return None
    if request.get("fallback") == "none" and isinstance(raw, str):
        try:
            lock = json.loads(raw)
            if (
                isinstance(lock, dict)
                and lock.keys() == {*_ROUTE, "version", "credential_tag", "seal"}
                and type(lock["version"]) is int
                and lock["version"] == 1
                and _canonical(lock) == raw
                and [lock[k] for k in _ROUTE]
                == [
                    "api_key",
                    "openrouter",
                    model,
                    OPENROUTER_BASE_URL,
                    "chat_completions",
                ]
                and isinstance(model, str)
                and model.strip()
                and all(
                    re.fullmatch("[0-9a-f]{64}", lock[k])
                    for k in ("credential_tag", "seal")
                )
            ):
                return lock
        except (TypeError, ValueError, RecursionError):
            pass
    raise AuthorityRefusal("storage_unavailable")


def verify_seal(store, owner, lock):
    route = [lock[k] for k in _ROUTE]
    expected = _mac(
        _profile_key(store), "receipt", owner, route, lock["credential_tag"]
    )
    if not hmac.compare_digest(lock["seal"], expected):
        raise AuthorityRefusal("storage_unavailable")
