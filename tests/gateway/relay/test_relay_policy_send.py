"""Unit tests for the gateway-side relay relevance-policy declaration (Phase 6 ζ).

Covers gateway.relay.relay_relevance_policy() (the projection of the agent's
mention-gating / free-response / allow-bots config into the connector's generic
vocabulary) and send_relay_policy() (the boot-time POST to /relay/policy). The
connector HTTP POST is monkeypatched; the cross-repo E2E (connector repo,
gateway_policy_driver.py) exercises the real route. These prove the PROJECTION
mapping, the auth/skip logic, and the fail-soft boot behaviour.
"""

from __future__ import annotations

import pytest

from gateway import relay


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in (
        "GATEWAY_RELAY_URL",
        "GATEWAY_RELAY_ID",
        "GATEWAY_RELAY_SECRET",
        "GATEWAY_RELAY_PLATFORM",
        "GATEWAY_RELAY_BOT_ID",
        "GATEWAY_RELAY_PLATFORMS",
        "GATEWAY_RELAY_BOT_IDS",
        "DISCORD_ALLOW_BOTS",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("gateway.run._load_gateway_config", dict, raising=False)
    monkeypatch.setattr(relay, "_BOT_DENY_UNCONFIRMED", set())
    yield
    if relay._policy_retry is not None:
        relay._policy_retry.cancel()  # unconfirmed declarations schedule a background retry


# --------------------------------------------------------------------------
# relay_relevance_policy() — the projection
# --------------------------------------------------------------------------

def test_projection_maps_require_mention_and_free_response(monkeypatch):
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "discord")
    monkeypatch.setattr(
        "gateway.run._load_gateway_config",
        lambda: {"discord": {"require_mention": True, "free_response_channels": ["c-support", "c-help"]}},
        raising=False,
    )
    pol = relay.relay_relevance_policy()
    assert pol == {
        "platform": "discord",
        "requireAddress": True,
        "freeResponseScopes": ["c-support", "c-help"],
        "allowOtherBots": False,
    }


@pytest.mark.parametrize("allow_bots", ["mentions", "all", ""])
@pytest.mark.parametrize("cfg", [{"discord": {"require_mention": True}}, {}])
def test_projection_never_asks_the_connector_to_admit_bots(monkeypatch, allow_bots, cfg):
    # The relay envelope has no actor type: an admitted bot would run as the owner. With no other relevance
    # config (even with bot admission since removed) the policy is still sent, so an earlier allowOtherBots:true row
    # is replaced; the all-default shape equals the connector's absent-row default.
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "discord")
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", allow_bots)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: cfg, raising=False)
    policy = relay.relay_relevance_policy()
    assert policy is not None and policy["allowOtherBots"] is False
    if not cfg:
        assert policy == {"platform": "discord", "requireAddress": True, "freeResponseScopes": [], "allowOtherBots": False}


def test_projection_declares_explicit_require_mention_false(monkeypatch):
    # An EXPLICIT `require_mention: false` is a configured (non-default) choice
    # and MUST be declared: the connector's absent-row default is now
    # requireAddress=true, so staying silent would mention-gate an agent the
    # operator configured to free-respond.
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "discord")
    monkeypatch.setattr(
        "gateway.run._load_gateway_config",
        lambda: {"discord": {"require_mention": False}},
        raising=False,
    )
    pol = relay.relay_relevance_policy()
    assert pol == {
        "platform": "discord",
        "requireAddress": False,
        "freeResponseScopes": [],
        "allowOtherBots": False,
    }


# --------------------------------------------------------------------------
# send_relay_policy() — the boot-time declaration
# --------------------------------------------------------------------------

def _arm(monkeypatch, *, url="wss://connector.example/relay"):
    monkeypatch.setenv("GATEWAY_RELAY_URL", url)
    monkeypatch.setenv("GATEWAY_RELAY_ID", "gw-x")
    monkeypatch.setenv("GATEWAY_RELAY_SECRET", "s" * 48)
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "discord")


def test_send_posts_projected_policy_with_token(monkeypatch):
    _arm(monkeypatch)
    monkeypatch.setattr(
        "gateway.run._load_gateway_config",
        lambda: {"discord": {"require_mention": True, "free_response_channels": ["c-support"]}},
        raising=False,
    )
    captured = {}

    def _fake_post(*, policy_url, token, policy, timeout=15.0):
        captured["policy_url"] = policy_url
        captured["token"] = token
        captured["policy"] = policy
        return 200

    monkeypatch.setattr(relay, "_post_policy", _fake_post)
    assert relay.send_relay_policy() is True
    assert captured["policy_url"] == "https://connector.example/relay/policy"
    assert captured["token"]  # a real upgrade token was minted
    assert captured["policy"]["requireAddress"] is True
    assert captured["policy"]["freeResponseScopes"] == ["c-support"]


def test_send_skips_when_no_secret(monkeypatch):
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "discord")
    # no GATEWAY_RELAY_ID / SECRET
    monkeypatch.setattr(
        "gateway.run._load_gateway_config",
        lambda: {"discord": {"require_mention": True}},
        raising=False,
    )
    called = {"n": 0}
    monkeypatch.setattr(relay, "_post_policy", lambda **k: called.__setitem__("n", called["n"] + 1) or 200)
    assert relay.send_relay_policy() is False
    assert called["n"] == 0  # never attempted without a secret to auth with


def test_send_fail_soft_on_transport_error(monkeypatch):
    _arm(monkeypatch)
    monkeypatch.setattr(
        "gateway.run._load_gateway_config",
        lambda: {"discord": {"require_mention": True}},
        raising=False,
    )

    def _boom(**kwargs):
        raise RuntimeError("connector unreachable")

    monkeypatch.setattr(relay, "_post_policy", _boom)
    # Never raises; returns False so boot proceeds.
    assert relay.send_relay_policy() is False




@pytest.mark.parametrize("allow_bots", ["all", None])  # None: the flag was removed after an allowing boot
@pytest.mark.parametrize("post", ["ok", "http-500", "raises"])
def test_relay_refuses_delivery_until_a_stale_bot_admission_is_overwritten(monkeypatch, post, allow_bots):
    from gateway.config import Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    _arm(monkeypatch)
    if allow_bots:
        monkeypatch.setenv("DISCORD_ALLOW_BOTS", allow_bots)
    else:
        monkeypatch.delenv("DISCORD_ALLOW_BOTS", raising=False)
    monkeypatch.setattr("gateway.run._load_gateway_config", dict, raising=False)
    monkeypatch.setattr(relay, "_BOT_DENY_UNCONFIRMED", set())

    def _post(**_kw):
        if post == "raises":
            raise OSError("connector down")
        return 200 if post == "ok" else 500

    monkeypatch.setattr(relay, "_post_policy", _post)
    relay.send_relay_policy()
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")  # local allow-all grants must not reopen it
    monkeypatch.setenv("DISCORD_ALLOW_ALL_USERS", "true")
    source = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="group", user_id="u",
                           delivered_via_upstream_relay=True)
    runner = object.__new__(GatewayRunner)
    assert runner._principal_authorized(source, allow_adapter_delegation=True) is (post == "ok")
    # Next boot (e.g. after a rollback to a build that sent allowOtherBots:true, or a re-pointed connector), the
    # connector is unreachable: an earlier acknowledgement proves nothing about the current row, so it is refused.
    monkeypatch.setattr(relay, "_post_policy", lambda **_kw: 503)
    relay.send_relay_policy()
    assert runner._principal_authorized(source, allow_adapter_delegation=True) is False
    # The background retry reopens delivery once the connector acknowledges, without a restart.
    retry = relay._policy_retry
    assert retry is not None and retry.is_alive()
    monkeypatch.setattr(relay, "_post_policy", lambda **_kw: 200)
    retry.function(*retry.args)
    assert runner._principal_authorized(source, allow_adapter_delegation=True) is True
    assert relay._policy_retry.finished.is_set()  # nothing left to confirm: retries stop


def test_generic_relay_identity_is_never_armed(monkeypatch):
    # No GATEWAY_RELAY_PLATFORMS: the generic "relay" identity declares no policy (so no earlier boot can have
    # sent allowOtherBots:true for it) and can never be acknowledged, so it must not be refused forever.
    _arm(monkeypatch)
    monkeypatch.delenv("GATEWAY_RELAY_PLATFORMS", raising=False)
    monkeypatch.setattr(relay, "_post_policy", lambda **_kw: 200)
    relay.send_relay_policy()
    assert relay.relay_bot_deny_unconfirmed("relay") is False


def test_relayed_delivery_for_an_undeclared_platform_is_refused(monkeypatch):
    # Fronting an explicit list: a platform this boot never declared (e.g. dropped from the list after a build that
    # sent allowOtherBots:true for it) is refused, as is an unknown name decoded as the generic "relay" platform.
    _arm(monkeypatch)
    monkeypatch.setattr(relay, "_post_policy", lambda **_kw: 200)
    relay.send_relay_policy()
    assert relay.relay_bot_deny_unconfirmed("discord") is False
    assert relay.relay_bot_deny_unconfirmed("telegram") is True
    assert relay.relay_bot_deny_unconfirmed("relay") is True


def test_overlapping_declarations_never_cancel_a_retry_another_platform_still_needs(monkeypatch):
    # A retry blocked mid-POST and a fresh attempt-0 declaration (retry_self_provision) must not interleave: the late
    # finisher could cancel the only timer while a platform is still refused, leaving it refused until a restart.
    import threading

    _arm(monkeypatch)
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "telegram,discord")
    entered, release = threading.Event(), threading.Event()
    replies = {"telegram": [200], "discord": [503]}

    def _post(*, policy, **_kw):
        if replies[policy["platform"]] == ["block"]:
            replies[policy["platform"]] = []
            entered.set()
            release.wait(5)
            return 200
        return replies[policy["platform"]].pop(0) if replies[policy["platform"]] else 503

    monkeypatch.setattr(relay, "_post_policy", _post)
    relay.send_relay_policy()  # boot: telegram confirmed, discord refused, retry scheduled
    replies["discord"] = ["block"]
    retry = threading.Thread(target=relay._policy_retry.function, args=relay._policy_retry.args)
    retry.start()
    assert entered.wait(5)
    boot = threading.Thread(target=relay.send_relay_policy)
    boot.start()
    boot.join(2)  # fixed code: blocked on the lock behind the retry; unfixed: it ran ahead and finished
    release.set()
    retry.join(5)
    boot.join(5)
    assert relay.relay_bot_deny_unconfirmed("telegram") is True  # the later declaration re-armed it and failed
    assert relay._policy_retry.is_alive()  # so a retry must still be scheduled


def test_retries_stay_bound_to_the_connector_and_instance_the_socket_was_registered_with(monkeypatch):
    # Re-pointing the config while a retry is pending must not let a different connector's 200 reopen delivery
    # that the original socket still receives under its (possibly stale) row.
    _arm(monkeypatch, url="wss://connector-a.example/relay")
    seen = []

    def _post(*, policy_url, token, **_kw):
        seen.append((policy_url, token))
        return 503 if len(seen) == 1 else 200

    monkeypatch.setattr(relay, "_post_policy", _post)
    monkeypatch.setattr("gateway.relay.auth.make_upgrade_token", lambda gid, secret: f"{gid}:{secret[:2]}")
    relay.send_relay_policy()
    assert relay.relay_bot_deny_unconfirmed("discord") is True
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector-b.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_ID", "gw-other")
    relay._policy_retry.function(*relay._policy_retry.args)
    assert [url for url, _ in seen] == ["https://connector-a.example/relay/policy"] * 2
    assert {token for _, token in seen} == {"gw-x:ss"}
    assert relay.relay_bot_deny_unconfirmed("discord") is False


def test_a_relayed_message_is_held_unacknowledged_until_the_policy_is_confirmed_then_admitted_once(monkeypatch):
    # A refusal while the declaration is pending would be ACKed and a buffered human message never replayed.
    import asyncio
    from types import SimpleNamespace

    from gateway.relay import inbound_admission

    admitted = []

    async def _admit_producer(_adapter, event):
        admitted.append(event.message_id)
        return object()

    monkeypatch.setattr("gateway.platforms.webhook_ingress.admit_producer", _admit_producer)
    monkeypatch.setattr(relay, "_BOT_DENY_UNCONFIRMED", {"discord"})
    event = SimpleNamespace(message_id="m1", source=SimpleNamespace(platform=SimpleNamespace(value="discord"), chat_id="c"))

    async def _run():
        task = asyncio.create_task(inbound_admission._admit(SimpleNamespace(), SimpleNamespace(), event))
        await asyncio.sleep(1.5)  # health: allow HX013 -- the hold across at least one poll is the behaviour under test
        assert admitted == [] and not task.done()  # held: no admission, and no ACK (the task has not returned)
        relay._BOT_DENY_UNCONFIRMED.discard("discord")
        await asyncio.wait_for(task, 5)

    asyncio.run(_run())
    assert admitted == ["m1"]


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_a_redirected_policy_post_is_not_an_acknowledgement(code):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _reply(self):
            self.send_response(code if self.path == "/relay/policy" else 200)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _reply

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/relay/policy"
        assert relay._post_policy(policy_url=url, token="t", policy={"platform": "discord"}) == code
    finally:
        srv.shutdown()
