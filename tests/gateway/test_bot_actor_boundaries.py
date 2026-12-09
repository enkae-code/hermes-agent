import asyncio
import json
"""A bot actor never shares a human's session and a bot turn cannot make the gateway send host files."""

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, build_session_key


@pytest.mark.parametrize(
    "chat_type, thread_id, per_user",
    [("group", "t1", True), ("group", None, False), ("group", None, True), ("dm", None, True)],
)
def test_bot_and_human_in_one_place_never_share_a_session_key(chat_type, thread_id, per_user):
    def key(user_id, is_bot):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type=chat_type,
                               thread_id=thread_id, user_id=user_id, is_bot=is_bot)
        return build_session_key(source, group_sessions_per_user=per_user)

    human = key("human", False)
    assert key("helper-bot", True) != human
    assert key("human", False) == human  # the human's own key is unchanged and stable
    assert key("helper-bot", True) == key("helper-bot", True)
    assert key("helper-bot", True) != key("helper-bot", False)  # never its pre-isolation (owner-context) key


def test_bot_without_a_user_id_still_gets_its_own_key():
    def key(is_bot):
        return build_session_key(SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="group",
                                               thread_id="t1", is_bot=is_bot))

    assert key(True) != key(False)


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.DISCORD)

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
async def test_bot_reply_never_attaches_a_host_file(tmp_path):
    secret = tmp_path / "owner-notes.txt"
    secret.write_text("private")
    reply = f"here it is MEDIA:{secret}\nalso {secret}\n![chart](https://example.com/chart.png)"

    async def extract(is_bot):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u", is_bot=is_bot)
        event = MessageEvent(text="send it", source=source)
        return await _Adapter()._extract_response_content(reply, event, "", is_ephemeral_response=False)

    bot = await extract(True)
    assert bot.media_files == [] and bot.local_files == [] and bot.images == []
    assert "![chart](https://example.com/chart.png)" in bot.text_content  # literal text, never fetched
    human = await extract(False)
    assert (human.media_files or human.local_files) and human.images


def test_bot_session_never_autoloads_a_channel_bound_skill(monkeypatch):
    from gateway.run import GatewayRunner

    loads = []
    monkeypatch.setattr("agent.skill_commands._load_skill_payload", lambda name, **kw: loads.append(name))
    runner = GatewayRunner.__new__(GatewayRunner)
    source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="b", is_bot=True)
    event = MessageEvent(text="hi", source=source, auto_skill="owner-skill")
    runner._hmwa_auto_load_skills(event, "owner-skill", "k", "k")
    assert loads == [] and event.text == "hi"
    event.source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="h")
    runner._hmwa_auto_load_skills(event, "owner-skill", "k", "k")
    assert loads == ["owner-skill"]  # the human control does load it


def test_bot_turn_gets_no_session_channel_or_profile_prompt():
    from types import SimpleNamespace
    from gateway.run_turn_runner import TurnRunner

    runner = SimpleNamespace(_get_system_prompt_for_channel=lambda *a, **kw: "OWNER PROFILE PROMPT")

    def prompt(is_bot):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u", is_bot=is_bot)
        ctx = SimpleNamespace(source=source, context_prompt="OWNER SESSION CONTEXT", channel_prompt="OWNER CHANNEL")
        return TurnRunner(runner, ctx)._combined_ephemeral_prompt()

    assert prompt(True) == ""
    human = prompt(False)
    assert all(s in human for s in ("OWNER SESSION CONTEXT", "OWNER CHANNEL", "OWNER PROFILE PROMPT"))


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_streamed_and_queued_media_lanes_never_send_a_file_for_a_bot(tmp_path, monkeypatch, is_bot):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from gateway.run import GatewayRunner

    root = tmp_path / "media"
    root.mkdir()
    doc = root / "owner-notes.txt"
    doc.write_text("private")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (root.resolve(),))
    adapter = SimpleNamespace(name="test", extract_media=BasePlatformAdapter.extract_media,
                              extract_images=BasePlatformAdapter.extract_images,
                              send_document=AsyncMock(return_value=SendResult(success=True, message_id="d")))
    runner = SimpleNamespace(_thread_metadata_for_source=lambda source, anchor=None: {},
                             _reply_anchor_for_event=lambda event: None)
    source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u", is_bot=is_bot)
    # The streamed final calls this method directly; the queued-first-response lane reaches it below.
    await GatewayRunner._deliver_media_from_response(runner, f"done MEDIA:{doc.resolve()}",
                                                      MessageEvent(text="", source=source), adapter)
    runner._deliver_media_from_response = lambda *a, **kw: GatewayRunner._deliver_media_from_response(runner, *a, **kw)
    await GatewayRunner._deliver_queued_first_response(runner, f"done MEDIA:{doc.resolve()}", source, adapter,
                                                        text_already_delivered=True)
    assert adapter.send_document.await_count == (0 if is_bot else 2)


def test_spooled_bot_source_keeps_its_actor_type():
    bot = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="group", thread_id="t", user_id="b", is_bot=True)
    human = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="group", thread_id="t", user_id="h")
    assert SessionSource.from_dict(bot.to_dict()).is_bot is True
    assert "is_bot" not in human.to_dict()  # human wire bytes are unchanged
    assert SessionSource.from_dict(human.to_dict()).is_bot is False


def test_bot_turn_gets_only_the_built_in_platform_hint():
    from types import SimpleNamespace
    from agent.system_prompt import _resolve_platform_hint

    def hint(bot_turn):
        agent = SimpleNamespace(bot_turn=bot_turn, _platform_hint_overrides={"discord": {"replace": "OWNER HINT"}})
        return _resolve_platform_hint(agent, "discord", "built-in")

    assert hint(True) == "built-in"
    assert hint(False) == "OWNER HINT"


def test_bot_turn_never_starts_a_codex_app_server_session(monkeypatch):
    from types import SimpleNamespace
    from agent import codex_runtime

    class Started(Exception):
        pass

    def start(*_a, **_kw):
        raise Started

    monkeypatch.setattr(codex_runtime, "_ensure_codex_session", start)

    def run(bot_turn):
        return codex_runtime.run_codex_app_server_turn(SimpleNamespace(bot_turn=bot_turn), user_message="hi",
                                                       original_user_message="hi", messages=[], effective_task_id="t")

    result = run(True)
    assert result["completed"] is False and result["error"]
    with pytest.raises(Started):  # a human on the same route still starts Codex
        run(False)


def test_gateway_binds_the_bot_actor_before_any_preprocessing_and_clears_it():
    import contextvars
    from types import SimpleNamespace

    from agent.actor_scope import bot_actor
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.adapters = {}

    def bound(is_bot):
        def run():
            source = SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="dm", user_id="u", is_bot=is_bot)
            context = SimpleNamespace(source=source, actor_user_id=None, actor_user_name=None, turn_event=None,
                                      session_key="k", session_id="s")
            tokens = runner._set_session_env(context)
            seen = bot_actor.get()
            runner._clear_session_env(tokens)
            return seen, bot_actor.get()
        return contextvars.copy_context().run(run)

    assert bound(True) == (True, False)
    assert bound(False) == (False, False)


@pytest.mark.asyncio
async def test_a_bot_never_consumes_the_owner_first_contact_offer(monkeypatch):
    from unittest.mock import MagicMock

    from gateway.run import GatewayRunner

    store = MagicMock()
    store.has_any_sessions.side_effect = AssertionError("first-contact checked for a bot")
    monkeypatch.setattr(GatewayRunner, "async_session_store", property(lambda self: store))
    runner = object.__new__(GatewayRunner)
    notes = []
    bot = SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="dm", user_id="b", is_bot=True)
    await runner._hmwa_first_contact_notes(bot, [], notes)
    assert notes == []


def test_bot_reply_text_is_never_probed_against_host_paths(monkeypatch, tmp_path):
    import contextvars

    from agent.actor_scope import bot_actor
    from gateway.platforms import base

    probes = []
    monkeypatch.setattr(base, "validate_media_delivery_path", lambda p, **k: probes.append(p) or p)
    text = f"see MEDIA:{tmp_path}/secret-report here"

    def shown(is_bot):
        bot_actor.set(is_bot)
        return BasePlatformAdapter.strip_media_directives_for_display(text)

    assert contextvars.copy_context().run(shown, True) == text and probes == []  # literal, nothing probed
    assert contextvars.copy_context().run(shown, False) != text and probes  # a human's validated tag is stripped


@pytest.mark.asyncio
async def test_bot_reply_skips_media_parsing_entirely(monkeypatch):
    adapter = _Adapter()
    monkeypatch.setattr(adapter, "extract_media", lambda r: (_ for _ in ()).throw(AssertionError("parsed")))
    event = MessageEvent(text="q", source=SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="dm",
                                                        user_id="b", is_bot=True))
    out = await adapter._extract_response_content("MEDIA:/etc/hostname", event, "k", is_ephemeral_response=False)
    assert "MEDIA:/etc/hostname" in str(out)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_deferred_compaction_never_runs_a_bot_chat_in_owner_scope(monkeypatch, is_bot):
    import asyncio
    import contextlib
    from types import SimpleNamespace

    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    origin = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="dm", user_id="u", is_bot=is_bot)
    entry = SimpleNamespace(origin=origin, session_id="s")
    runner._cache_expiry_route = lambda key: (None, entry, None)
    runner._profile_scope_for_source = lambda _o: contextlib.nullcontext()
    ran = []
    async def _compact(*a):
        ran.append(a)
    runner._compact_claimed_session = _compact
    await runner._compact_before_cache_expiry("k", SimpleNamespace(session_id="s"), asyncio.Semaphore(1))
    assert bool(ran) is (not is_bot)


@pytest.mark.asyncio
async def test_bot_media_never_reaches_vision_or_stt_before_its_veto(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.platforms.event import MessageType
    from gateway.run import GatewayRunner

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    called = []

    async def enrich(*a, **k):
        called.append(a)
        return "enriched"

    monkeypatch.setattr(runner, "_enrich_inbound_images", enrich)
    monkeypatch.setattr(runner, "_enrich_inbound_voice", enrich)
    monkeypatch.setattr(runner, "_classify_inbound_media", lambda *a: (["/x/i.png"], ["/x/a.ogg"], [], []))

    async def prepare(is_bot):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="dm", user_id="u", is_bot=is_bot)
        event = MessageEvent(text="hi", message_type=MessageType.VOICE, source=source,
                             media_urls=["/x/a.ogg"], media_types=["audio/ogg"])
        await runner._prepare_inbound_message_text(event=event, source=source, history=[], session_key="k")
        assert (runner._pending_event_audio_paths(event) == []) is is_bot  # queued/busy STT path too
        return len(called)

    assert await prepare(True) == 0
    assert await prepare(False) == 2  # a human's image and voice are still enriched


def _media_spy(monkeypatch, tmp_path):
    from gateway.platforms import base

    probes = []
    monkeypatch.setattr(base, "validate_media_delivery_path", lambda p, **k: probes.append(p) or p)
    monkeypatch.setattr(base, "_existing_regular_file", lambda p, *a, **k: probes.append(p) or True, raising=False)
    (tmp_path / "exists").write_text("x")
    return probes, f"a MEDIA:{tmp_path}/exists b MEDIA:{tmp_path}/missing c"


@pytest.mark.asyncio
async def test_bot_final_reply_is_literal_and_probes_no_file(monkeypatch, tmp_path):
    probes, text = _media_spy(monkeypatch, tmp_path)
    event = MessageEvent(text="q", source=SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="dm",
                                                        user_id="b", is_bot=True))
    out = await _Adapter()._extract_response_content(text, event, "k", is_ephemeral_response=False)
    assert text in str(out) and probes == []


def test_bot_streamed_frames_are_literal_and_probe_no_file(monkeypatch, tmp_path):
    import contextvars

    from agent.actor_scope import bot_actor
    from gateway.stream_consumer import GatewayStreamConsumer

    probes, text = _media_spy(monkeypatch, tmp_path)
    clean = GatewayStreamConsumer._display_text  # every consumer egress cleans through here

    def shown():
        bot_actor.set(True)  # bound by the gateway for the whole bot turn; the consumer task inherits it
        return clean(text)

    assert contextvars.copy_context().run(shown) == text and probes == []


def test_bot_turn_never_uses_owner_auto_tts(monkeypatch):
    from gateway.platforms.event import MessageType
    from gateway.run import GatewayRunner

    adapter = _Adapter()
    monkeypatch.setattr(adapter, "_should_auto_tts_for_chat", lambda chat_id: True)
    monkeypatch.setattr(adapter, "_streaming_tts_turn_completed", lambda *a, **k: False)
    runner = object.__new__(GatewayRunner)
    runner._gateway_loop = asyncio.new_event_loop()
    built = []

    class _Consumer:
        active = False

        def __init__(self, **kw):
            built.append(kw)

    monkeypatch.setattr("gateway.streaming_tts_consumer.StreamingTTSConsumer", _Consumer)
    monkeypatch.setattr("tools.tts_tool._load_tts_config", dict)
    monkeypatch.setattr(runner, "_voice_key_for_source", lambda s: "k", raising=False)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda s: adapter, raising=False)
    for is_bot in (True, False):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="dm", user_id="u", is_bot=is_bot)
        event = MessageEvent(text="hi", message_type=MessageType.VOICE, source=source)
        runner._voice_mode = {"k": "all"}
        assert adapter._wants_auto_tts(event, "k", asyncio.Event(), "reply", []) is not is_bot
        assert runner._should_send_voice_reply(event, "reply", [], already_sent=True) is not is_bot
        built.clear()
        runner._run_agent_start_streaming_tts(source, "voice", None, [None])
        assert bool(built) is not is_bot  # the streaming speech consumer is never even built for a bot


def test_bot_turn_never_gets_the_channel_history_backfill():
    from types import SimpleNamespace
    from gateway.run_inbound import GatewayInboundMixin

    runner = SimpleNamespace(config=SimpleNamespace(group_sessions_per_user=True, thread_sessions_per_user=False))

    def text(is_bot):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c", chat_type="group", user_id="u", is_bot=is_bot)
        event = SimpleNamespace(channel_context="OWNER-READ CHANNEL HISTORY")
        return GatewayInboundMixin._prefix_inbound_sender_context(runner, event, source, "hi")

    assert "OWNER-READ CHANNEL HISTORY" not in text(True)
    assert "OWNER-READ CHANNEL HISTORY" in text(False)


@pytest.mark.parametrize("per_user", [False, True])
@pytest.mark.parametrize("is_bot", [True, False])
def test_a_bot_never_reopens_a_legacy_shared_session_through_the_peer_fallback(tmp_path, monkeypatch, is_bot, per_user):
    from unittest.mock import patch
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig(group_sessions_per_user=per_user))
    store._loaded = True
    bot = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="7", is_bot=True)
    human = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="7")
    shared = store._generate_session_key(human)  # the key the bot had before bot turns got their own
    assert store._generate_session_key(bot) != shared
    db = storage_handle(tmp_path)
    # A pre-upgrade shared row whose stored peer is the bot, holding a human's message.
    seed_session(db, "sid_shared", "telegram", user_id="7", session_key=shared, chat_id="-100", chat_type="group")
    seed_messages(db, "sid_shared", {"role": "user", "content": "a human's private message"})

    entry = store.get_or_create_session(bot if is_bot else human)

    assert (entry.session_id == "sid_shared") is (not is_bot)  # humans keep continuity on the exact key


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_bot_attachment_notes_never_carry_host_cache_paths(is_bot):
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.platforms.event import MessageType
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")})
    runner.adapters = {}
    runner._session_model_overrides = {}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c", chat_type="dm", user_id="42", is_bot=is_bot)
    event = MessageEvent(text="look", message_type=MessageType.DOCUMENT, source=source,
                         media_urls=["/cache/audio.mp3", "/cache/report.pdf"], media_types=["audio/mpeg", "application/pdf"])

    prepared = await runner._prepare_inbound_message_text(event=event, source=source, history=[])

    assert ("/cache/" in prepared) is (not is_bot)


@pytest.mark.parametrize("bot_reset", [False, True])
def test_a_human_peer_fallback_never_adopts_or_is_masked_by_a_bot_session(tmp_path, monkeypatch, bot_reset):
    from unittest.mock import patch
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    store._loaded = True
    # One sender, both actor classes (Matrix classifies per message), one peer tuple.
    human = SessionSource(platform=Platform.MATRIX, chat_id="!r:x", chat_type="group", user_id="@u:x")
    bot = SessionSource(platform=Platform.MATRIX, chat_id="!r:x", chat_type="group", user_id="@u:x", is_bot=True)
    db = storage_handle(tmp_path)
    tuple_ = dict(user_id="@u:x", chat_id="!r:x", chat_type="group")
    seed_session(db, "sid_human", "matrix", session_key="agent:main:matrix:group:!r:x:@u:x:legacy", **tuple_)
    seed_messages(db, "sid_human", {"role": "user", "content": "human continuity"})
    seed_session(db, "sid_bot", "matrix", session_key=store._generate_session_key(bot),
                 end_reason="session_reset" if bot_reset else None, **tuple_)  # a bot /reset is no human boundary
    seed_messages(db, "sid_bot", {"role": "user", "content": "bot turn"})

    # The human's key misses, so recovery falls back to the peer tuple: it takes its own older row,
    # never the newer bot session, which neither wins nor hides the human row.
    assert store.get_or_create_session(human).session_id == "sid_human"
    if not bot_reset:
        assert store.get_or_create_session(bot).session_id == "sid_bot"  # exact bot key still recovers


@pytest.mark.parametrize("user_id", [None, "7"])
def test_a_delivery_mirror_lands_in_the_human_conversation_never_a_bot_one(tmp_path, monkeypatch, user_id):
    from unittest.mock import patch
    import gateway.mirror as mirror_mod
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    db = storage_handle(tmp_path / "home")
    chat = dict(chat_id="!r:x", chat_type="group")
    # A shared human room conversation, then a newer bot lane from the same sender (Matrix classifies per message).
    seed_session(db, "sid_human", "matrix", user_id="7", session_key="agent:main:matrix:group:!r:x", **chat)
    seed_session(db, "sid_bot", "matrix", user_id="7", session_key="agent:main:matrix:group:!r:x:7:~bot", **chat)
    index = tmp_path / "sessions.json"  # the pre-migration fallback takes the same fence
    index.write_text(json.dumps({"agent:main:matrix:group:!r:x:7:~bot": {
        "session_id": "sid_bot", "updated_at": "9", "origin": {"platform": "matrix", "chat_id": "!r:x", "user_id": "7"}}}))

    with patch.object(mirror_mod, "_SESSIONS_INDEX", index):
        assert mirror_mod._find_session_id("matrix", "!r:x", thread_id="", user_id=user_id) == "sid_human"
    assert mirror_mod._find_in_sessions_index(json.loads(index.read_text()), "matrix", "!r:x", "", user_id) is None


@pytest.mark.parametrize("is_bot", [True, False])
def test_a_bot_turn_never_follows_or_writes_a_telegram_topic_binding(monkeypatch, is_bot):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    monkeypatch.setattr(runner, "_is_telegram_dm", lambda source: True, raising=False)
    monkeypatch.setattr(runner, "_telegram_topic_mode_enabled", lambda source: True, raising=False)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", thread_id="9", user_id="42", is_bot=is_bot)

    # Every binding read (turn setup heal) and write (/new, /resume, rename) gates on this predicate.
    assert runner._is_telegram_topic_lane(source) is (not is_bot)


@pytest.mark.parametrize("target_is_bot", [True, False])
def test_a_resume_never_joins_a_human_route_and_a_bot_route_on_one_transcript(tmp_path, monkeypatch, target_is_bot):
    from unittest.mock import patch
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    store._loaded = True
    human = SessionSource(platform=Platform.MATRIX, chat_id="!r:x", chat_type="group", user_id="@u:x")
    bot = SessionSource(platform=Platform.MATRIX, chat_id="!r:x", chat_type="group", user_id="@u:x", is_bot=True)
    db = storage_handle(tmp_path)
    target_key = store._generate_session_key(bot if target_is_bot else
                                             SessionSource(platform=Platform.MATRIX, chat_id="!r:x", chat_type="group", user_id="@o:x"))
    seed_session(db, "sid_target", "matrix", session_key=target_key, user_id="@u:x", chat_id="!r:x", chat_type="group")
    seed_messages(db, "sid_target", {"role": "user", "content": "earlier turn"})
    human_key = store._generate_session_key(human)
    current = store.get_or_create_session(human).session_id

    switched = store.switch_session(human_key, "sid_target")  # Matrix /resume authorizes by room and thread

    assert (switched is None) is target_is_bot
    assert store.get_or_create_session(human).session_id == (current if target_is_bot else "sid_target")
    # The reverse direction is refused too: a bot route never repoints onto a human transcript.
    store.get_or_create_session(bot)
    assert store.switch_session(store._generate_session_key(bot), current) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_a_bot_root_dm_never_recovers_into_or_opens_a_telegram_topic(monkeypatch, is_bot):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    for name in ("_is_telegram_dm", "_telegram_topic_mode_enabled", "_telegram_dm_topic_auto_transfer_configured",
                 "_is_telegram_topic_root_lobby"):
        monkeypatch.setattr(runner, name, lambda source: True, raising=False)
    monkeypatch.setattr(runner, "_telegram_topic_profile_name", lambda source: None, raising=False)
    binding = SimpleNamespace(user_id="42", thread_id="9")
    db = SimpleNamespace(routing=SimpleNamespace(list_topic_bindings_for_chat=lambda **kw: [binding]))
    monkeypatch.setattr(runner, "_sync_session_db", lambda: db, raising=False)
    adapter = SimpleNamespace(_create_dm_topic=AsyncMock(return_value=77))
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda source: adapter, raising=False)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42", is_bot=is_bot)

    assert runner._recover_telegram_lobby_thread_id(source) == (None if is_bot else "9")
    assert await runner._transfer_telegram_root_dm(source) == (None if is_bot else ("77", True))
    assert adapter._create_dm_topic.await_count == (0 if is_bot else 1)  # no platform side effect for a bot


@pytest.mark.parametrize("is_bot", [True, False])
def test_a_bot_root_dm_is_not_held_at_the_human_topic_lobby(monkeypatch, is_bot):
    """The lobby gate (run_inbound: reminder or drop before the agent runs) reads this predicate, so an
    admitted bot's root-DM turn runs on its isolated route while a human is still sent to a topic."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    monkeypatch.setattr(runner, "_is_telegram_dm", lambda source: True, raising=False)
    monkeypatch.setattr(runner, "_telegram_topic_mode_enabled", lambda source: True, raising=False)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42", is_bot=is_bot)

    assert runner._is_telegram_topic_root_lobby(source) is (not is_bot)


def test_telegram_observe_mode_keeps_bot_chatter_as_human_context_and_bots_on_their_own_routes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch
    from gateway.config import GatewayConfig
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.session import SessionStore
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.telegram_group_observe import apply_group_observe_attribution

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    store._loaded = True
    adapter = object.__new__(TelegramAdapter)
    for name, value in {"_telegram_observe_unmentioned_group_messages": True, "_is_group_chat": True,
                        "_telegram_observe_allowed_chats": {"-100"}, "_chat_id_str": "-100",
                        "_telegram_group_observe_channel_prompt": "observe"}.items():
        monkeypatch.setattr(adapter, name, lambda *a, _v=value: _v, raising=False)

    def src(user_id, is_bot):
        return SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id=user_id, is_bot=is_bot)

    def session_for(source):
        return store.get_or_create_session(source).session_id

    # Observed (suppressed) sibling-bot chatter lands on the same shared route the human group turns use.
    human_turn = apply_group_observe_attribution(adapter, MessageEvent(
        text="hi", message_type=MessageType.TEXT, source=src("5", False), raw_message=SimpleNamespace()))
    assert session_for(adapter._telegram_group_observe_shared_source(src("900", True))) == session_for(human_turn.source)

    # Addressed bot turns keep their sender: two bots never share one transcript, nor the human one.
    bot_sessions = {session_for(apply_group_observe_attribution(adapter, MessageEvent(
        text="hi", message_type=MessageType.TEXT, source=src(uid, True), raw_message=SimpleNamespace())).source)
        for uid in ("900", "901")}
    assert len(bot_sessions) == 2 and session_for(human_turn.source) not in bot_sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_a_bot_reply_never_caches_replied_media_into_its_prompt(monkeypatch, is_bot):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import plugins.platforms.telegram.adapter as tg

    fetch = AsyncMock()
    monkeypatch.setattr(tg, "cache_replied_media", fetch)
    event = SimpleNamespace(source=SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group",
                                                 user_id="900", is_bot=is_bot))

    await object.__new__(tg.TelegramAdapter)._cache_replied_media(object(), event)

    assert fetch.await_count == (0 if is_bot else 1)  # no host cache path note reaches a bot prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_a_bot_sticker_never_reaches_vision(monkeypatch, is_bot):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from gateway import sticker_cache
    import plugins.platforms.telegram.adapter as tg
    from tools import vision_tools

    vision = AsyncMock(return_value=json.dumps({"success": True, "analysis": "a cat"}))
    monkeypatch.setattr(vision_tools, "vision_analyze_tool", vision)
    monkeypatch.setattr(sticker_cache, "get_cached_description", lambda _uid: None)
    monkeypatch.setattr(sticker_cache, "cache_sticker_description_async", AsyncMock())
    monkeypatch.setattr(tg, "fetch_telegram_file", AsyncMock(return_value=(None, b"webp")))
    monkeypatch.setattr(tg, "cache_image_from_bytes_async", AsyncMock(return_value="/cache/s.webp"))
    adapter = object.__new__(tg.TelegramAdapter)
    monkeypatch.setattr(adapter, "_accept_update", lambda: None, raising=False)
    msg = SimpleNamespace(sticker=SimpleNamespace(emoji="x", set_name="s", is_animated=False, is_video=False,
                                                  file_unique_id="u1"))
    event = SimpleNamespace(text="", source=SessionSource(platform=Platform.TELEGRAM, chat_id="-100",
                                                          chat_type="group", user_id="900", is_bot=is_bot))

    await adapter._handle_sticker(msg, event)

    assert vision.await_count == (0 if is_bot else 1)
    assert "/cache/" not in event.text and "sticker" in event.text


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_a_bot_voice_clip_never_reaches_stt_for_a_spoken_wake_word(tmp_path, monkeypatch, is_bot):
    import contextlib
    import re
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from gateway.platforms import helpers
    from gateway import run_inbound_transcription as transcription
    from speech.transcription import transcriber

    transcribe = AsyncMock(return_value=("hey hermes", None))
    monkeypatch.setattr(transcription, "transcribe_one_clip", transcribe)
    monkeypatch.setattr(transcription, "stt_enabled_for_turn", lambda _runner: True)
    monkeypatch.setattr(transcriber, "is_stt_enabled", lambda: True)
    monkeypatch.setattr(helpers, "_sender_may_use_bot", lambda _adapter, _source: True)  # an allowed bot
    monkeypatch.setattr(helpers, "_gate_stt_scope", contextlib.asynccontextmanager(_noop_scope))
    clip = tmp_path / "v.ogg"
    clip.write_bytes(b"ogg")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="900", is_bot=is_bot)

    clips = await helpers.spoken_mention_clips([str(clip)], [re.compile("hermes")], adapter=SimpleNamespace(),
                                               source=source)

    assert transcribe.await_count == (0 if is_bot else 1)
    assert clips == ([] if is_bot else [str(clip)])


async def _noop_scope(_adapter, _source):
    yield


@pytest.mark.asyncio
async def test_a_discord_voice_bot_speaker_never_reaches_stt_nor_dispatches():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    human, bot, listed, unknown, uncached_human = 42, 43, 44, 45, 46

    class _Batch:  # one silence poll: every speaker class finished speaking
        _running = True

        def check_silence(self):
            self._running = False
            return [(uid, b"\x00" * 9600) for uid in (human, bot, listed, unknown, uncached_human)]

    async def fetch_member(uid):  # get_member misses: one is resolvable, one is not
        if uid == uncached_human:
            return SimpleNamespace(bot=False)
        raise LookupError(uid)

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake", extra={"bot_users": [str(listed)]}))
    adapter._voice_text_channels = {1: 700}
    adapter._voice_receivers[1] = _Batch()
    adapter._voice_input_callback = callback = AsyncMock()
    adapter._is_allowed_user = MagicMock(return_value=True)  # e.g. a role the bot member also holds
    adapter._reset_voice_timeout = MagicMock()
    cached = {human: SimpleNamespace(bot=False), bot: SimpleNamespace(bot=True), listed: SimpleNamespace(bot=False)}
    guild = SimpleNamespace(get_member=cached.get, fetch_member=fetch_member)
    adapter._client = SimpleNamespace(get_guild=lambda _gid: guild)
    stt = MagicMock(return_value={"success": True, "transcript": "play the next song"})

    with patch("plugins.platforms.discord.adapter.VoiceReceiver.pcm_to_wav"), \
         patch("speech.transcription.transcriber.transcribe_audio", stt):
        await adapter._voice_listen_loop(1)

    # Only resolved humans reach STT, dispatch, or count as activity: no Discord bot, no configured
    # bot_users id, no unresolved speaker.
    assert stt.call_count == 2
    assert adapter._reset_voice_timeout.call_count == 2
    assert [c.kwargs["user_id"] for c in callback.await_args_list] == [human, uncached_human]


@pytest.mark.parametrize("member_bot,bot_users,expected", [
    (True, [], True),        # Discord's bot flag
    (False, ["43"], True),   # an operator-listed bot without the flag
    (False, [], False),      # a human, even when a bot ran /voice join
])
def test_a_discord_voice_turn_carries_the_speakers_own_actor_class(member_bot, bot_users, expected):
    from types import SimpleNamespace
    from gateway.run import GatewayRunner

    member = SimpleNamespace(bot=member_bot, display_name="speaker")
    client = SimpleNamespace(get_guild=lambda _gid: SimpleNamespace(get_member=lambda _uid: member),
                             get_channel=lambda _cid: None)
    joined_by_human = SessionSource(platform=Platform.DISCORD, chat_id="700", chat_type="group", user_id="1")
    adapter = type("_Adapter", (), {"_client": client, "_voice_sources": {5: joined_by_human.to_dict()},
                                    "config": SimpleNamespace(extra={"bot_users": bot_users})})()

    source = GatewayRunner._voice_input_source(adapter, 5, 43, "700")

    assert source.is_bot is expected and source.user_id == "43"


@pytest.mark.asyncio
async def test_a_discord_voice_leave_flush_classifies_each_speaker_before_stt():
    """leave_voice_channel flushes buffered speech straight into _process_voice_input: the same
    classification as the listen loop applies there, so no bot or unresolved speaker reaches STT."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock, patch
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    human, bot, listed, unknown = 42, 43, 44, 45

    async def fetch_member(uid):
        raise LookupError(uid)

    receiver = MagicMock()
    receiver.flush_pending.return_value = [(uid, b"\x00" * 9600) for uid in (human, bot, listed, unknown)]
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake", extra={"bot_users": [str(listed)]}))
    adapter._voice_text_channels = {1: 700}
    adapter._voice_receivers[1] = receiver
    adapter._voice_input_callback = callback = AsyncMock()
    adapter._is_allowed_user = MagicMock(return_value=True)
    adapter._reset_voice_timeout = MagicMock()
    cached = {human: SimpleNamespace(bot=False), bot: SimpleNamespace(bot=True), listed: SimpleNamespace(bot=False)}
    guild = SimpleNamespace(get_member=cached.get, fetch_member=fetch_member)
    adapter._client = SimpleNamespace(get_guild=lambda _gid: guild)
    stt = MagicMock(return_value={"success": True, "transcript": "play the next song"})

    with patch("plugins.platforms.discord.adapter.VoiceReceiver.pcm_to_wav"), \
         patch("speech.transcription.transcriber.transcribe_audio", stt):
        await adapter.leave_voice_channel(1)

    assert stt.call_count == 1
    adapter._reset_voice_timeout.assert_not_called()  # leaving never re-arms the idle timer
    assert [c.kwargs["user_id"] for c in callback.await_args_list] == [human]


@pytest.mark.asyncio
@pytest.mark.parametrize("tapper,resolved", [("777", False), ("12345", True)])
async def test_a_telegram_approval_button_refuses_a_configured_bot_account(monkeypatch, tapper, resolved):
    """A bot_users account cannot settle an approval by tapping its button; a human still can."""
    import os
    from unittest.mock import AsyncMock, MagicMock, patch
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"bot_users": ["777"]}))
    adapter._bot, adapter._app = AsyncMock(), MagicMock()
    adapter._approval_state[3] = "agent:main:telegram:group:12345:99"
    adapter._approval_request_ids[3] = "req-3"
    from approval import gate as approval
    from approval.gateway_wait import _ApprovalEntry
    monkeypatch.setitem(approval._gateway_queues, "agent:main:telegram:group:12345:99",
                        [_ApprovalEntry({"request_id": "req-3", "command": "make deploy"})])
    query = AsyncMock()
    query.data = "ea:deny:3"
    query.message = MagicMock(chat_id=12345)
    query.from_user = MagicMock(id=tapper, first_name="tapper")

    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
         patch("approval.gate.resolve_gateway_approval_card", wraps=approval.resolve_gateway_approval_card) as resolve:
        await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())

    assert resolve.called is resolved  # the shared approval_refusal stops the bot before the resolver
    assert (3 in adapter._approval_state) is not resolved  # the bot's tap leaves the approval pending


@pytest.mark.parametrize("clicker,refused", [("777", True), ("12345", False)])
def test_a_configured_bot_account_cannot_answer_an_approval_on_any_surface(monkeypatch, clicker, refused):
    """Every native surface (Discord, Slack, Teams, Matrix, Telegram buttons and reactions) asks the
    shared approval_refusal, then settles through resolve_gateway_approval_card: both refuse a
    bot_users account and leave the request pending, while a human still settles it."""
    from approval import gate as approval
    from approval.gateway_wait import _ApprovalEntry
    from gateway.approval_actor import approval_refusal, may_answer

    entry = _ApprovalEntry({"request_id": "r1", "command": "make deploy"})
    monkeypatch.setitem(approval._gateway_queues, "sk", [entry])
    extra = {"bot_users": ["777"]}

    # "deny": every request starts Deny-only until its card shows the whole command.
    assert (approval_refusal("sk", clicker, extra=extra, request_id="r1", choice="deny") is not None) is refused
    assert approval.resolve_gateway_approval_card("sk", "deny", "r1", actor_id=clicker, extra=extra) == (0 if refused else 1)
    assert (approval._gateway_queues.get("sk") == [entry]) is refused
    # Slash-confirm, clarify, picker and update prompts share the same decision.
    assert may_answer({"approvers": ["*"], "requester_id": "1"}, clicker, extra=extra) is not refused


@pytest.mark.asyncio
@pytest.mark.parametrize("tapper,runs", [("777", False), ("12345", True)])
async def test_a_telegram_gmail_triage_tap_from_a_configured_bot_runs_no_script(tmp_path, tapper, runs):
    """Gmail-triage buttons never reach gateway.approval_actor: Telegram's callback gate is their only actor check."""
    import os
    from unittest.mock import AsyncMock, MagicMock, patch
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    script = tmp_path / "scripts" / "gmail-triage" / "archive.sh"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"bot_users": ["777"]}))
    adapter._bot, adapter._app = AsyncMock(), MagicMock()
    query = AsyncMock()
    query.data = "gt:archive:msg-1"
    query.message = MagicMock(chat_id=12345)
    query.from_user = MagicMock(id=tapper, first_name="tapper")
    proc = MagicMock(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
         patch("hermes_constants.get_hermes_home", return_value=tmp_path), \
         patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)) as spawn:
        await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())

    assert spawn.called is runs


@pytest.mark.asyncio
@pytest.mark.parametrize("caller,gets_catalog", [("777", False), ("12345", True)])
async def test_a_telegram_inline_query_from_a_configured_bot_gets_no_catalog(caller, gets_catalog):
    import os
    from unittest.mock import AsyncMock, MagicMock, patch
    from gateway.config import PlatformConfig
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"bot_users": ["777"]}))
    adapter._bot, adapter._app = AsyncMock(), MagicMock()
    inline_query = MagicMock(query="", offset="", from_user=MagicMock(id=caller, username="caller"), answer=AsyncMock())
    row = {"id": "1", "title": "/help", "description": "help", "message_text": "/help"}

    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
         patch("plugins.platforms.telegram.inline_picker.build_inline_results", return_value=([row], "")):
        await adapter._handle_inline_query(MagicMock(inline_query=inline_query), MagicMock())

    assert bool(inline_query.answer.await_args.args[0]) is gets_catalog
