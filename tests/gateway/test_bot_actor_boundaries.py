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
    reply = f"here it is MEDIA:{secret}\nalso {secret}"

    async def extract(is_bot):
        source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u", is_bot=is_bot)
        event = MessageEvent(text="send it", source=source)
        return await _Adapter()._extract_response_content(reply, event, "", is_ephemeral_response=False)

    bot = await extract(True)
    assert bot.media_files == [] and bot.local_files == []
    human = await extract(False)
    assert human.media_files or human.local_files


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
    # Both the streamed final and the queued-first-response lane deliver media through this method.
    await GatewayRunner._deliver_media_from_response(runner, f"done MEDIA:{doc.resolve()}",
                                                      MessageEvent(text="", source=source), adapter)
    assert adapter.send_document.await_count == (0 if is_bot else 1)
