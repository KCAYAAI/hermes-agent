"""KC: a Slack audio upload that answers a pending clarify is transcribed, whatever the session's model hears.

A clarify takes text only. Live KC typed every Slack audio upload VOICE, so the requester's recording answered
the question with its transcript. Since upstream #169673 an upload is AUDIO and stays native on a model that
hears audio (GPT-6.3 Astra); the clarify then read only the caption and the recording reached the agent in no
form. And the capability decision must not await before the clarify captures its prompt: a question replaced
during that await would be answered with the previous question's reply.

These drive the real ``_handle_message``, ``_hm_clarify_reply`` and ``approval.clarify_gateway``; only the media
capability decision, the STT call and the adapter transport are stubbed. The event's type comes from the Slack
adapter's own classifier, so the same file runs against live's adapter and inbound code (see ``_wire_type``).
"""

import inspect
from unittest.mock import patch

import pytest

from approval import clarify_gateway as cm
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource

KEY = "agent:main:slack:group:C1:1111.2222"
CLIP = "/tmp/kc_answer.mp3"
ANSWER = "Tuesday at nine"
CAPTION = "answer attached"
ALICE, BOB = "U1", "U2"
UPLOAD = {"name": "answer.mp3", "mimetype": "audio/mpeg", "filetype": "mp3"}  # a file, not a recorded clip


def _authority(requester: str) -> dict:
    return {"requester_id": requester, "requester_name": requester, "chat_type": "group", "approvers": []}


def _wire_type(file_obj: dict) -> MessageType:
    """The type the Slack adapter gives this upload. Interface shim: live's classifier takes no ``voice_clip``
    (every Slack audio is a voice note there); r49's takes it from ``_is_slack_voice_clip``."""
    from plugins.platforms.slack import adapter as slack

    classify = slack.SlackAdapter._media_message_type
    if "voice_clip" in inspect.signature(classify).parameters:
        return classify([file_obj["mimetype"]], voice_clip=slack._is_slack_voice_clip(file_obj))
    return classify([file_obj["mimetype"]])


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="test"), Platform.SLACK)

    async def connect(self, *, is_reconnect: bool = False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m1")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "channel"}


class _Harness:
    """A bare runner whose model hears audio natively or not; records what each stub saw."""

    def __init__(self, audio_mode: str, on_first_yield=None):
        from gateway.run import GatewayRunner

        self.audio_mode, self.on_first_yield = audio_mode, on_first_yield
        self.decisions, self.stt, self.routed = [], [], []
        runner = self.runner = GatewayRunner.__new__(GatewayRunner)
        adapter = _Adapter()
        for name, value in (
                ("config", GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True)})),
                ("_startup_restore_in_progress", False), ("_scale_to_zero_note_real_inbound", lambda: None),
                ("_is_user_authorized", lambda *_a, **_kw: True), ("_session_key_for_source", lambda _source: KEY),
                ("_delivery_adapter_for", lambda _source: adapter),  # adapter transport
                ("_decide_media_input_modes", self._decide),  # media capability
                ("_transcribe_one_clip", self._transcribe),  # external STT
                ("_hm_authority_admission", self._authority_reader)):  # first reader past the pending-reply intercepts
            setattr(runner, name, value)

    def _yielded(self):
        hook, self.on_first_yield = self.on_first_yield, None
        if hook is not None:
            hook()

    def _decide(self, **_kw):
        self.decisions.append(self.audio_mode)
        self._yielded()
        return self.audio_mode, "text"

    async def _transcribe(self, path, *_providers):
        self.stt.append(path)
        self._yielded()
        return ANSWER, f'"{ANSWER}"\n[User sent audio: {path}]'

    async def _authority_reader(self, event, _source, _key, _internal):
        self.routed.append((event.message_type, self.runner._pending_event_audio_paths(event)))
        return True, "routed as a message"

    async def handle(self, event):
        with patch("hermes_cli.plugins.invoke_hook", return_value=[]):
            return await self.runner._handle_message(event)


def _upload(sender: str = ALICE, platform: Platform = Platform.SLACK) -> MessageEvent:
    source = SessionSource(platform=platform, chat_id="C1", chat_type="group", user_id=sender, thread_id="1111.2222")
    return MessageEvent(text=CAPTION, message_type=_wire_type(UPLOAD), source=source, message_id="m-upload",
                        media_urls=[CLIP], media_types=[UPLOAD["mimetype"]])


def _ask(clarify_id: str, requester: str = ALICE, *, other: bool = False):
    if not other:
        return cm.register(clarify_id, KEY, "When should we meet?", None, authority=_authority(requester))
    entry = cm.register(clarify_id, KEY, "When should we meet?", ["Monday", "Friday"], authority=_authority(requester))
    assert cm.mark_awaiting_text(clarify_id)  # tapped "Other (type answer)"
    return entry


@pytest.fixture(autouse=True)
def _clean():
    def clear():
        with cm._lock:
            cm._entries.clear()
            cm._session_index.clear()

    clear()
    yield
    clear()


# ── A1: a pending clarify is a text-only consumer, even on a native-audio model ─────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [False, True], ids=["open-ended", "other"])
async def test_native_session_requesters_recording_answers_the_clarify(other):
    h = _Harness("native")
    entry = _ask("q1", other=other)
    event = _upload()

    assert await h.handle(event) == ""

    assert entry.event.is_set() and entry.response == ANSWER
    assert h.stt == [CLIP]
    assert event.message_type == MessageType.VOICE
    assert h.routed == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("audio_mode", "seen"), [("native", (MessageType.AUDIO, [])),
                                                  ("text", (MessageType.VOICE, [CLIP]))])
async def test_another_members_recording_is_their_own_message(audio_mode, seen):
    h = _Harness(audio_mode)
    entry = _ask("q1", requester=ALICE)

    assert await h.handle(_upload(sender=BOB)) == "routed as a message"

    assert not entry.event.is_set() and cm.get_pending("q1") is entry
    assert h.stt == []
    assert h.routed == [seen]


# ── A2: the clarify captures its prompt before any await ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_question_replaced_at_the_first_yield_is_not_answered_by_the_previous_reply():
    """Claude/Sol profile. Q1 expires and Alice's next turn asks Q2 at the first yield after the message
    arrives; the transcript of her reply to Q1 must never settle Q2."""
    asked = []

    def replace_q1():
        cm.clear_session(KEY)  # Q1 timed out
        asked.append(_ask("q2"))

    h = _Harness("text", on_first_yield=replace_q1)
    _ask("q1")

    await h.handle(_upload())

    assert len(asked) == 1
    q2 = asked[0]
    assert not q2.event.is_set() and q2.response is None and cm.get_pending("q2") is q2
    assert h.stt == [CLIP]


# ── Positive controls: no clarify pending ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_without_a_clarify_an_astra_upload_stays_native():
    h = _Harness("native")
    assert await h.handle(_upload()) == "routed as a message"
    assert h.routed == [(MessageType.AUDIO, [])]
    assert h.decisions == ["native"]
    assert h.stt == []


@pytest.mark.asyncio
async def test_without_a_clarify_a_claude_upload_is_transcribed_as_live():
    h = _Harness("text")
    assert await h.handle(_upload()) == "routed as a message"
    assert h.routed == [(MessageType.VOICE, [CLIP])]
    assert h.decisions == ["text"]


# ── Unchanged: the switch and other platforms ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_switch_off_leaves_the_upload_as_upstream_types_it(monkeypatch):
    from gateway import run_inbound_native_media

    monkeypatch.setattr(run_inbound_native_media, "KC_SLACK_AUDIO_FILE_STT", False)
    h = _Harness("native")
    event = _upload()
    if event.message_type != MessageType.AUDIO:
        pytest.skip("this adapter types a Slack upload VOICE itself")
    _ask("q1")
    await h.handle(event)
    assert event.message_type == MessageType.AUDIO
    assert h.stt == []


@pytest.mark.asyncio
async def test_another_platforms_audio_file_is_not_retyped():
    h = _Harness("native")
    _ask("q1")
    event = _upload(platform=Platform.TELEGRAM)
    event.message_type = MessageType.AUDIO
    await h.handle(event)
    assert event.message_type == MessageType.AUDIO
    assert h.stt == []
