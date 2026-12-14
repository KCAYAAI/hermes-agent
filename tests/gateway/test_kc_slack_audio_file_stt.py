"""KC: a Slack audio upload the session's model does not take natively is transcribed, as before upstream #169673.

Upstream now types a Slack audio upload (not a recorded clip) as AUDIO: native audio for a model that takes it,
otherwise only a path note. KC retypes it VOICE where the event enters (cold path, after the pending-reply
intercepts, and busy path), so busy steer, queue, replay and turn preparation all see the same VOICE event as live
KC did; a clarify reply is retyped by the clarify itself (``test_kc_slack_audio_clarify_reply.py``).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

CLIP = "/tmp/kc_call_recording.mp3"
KEY = "k"


def _runner(audio_mode: str):
    """A bare runner whose audio decision is *audio_mode*; returns (runner, session state, STT mock)."""
    runner = GatewayRunner.__new__(GatewayRunner)
    state = SimpleNamespace(persistent=SimpleNamespace(native_media={}, native_image_paths=[]))
    voice = AsyncMock(
        side_effect=lambda _event, _source, text, paths: f'[The user sent a voice message: "hello from the call"]\n\n{text}')
    for name, value in (("config", GatewayConfig()), ("adapters", {}), ("_has_setup_skill", lambda: False),
                        ("_session_state", lambda _key: state), ("_peek_session_state", lambda _key: state),
                        ("_decide_media_input_modes", lambda **_kw: (audio_mode, "text")),
                        ("_enrich_inbound_voice", voice)):
        setattr(runner, name, value)
    return runner, state, voice


def _event(platform: Platform, message_type: MessageType = MessageType.AUDIO) -> MessageEvent:
    source = SessionSource(platform=platform, chat_id="D123", chat_type="dm", user_id="U1")
    return MessageEvent(text="what did they say?", message_type=message_type, source=source,
                        media_urls=[CLIP], media_types=["audio/mpeg"])


async def _prepare(runner, event) -> str:
    # The stand-in takes upstream's keywords too (host_spill=, r51): it returns the host path unchanged.
    with patch("terminal_backends.credential_files.to_agent_visible_cache_path", side_effect=lambda path, *a, **k: path):
        return await runner._prepare_inbound_message_text(event=event, source=event.source, history=[], session_key=KEY)


@pytest.mark.asyncio
async def test_slack_audio_upload_becomes_a_voice_message_when_the_model_cannot_hear_it():
    runner, _state, _voice = _runner("text")
    event = _event(Platform.SLACK)
    await runner._kc_slack_audio_upload_as_voice(event, KEY)
    assert event.message_type == MessageType.VOICE
    # The reader the clarify reply, busy steer and replay checks share now offers the clip to speech-to-text.
    assert runner._pending_event_audio_paths(event) == [CLIP]


@pytest.mark.asyncio
async def test_retyped_upload_is_transcribed_with_no_path_note():
    runner, state, voice = _runner("text")
    event = _event(Platform.SLACK)
    await runner._kc_slack_audio_upload_as_voice(event, KEY)
    result = await _prepare(runner, event)
    voice.assert_awaited_once()
    assert voice.await_args.args[3] == [CLIP]
    assert "hello from the call" in result
    assert "an audio file attachment" not in result
    assert state.persistent.native_media == {}


@pytest.mark.asyncio
async def test_slack_audio_upload_stays_native_when_the_model_takes_audio():
    runner, state, voice = _runner("native")
    event = _event(Platform.SLACK)
    await runner._kc_slack_audio_upload_as_voice(event, KEY)
    assert event.message_type == MessageType.AUDIO
    assert runner._pending_event_audio_paths(event) == []
    result = await _prepare(runner, event)
    voice.assert_not_awaited()
    assert state.persistent.native_media.get("audio") == [CLIP]
    assert "hello from the call" not in result


@pytest.mark.asyncio
async def test_other_platforms_keep_upstreams_audio_file():
    runner, _state, voice = _runner("text")
    event = _event(Platform.TELEGRAM)
    await runner._kc_slack_audio_upload_as_voice(event, KEY)
    assert event.message_type == MessageType.AUDIO
    result = await _prepare(runner, event)
    voice.assert_not_awaited()
    assert CLIP in result


@pytest.mark.asyncio
async def test_switch_off_keeps_upstreams_audio_file_on_slack(monkeypatch):
    from gateway import run_inbound_native_media

    monkeypatch.setattr(run_inbound_native_media, "KC_SLACK_AUDIO_FILE_STT", False)
    runner, _state, _voice = _runner("text")
    event = _event(Platform.SLACK)
    await runner._kc_slack_audio_upload_as_voice(event, KEY)
    assert event.message_type == MessageType.AUDIO


@pytest.mark.asyncio
async def test_a_slack_voice_clip_is_left_as_it_is():
    runner, _state, _voice = _runner("native")
    event = _event(Platform.SLACK, MessageType.VOICE)
    await runner._kc_slack_audio_upload_as_voice(event, KEY)
    assert event.message_type == MessageType.VOICE


@pytest.mark.asyncio
async def test_cold_path_decides_after_the_pending_reply_intercepts_and_before_the_authority_reads_the_event():
    """The capability decision awaits, so it runs after a pending clarify captured its prompt (the clarify
    retypes its own reply, ``test_kc_slack_audio_clarify_reply.py``) and before the authority, busy and turn
    readers, which then see the same VOICE event as live."""
    runner, _state, _voice = _runner("text")
    event = _event(Platform.SLACK)
    seen = []
    decide = runner._decide_media_input_modes

    def _decide(**kw):
        seen.append("decision")
        return decide(**kw)

    async def _intercepts(ev, _source, _key, _internal):
        seen.append(("intercepts", ev.message_type, runner._pending_event_audio_paths(ev)))
        return False, None

    async def _authority(ev, _source, _key, _internal):
        seen.append(("authority", ev.message_type, runner._pending_event_audio_paths(ev)))
        return True, None

    runner._hm_admit_event = AsyncMock(return_value=(event, event.source, False))
    runner._hm_estop_gate = lambda *_a: None
    runner._session_key_for_source = lambda _source: KEY
    runner._decide_media_input_modes = _decide
    runner._hm_pre_turn_intercepts = _intercepts
    runner._hm_authority_admission = _authority
    await runner._handle_message(event)
    assert seen == [("intercepts", MessageType.AUDIO, []), "decision", ("authority", MessageType.VOICE, [CLIP])]


@pytest.mark.asyncio
async def test_busy_path_retypes_before_steer_queue_and_clarify_read_the_event():
    runner, _state, _voice = _runner("text")
    event = _event(Platform.SLACK)
    seen = []

    def _mute_drops(ev):
        seen.append((ev.message_type, runner._pending_event_audio_paths(ev)))
        return True

    runner._is_user_authorized_for_source = lambda _source: True
    runner._admit_bot_message_for_source = lambda _source: True
    runner._admit_bot_chain = lambda _event: True
    runner._mute_drops = _mute_drops
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=True)
    assert await runner._handle_active_session_busy_message(event, KEY) is True
    assert seen == [(MessageType.VOICE, [CLIP])]
