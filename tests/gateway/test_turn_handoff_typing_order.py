"""KC: a turn that hands its session to a queued follow-up writes no typing status after the
handoff. Its stops run before the follow-up's drain task is spawned; a stop from the finished
turn after that lands on the follow-up's working line (Slack: one status per bot per thread).
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key


class _StubAdapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def send(self, chat_id, text, **kwargs):
        return None

    async def get_chat_info(self, chat_id):
        return {}


def _event(text):
    return MessageEvent(
        text=text, message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm"))


@pytest.mark.asyncio
async def test_finished_turn_stops_typing_only_before_the_handoff():
    adapter = _StubAdapter(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
    adapter._send_with_retry = AsyncMock(return_value=None)
    sk = build_session_key(SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm"))
    log = []
    first_started, release_first, second_done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handler(event):
        log.append(("start", event.text))
        if event.text == "M1":
            first_started.set()
            await release_first.wait()
        else:
            second_done.set()
        return "done"

    adapter._message_handler = handler
    original_stop = adapter._stop_typing_refresh

    async def recording_stop(chat_id, typing_task, *args, **kwargs):
        log.append(("stop", kwargs["event"].text, kwargs.get("stop_attempts")))
        return await original_stop(chat_id, typing_task, *args, **kwargs)

    adapter._stop_typing_refresh = recording_stop
    original_spawn = adapter._spawn_drain_task

    def recording_spawn(pending_event, session_key, *args, **kwargs):
        log.append(("handoff", pending_event.text))
        return original_spawn(pending_event, session_key, *args, **kwargs)

    adapter._spawn_drain_task = recording_spawn
    try:
        await adapter.handle_message(_event("M1"))
        await asyncio.wait_for(first_started.wait(), timeout=5.0)
        adapter._pending_messages[sk] = _event("M2")
        release_first.set()
        await asyncio.wait_for(second_done.wait(), timeout=5.0)
        for _ in range(50):
            await asyncio.sleep(0.01)
    finally:
        release_first.set()
        await adapter.cancel_background_tasks()

    handoff = log.index(("handoff", "M2"))
    m1_stops = [i for i, e in enumerate(log) if e[0] == "stop" and e[1] == "M1"]
    assert m1_stops and max(m1_stops) < handoff, log
    # The final bounded stop (after the post-delivery callback) still runs, before the handoff.
    assert ("stop", "M1", 1) in log[:handoff], log
