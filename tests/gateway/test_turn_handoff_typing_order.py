"""KC: a turn that hands its session to a queued follow-up finishes its typing stops before the
follow-up starts. On Slack one status is shared per bot per thread, so a stop from the finished
turn that lands after the follow-up began clears the follow-up's working line. The follow-up's
task is still created at the handoff (as before), so a cancel of the finished turn cannot drop it,
and the finished turn keeps every stop attempt it had before.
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


def _sk():
    return build_session_key(SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm"))


def _adapter(log, *, slow_final_stop=None):
    adapter = _StubAdapter(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
    adapter._send_with_retry = AsyncMock(return_value=None)
    original_stop = adapter._stop_typing_refresh

    async def recording_stop(chat_id, typing_task, *args, **kwargs):
        text = kwargs["event"].text if kwargs.get("event") is not None else None
        log.append(("stop", text, kwargs.get("stop_attempts")))
        if slow_final_stop is not None and text == "M1" and kwargs.get("stop_attempts") == 1:
            await slow_final_stop.wait()
        return await original_stop(chat_id, typing_task, *args, **kwargs)

    adapter._stop_typing_refresh = recording_stop
    return adapter


def _handler(log, first_started, release_first, second_done):
    async def handler(event):
        log.append(("start", event.text))
        if event.text == "M1":
            first_started.set()
            await release_first.wait()
        else:
            second_done.set()
        return "done"
    return handler


@pytest.mark.asyncio
async def test_the_follow_up_starts_after_every_stop_of_the_finished_turn():
    log = []
    adapter = _adapter(log)
    first_started, release_first, second_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    adapter._message_handler = _handler(log, first_started, release_first, second_done)
    try:
        await adapter.handle_message(_event("M1"))
        await asyncio.wait_for(first_started.wait(), timeout=5.0)
        adapter._pending_messages[_sk()] = _event("M2")
        release_first.set()
        await asyncio.wait_for(second_done.wait(), timeout=5.0)
    finally:
        release_first.set()
        await adapter.cancel_background_tasks()

    start_m2 = log.index(("start", "M2"))
    m1_stops = [i for i, e in enumerate(log) if e[0] == "stop" and e[1] == "M1"]
    assert m1_stops and max(m1_stops) < start_m2, log
    # Every stop attempt the finished turn made before: two refresh stops and the final bounded stop.
    assert [log[i] for i in m1_stops] == [("stop", "M1", None), ("stop", "M1", None), ("stop", "M1", 1)], log


@pytest.mark.asyncio
async def test_a_cancel_during_the_finished_turns_stops_does_not_drop_the_follow_up():
    log = []
    slow = asyncio.Event()
    adapter = _adapter(log, slow_final_stop=slow)
    first_started, release_first, second_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    adapter._message_handler = _handler(log, first_started, release_first, second_done)
    try:
        await adapter.handle_message(_event("M1"))
        await asyncio.wait_for(first_started.wait(), timeout=5.0)
        first_task = adapter._session_tasks[_sk()]
        adapter._pending_messages[_sk()] = _event("M2")
        release_first.set()
        for _ in range(200):
            if ("stop", "M1", 1) in log:
                break
            await asyncio.sleep(0.01)
        assert ("stop", "M1", 1) in log, log
        first_task.cancel()  # shutdown or /stop while the finished turn is still clearing
        await asyncio.wait_for(second_done.wait(), timeout=5.0)
    finally:
        slow.set()
        release_first.set()
        await adapter.cancel_background_tasks()
    assert ("start", "M2") in log
