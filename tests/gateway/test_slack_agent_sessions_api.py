"""Slack adapter routing onto the slack-sdk Agent Sessions API (agents.sessions.*)."""

import asyncio
import functools
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from tests.gateway.test_slack import SlackAdapter, _slack_mod


@pytest.fixture(autouse=True)
def _pin_legacy_assistant_threads_api():
    """Pin the SDK capability probe to the legacy assistant.threads API and
    restore it afterwards, so tests that flip the cached flag on don't leak."""
    prev = _slack_mod._AGENT_SESSIONS_SUPPORTED
    _slack_mod._AGENT_SESSIONS_SUPPORTED = False
    yield
    _slack_mod._AGENT_SESSIONS_SUPPORTED = prev


class TestAgentSessionsApiRouting:
    """slack-sdk 3.44.0 Agent Sessions API (assistant_view deprecation Feb 2027).

    When the installed slack-sdk ships agents.sessions.* typed methods, status
    and title calls route through them; older SDKs keep using the legacy
    assistant.threads.* methods (compat bridge on Slack's side).
    """

    def _adapter(self):
        config = PlatformConfig(enabled=True, token="xoxb-fake-token")
        a = SlackAdapter(config)
        a._app = MagicMock()
        a._app.client = AsyncMock()
        return a

    @pytest.mark.asyncio
    async def test_typing_uses_agent_sessions_when_supported(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})  # refresh: no rewrite
        # agents.sessions.setStatus takes lifecycle enums only, never status prose.
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C123",
            thread_ts="parent_ts",
            status="processing",
        )
        a._app.client.assistant_threads_setStatus.assert_not_called()


    @pytest.mark.asyncio
    async def test_stop_typing_clears_via_agent_sessions(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        a._app.client.agents_sessions_setStatus.reset_mock()
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        a._app.client.agents_sessions_setStatus.assert_called_once_with(
            channel_id="C123",
            thread_ts="parent_ts",
            status="active",
        )
        a._app.client.assistant_threads_setStatus.assert_not_called()

    @pytest.mark.asyncio
    async def test_waiting_on_user_sets_suspended_then_processing(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        # Clarify/approval pause is called from the agent thread.
        await asyncio.to_thread(a.pause_typing_for_chat, "C123")
        for _ in range(20):
            await asyncio.sleep(0.01)
        await asyncio.to_thread(a.resume_typing_for_chat, "C123")
        for _ in range(20):
            await asyncio.sleep(0.01)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["processing", "suspended", "processing"]

    @pytest.mark.asyncio
    async def test_pause_is_noop_on_legacy_assistant_api(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = False
        a = self._adapter()
        a._app.client.assistant_threads_setStatus = AsyncMock()
        await a.send_typing("C123", metadata={"thread_id": "parent_ts"})
        await asyncio.to_thread(a.pause_typing_for_chat, "C123")
        for _ in range(10):
            await asyncio.sleep(0.01)
        assert [c.kwargs["status"] for c in a._app.client.assistant_threads_setStatus.call_args_list] == [
            "is thinking..."]

    @pytest.mark.asyncio
    async def test_thread_title_uses_agents_sessions_rename(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a.config.extra["assistant_thread_titles"] = True
        a._app.client.agents_sessions_rename = AsyncMock()
        a._app.client.assistant_threads_setTitle = AsyncMock()
        await a._set_assistant_thread_title("D123", "171234.0001", "Summarize the incident")
        a._app.client.agents_sessions_rename.assert_called_once_with(
            channel_id="D123",
            thread_ts="171234.0001",
            title="Summarize the incident",
        )
        a._app.client.assistant_threads_setTitle.assert_not_called()


def _bounded(fn):
    """Fail instead of hanging when a write never finishes; pytest-timeout is not a dependency."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        async with asyncio.timeout(5):
            return await fn(*args, **kwargs)
    return wrapper


async def _ticks(n=8):
    for _ in range(n):
        await asyncio.sleep(0)


class TestStatusWriteOwnership:
    """KC: a turn's clear never cancels its OWN status write once the request may be at Slack; it
    goes out after Slack answered it, so the repeat cache is right and the clear is not skipped
    (live could leave the thread "working" for an hour). Every other conflict keeps live's
    cancel-and-skip, and no write is added."""

    KEY = ("", "C123", "parent_ts")

    def _adapter(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = SlackAdapter(PlatformConfig(enabled=True, token="***"))
        a._app = MagicMock()
        a._app.client = AsyncMock()
        return a

    @staticmethod
    def _md(a, turn):
        return a.status_metadata_for_turn("C123", turn, {"thread_id": "parent_ts"})

    @staticmethod
    def _slack(a, reject=()):
        """``sent``: requests in the order they left the adapter (each one lands at Slack);
        ``answered``: requests Slack answered. ``hold`` holds the next processing write."""
        state = {"sent": [], "answered": [], "hold": None, "reject": list(reject)}

        async def _set_status(**kw):
            state["sent"].append(kw["status"])
            gate = state["hold"] if kw["status"] == "processing" else None
            if gate is not None:
                state["hold"] = None
                await gate.wait()
            if state["reject"] and state["reject"][0] == kw["status"]:
                state["reject"].pop(0)
                raise RuntimeError("ratelimited")
            state["answered"].append(kw["status"])
            return {"ok": True}

        a._app.client.agents_sessions_setStatus = AsyncMock(side_effect=_set_status)
        return state

    async def _working_after_a_mid_turn_clear(self, a, md):
        await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)  # e.g. a streamed reply's commit
        await a.send_typing("C123", metadata=md)

    def test_metadata_is_tagged_with_the_turn_without_mutating_it(self):
        a = self._adapter()
        md = {"thread_id": "parent_ts"}
        tagged = a.status_metadata_for_turn("C123", "171.1", md)
        assert tagged["thread_id"] == "parent_ts" and tagged != md and "_kc_status_turn" not in md
        assert a.status_metadata_for_turn("C123", "", md) is md

    @pytest.mark.asyncio
    @_bounded
    async def test_the_incident_a_refresh_the_typing_loop_gave_up_on_then_the_turns_clear(self):
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "T1")
        await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)  # cache: active
        gate = asyncio.Event()
        slack["hold"] = gate
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):  # base._keep_typing bounds each refresh
                await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)  # queued behind the refresh: returns at once
        assert slack["sent"] == ["processing", "active", "processing"]
        gate.set()
        await _ticks()
        assert slack["sent"] == ["processing", "active", "processing", "active"]
        await a.stop_typing("C123", metadata=md)  # the final bounded stop: a real repeat now
        await _ticks()
        assert slack["sent"][-1] == "active" and len(slack["sent"]) == 4

    @pytest.mark.asyncio
    @_bounded
    async def test_the_turns_clear_does_not_cancel_its_own_refresh_in_flight(self):
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "T1")
        await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        gate = asyncio.Event()
        slack["hold"] = gate
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata=md)
        gate.set()
        await refresh
        await _ticks()
        assert slack["answered"] == ["processing", "active", "processing", "active"]

    @pytest.mark.asyncio
    @_bounded
    async def test_a_clear_from_no_turn_cancels_and_skips_as_on_live(self):
        """A receipt post's stop has no turn: live's cancel, then judged by the cache."""
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "T2")
        await self._working_after_a_mid_turn_clear(a, md)
        await a.stop_typing("C123", metadata=md)
        gate = asyncio.Event()
        slack["hold"] = gate
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})  # no turn
        await refresh
        gate.set()
        await _ticks()
        assert "processing" not in slack["answered"][-1:]
        assert slack["sent"][-1] == "processing"  # cancelled; the clear was skipped (cache: active)

    @pytest.mark.asyncio
    @_bounded
    async def test_a_clear_from_another_turn_cancels_and_skips_as_on_live(self):
        a = self._adapter()
        slack = self._slack(a)
        await self._working_after_a_mid_turn_clear(a, self._md(a, "A"))
        await a.stop_typing("C123", metadata=self._md(a, "A"))
        gate = asyncio.Event()
        slack["hold"] = gate
        b_refresh = asyncio.ensure_future(a.send_typing("C123", metadata=self._md(a, "B")))
        await _ticks()
        await a.stop_typing("C123", metadata=self._md(a, "A"))  # A's late stop after the handoff
        await b_refresh
        gate.set()
        await _ticks()
        assert slack["sent"][-1] == "processing"  # B's request is out; A's clear skipped as on live

    @pytest.mark.asyncio
    @_bounded
    async def test_a_cancelled_caller_does_not_cancel_a_sent_write(self):
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        caller = asyncio.ensure_future(a.send_typing("C123", metadata=self._md(a, "T1")))
        await _ticks()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        gate.set()
        await _ticks()
        assert slack["answered"] == ["processing"]
        assert a._agent_session_states[self.KEY][0] == "processing"

    @pytest.mark.asyncio
    @_bounded
    async def test_a_caller_cancelled_before_its_write_started_sends_nothing(self):
        a = self._adapter()
        slack = self._slack(a)
        caller = asyncio.ensure_future(a.send_typing("C123", metadata=self._md(a, "T1")))
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        await _ticks()
        assert slack["sent"] == []
        assert not a._status_writes

    @pytest.mark.asyncio
    @_bounded
    async def test_queued_clears_are_separate_retries(self):
        a = self._adapter()
        slack = self._slack(a, reject=["active"])
        md = self._md(a, "T1")
        await a.send_typing("C123", metadata=md)
        gate = asyncio.Event()
        slack["hold"] = gate
        a._agent_session_states.clear()
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        gate.set()
        await refresh
        await _ticks(20)
        assert slack["sent"][-3:] == ["processing", "active", "active"]  # rejected, then the retry
        assert slack["answered"][-1] == "active"

    @pytest.mark.asyncio
    @_bounded
    async def test_identical_queued_refreshes_join(self):
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "T1")
        gate = asyncio.Event()
        slack["hold"] = gate
        first = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata=md)
        for _ in range(5):
            await a.send_typing("C123", metadata=md)
        assert [bool(w.status) for w in a._status_writes[self.KEY]] == [True, False, True]
        gate.set()
        await first
        await _ticks(20)
        assert not a._status_writes

    @pytest.mark.asyncio
    @_bounded
    async def test_a_stream_start_drops_a_clear_queued_before_it(self):
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "A")
        await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        gate = asyncio.Event()
        slack["hold"] = gate
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata=md)  # A's clear, queued behind A's slow refresh
        client = MagicMock()
        client.chat_startStream = AsyncMock(return_value={"ok": True, "ts": "1.0"})
        await a._start_stream(client, self.KEY, 1, "hi", {})  # the next turn's stream: no wait
        client.chat_startStream.assert_awaited_once()
        gate.set()
        await refresh
        await _ticks()
        assert slack["sent"][-1] == "processing"  # A's older clear did not end the stream's line
        await a.stop_typing("C123", metadata=self._md(a, "B"))  # a clear after the start goes out
        await _ticks()
        assert slack["sent"][-1] == "active"

    @pytest.mark.asyncio
    @_bounded
    async def test_a_failed_stream_start_sends_the_clear_it_dropped(self):
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "A")
        await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        gate = asyncio.Event()
        slack["hold"] = gate
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata=md)
        client = MagicMock()

        async def _start(**kw):
            gate.set()
            await _ticks()
            raise RuntimeError("no")

        client.chat_startStream = AsyncMock(side_effect=_start)
        with pytest.raises(RuntimeError):
            await a._start_stream(client, self.KEY, 1, "hi", {})
        await refresh
        await _ticks()
        assert slack["sent"][-1] == "active"

    @pytest.mark.asyncio
    @_bounded
    async def test_disconnect_sends_a_clear_queued_behind_its_turns_unanswered_write(self):
        """As live at that moment: the write ahead is cancelled and the clear is judged by the cache
        (here an older processing, so it goes out)."""
        import time
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "T1")
        await a.send_typing("C123", metadata=md)
        a._agent_session_states[self.KEY] = ("processing", time.monotonic() - 120)  # due for a refresh
        slack["hold"] = asyncio.Event()  # never answered
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=md))
        await _ticks()
        await a.stop_typing("C123", metadata=md)
        a._STATUS_DISCONNECT_DRAIN_S = 0.5
        await a._drain_status_writes()
        await refresh
        assert slack["sent"][-2:] == ["processing", "active"]
        assert not a._status_writes

    @pytest.mark.asyncio
    @_bounded
    async def test_a_resume_carries_the_tracked_turn(self):
        a = self._adapter()
        self._slack(a)
        await a.send_typing("C123", metadata=self._md(a, "T1"))
        assert a._active_status_threads[self.KEY]["turn"] == "T1"

    @pytest.mark.asyncio
    @_bounded
    async def test_a_slow_write_is_logged_with_ids_only(self, caplog):
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        a._STATUS_SLOW_WRITE_S = 0.0
        caplog.set_level(logging.INFO)
        writer = asyncio.ensure_future(a.send_typing("C123", metadata=self._md(a, "T1")))
        await _ticks()
        gate.set()
        await writer
        assert "thread status set took" in caplog.text
        assert "channel=C123 thread=parent_ts" in caplog.text

    @pytest.mark.asyncio
    @_bounded
    async def test_a_busy_thread_keeps_its_lock_through_eviction(self):
        a = self._adapter()
        slack = self._slack(a)
        a._ACTIVE_STATUS_THREADS_MAX = 2
        slack["hold"] = asyncio.Event()
        busy = asyncio.ensure_future(a.send_typing("C123", metadata=self._md(a, "T1")))
        await _ticks()
        lock = a._status_write_locks[self.KEY]
        for ts in ("9.1", "9.2", "9.3"):
            a._status_write_lock(("", "C9", ts))
        assert a._status_write_locks[self.KEY] is lock
        await a._drain_status_writes()
        busy.cancel()

    @pytest.mark.asyncio
    @_bounded
    async def test_repeats_are_still_skipped_as_on_live(self):
        a = self._adapter()
        slack = self._slack(a)
        md = self._md(a, "T1")
        await a.send_typing("C123", metadata=md)
        await a.send_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        await a.stop_typing("C123", metadata=md)
        await _ticks()
        assert slack["sent"] == ["processing", "active"]
