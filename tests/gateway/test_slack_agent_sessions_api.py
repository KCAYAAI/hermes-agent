"""Slack adapter routing onto the slack-sdk Agent Sessions API (agents.sessions.*)."""

import itertools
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
    """Fail instead of hanging when a write never finishes (live cancelled it); pytest-timeout is
    not a project dependency."""
    import asyncio
    import functools

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        async with asyncio.timeout(5):
            return await fn(*args, **kwargs)
    return wrapper


class TestStatusWritesInOrder:
    """KC: a status write that may already be at Slack is never cancelled; later writes for the
    thread (the turn's clear included) are sent after Slack answered it, so the repeat cache is
    right and the clear is not skipped. Live cancelled it and could leave the thread "working"."""

    MD = {"thread_id": "parent_ts"}
    KEY = ("", "C123", "parent_ts")

    def _adapter(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        config = PlatformConfig(enabled=True, token="***")
        a = SlackAdapter(config)
        a._app = MagicMock()
        a._app.client = AsyncMock()
        return a

    def _slack(self, a):
        """Slack as seen from outside: ``sent`` is the order requests left the adapter (each one
        lands); ``hold`` makes the next processing write wait until released."""
        import asyncio
        state = {"sent": [], "answered": [], "hold": None}

        async def _set_status(**kw):
            state["sent"].append(kw["status"])
            gate = state["hold"] if kw["status"] == "processing" else None
            if gate is not None:
                state["hold"] = None
                await gate.wait()
            state["answered"].append(kw["status"])
            return {"ok": True}

        a._app.client.agents_sessions_setStatus = AsyncMock(side_effect=_set_status)
        state["new_gate"] = asyncio.Event
        return state

    async def _mid_turn_clear(self, a):
        await a.send_typing("C123", metadata=self.MD)  # processing
        await a.stop_typing("C123", metadata=self.MD)  # e.g. a streamed reply's commit clears
        await a.send_typing("C123", metadata=self.MD)  # the turn keeps working

    @staticmethod
    async def _ticks(n=5):
        import asyncio
        for _ in range(n):
            await asyncio.sleep(0)

    @pytest.mark.asyncio
    @_bounded
    async def test_a_refresh_the_typing_loop_gives_up_on_is_answered_before_the_clear(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        await a.send_typing("C123", metadata=self.MD)
        await a.stop_typing("C123", metadata=self.MD)
        gate = asyncio.Event()
        slack["hold"] = gate
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):  # base._keep_typing bounds each refresh
                await a.send_typing("C123", metadata=self.MD)
        clear = asyncio.ensure_future(a.stop_typing("C123", metadata=self.MD))
        await self._ticks()
        gate.set()
        await clear
        await self._ticks()
        assert slack["sent"] == ["processing", "active", "processing", "active"]
        assert slack["answered"][-2:] == ["processing", "active"]

    @pytest.mark.asyncio
    @_bounded
    async def test_the_turns_clear_does_not_cancel_a_refresh_already_sent(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        await a.send_typing("C123", metadata=self.MD)
        await a.stop_typing("C123", metadata=self.MD)
        gate = asyncio.Event()
        slack["hold"] = gate
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=self.MD))
        await self._ticks()
        clear = asyncio.ensure_future(a.stop_typing("C123", metadata=self.MD))
        await self._ticks()
        gate.set()
        await asyncio.gather(refresh, clear)
        await self._ticks()
        assert slack["sent"][-2:] == ["processing", "active"]
        assert slack["answered"][-2:] == ["processing", "active"]

    @pytest.mark.asyncio
    @_bounded
    async def test_a_cancelled_caller_does_not_cancel_its_write(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        caller = asyncio.ensure_future(a.send_typing("C123", metadata=self.MD))
        await self._ticks()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        gate.set()
        await self._ticks(10)
        assert slack["answered"] == ["processing"]
        assert a._agent_session_states[self.KEY][0] == "processing"

    @pytest.mark.asyncio
    @_bounded
    async def test_writes_reach_slack_in_issue_order_across_turns(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        await self._mid_turn_clear(a)
        await a.stop_typing("C123", metadata=self.MD)
        gate = asyncio.Event()
        slack["hold"] = gate
        late = asyncio.ensure_future(a.send_typing("C123", metadata=self.MD))  # turn A, slow
        await self._ticks()
        a._STATUS_CALLER_WAIT_S = 0.01
        await a.stop_typing("C123", metadata=self.MD)  # A's clear: the caller stops waiting
        next_turn = asyncio.ensure_future(a.send_typing("C123", metadata=self.MD))  # turn B
        await self._ticks()
        assert slack["sent"][-1] == "processing"  # nothing passed the slow write
        gate.set()
        await asyncio.gather(late, next_turn)
        await self._ticks(10)
        assert slack["sent"][-3:] == ["processing", "active", "processing"]

    @pytest.mark.asyncio
    @_bounded
    async def test_the_caller_waits_a_bounded_time_and_the_clear_still_goes_out(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        a._STATUS_CALLER_WAIT_S = 0.02
        await a.send_typing("C123", metadata=self.MD)  # returns while Slack hangs
        async with asyncio.timeout(1):
            await a.stop_typing("C123", metadata=self.MD)
        assert slack["sent"] == ["processing"]
        gate.set()
        await self._ticks(10)
        assert slack["sent"] == ["processing", "active"]

    @pytest.mark.asyncio
    @_bounded
    async def test_identical_queued_writes_join_one_write(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        a._STATUS_CALLER_WAIT_S = 0.01
        await a.send_typing("C123", metadata=self.MD)
        await a.stop_typing("C123", metadata=self.MD)
        for _ in range(5):
            await a.stop_typing("C123", metadata=self.MD)
            await a.send_typing("C123", metadata=self.MD)
        await a.send_typing("C123", metadata=self.MD)
        # one in flight, then the queue alternates clear/processing; repeats joined the tail
        queued = [w.status for w in a._status_writes[self.KEY]]
        assert all(x != y for x, y in itertools.pairwise(queued))
        gate.set()
        await self._ticks(40)
        assert not a._status_writes
        assert slack["sent"][-1] == "processing"

    @pytest.mark.asyncio
    @_bounded
    async def test_a_pause_scheduled_before_the_clear_is_still_dropped(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=self.MD))
        await self._ticks()
        generation = a._status_generation(self.KEY)
        pause = asyncio.ensure_future(a._set_thread_status(
            "C123", "", "parent_ts", "suspended", "suspended", generation=generation))
        await self._ticks()
        clear = asyncio.ensure_future(a.stop_typing("C123", metadata=self.MD))
        await self._ticks()
        gate.set()
        await asyncio.gather(refresh, pause, clear)
        await self._ticks()
        assert slack["sent"] == ["processing", "active"]

    @pytest.mark.asyncio
    @_bounded
    async def test_a_stream_start_waits_for_the_threads_earlier_status_writes(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        order = []
        gate = asyncio.Event()
        slack["hold"] = gate
        a._STATUS_CALLER_WAIT_S = 0.01
        await a.send_typing("C123", metadata=self.MD)  # slow
        await a.stop_typing("C123", metadata=self.MD)  # the previous turn's clear, queued

        async def _start(**kw):
            order.append(("start", list(slack["sent"])))
            return {"ok": True, "ts": "1.0"}

        client = MagicMock()
        client.chat_startStream = AsyncMock(side_effect=_start)
        start = asyncio.ensure_future(a._start_stream(client, self.KEY, 1, "hi", {}))
        await self._ticks()
        assert order == []
        gate.set()
        await start
        assert order == [("start", ["processing", "active"])]

    @pytest.mark.asyncio
    @_bounded
    async def test_a_stream_start_waits_a_bounded_time(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        slack["hold"] = asyncio.Event()  # never released
        a._STATUS_CALLER_WAIT_S = 0.01
        a._STATUS_SETTLE_BEFORE_STREAM_S = 0.05
        await a.send_typing("C123", metadata=self.MD)
        client = MagicMock()
        client.chat_startStream = AsyncMock(return_value={"ok": True, "ts": "1.0"})
        async with asyncio.timeout(1):
            await a._start_stream(client, self.KEY, 1, "hi", {})
        client.chat_startStream.assert_awaited_once()
        await a._drain_status_writes(0.01)

    @pytest.mark.asyncio
    @_bounded
    async def test_disconnect_drain_cancels_a_hung_write(self):
        import asyncio
        a = self._adapter()
        slack = self._slack(a)
        slack["hold"] = asyncio.Event()  # never released
        a._STATUS_CALLER_WAIT_S = 0.01
        await a.send_typing("C123", metadata=self.MD)
        task = a._status_writes[self.KEY][0].task
        await a._drain_status_writes(0.02)
        assert task.cancelled()
        assert not a._status_writes

    @pytest.mark.asyncio
    @_bounded
    async def test_a_slow_write_is_logged_with_ids_only(self, caplog):
        import asyncio
        import logging
        a = self._adapter()
        slack = self._slack(a)
        gate = asyncio.Event()
        slack["hold"] = gate
        a._STATUS_SLOW_WRITE_S = 0.0
        caplog.set_level(logging.INFO)
        writer = asyncio.ensure_future(a.send_typing("C123", metadata=self.MD))
        await self._ticks()
        gate.set()
        await writer
        assert "thread status set took" in caplog.text
        assert "channel=C123 thread=parent_ts" in caplog.text

    @pytest.mark.asyncio
    @_bounded
    async def test_repeats_are_still_skipped_as_on_live(self):
        a = self._adapter()
        slack = self._slack(a)
        await a.send_typing("C123", metadata=self.MD)
        await a.send_typing("C123", metadata=self.MD)
        await a.stop_typing("C123", metadata=self.MD)
        await a.stop_typing("C123", metadata=self.MD)
        await self._ticks()
        assert slack["sent"] == ["processing", "active"]
