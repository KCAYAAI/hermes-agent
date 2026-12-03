"""Slack adapter routing onto the slack-sdk Agent Sessions API (agents.sessions.*)."""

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

    # KC: status writes belong to the turn that made them. A turn's typing metadata carries its own
    # token (``status_metadata_for_turn``). Only the turn whose "processing" write got no answer may
    # send a repeated clear (that write may still reach Slack after the turn's first clear); every
    # other repeat is skipped as on live. After a turn's own clear, its own refreshes are dropped.
    # r40 review passes 1-3: an extra clear from a finished turn lands on the next turn's line.

    @staticmethod
    def _turn_meta(a, token, **extra):
        return a.status_metadata_for_turn("C123", token, {"thread_id": "parent_ts", **extra})

    @pytest.mark.asyncio
    async def test_turn_metadata_carries_the_turn_token_without_mutating_the_input(self):
        a = self._adapter()
        base = {"thread_id": "parent_ts"}
        meta = a.status_metadata_for_turn("C123", "m1", base)
        assert meta["_kc_status_turn"] == "m1" and meta["thread_id"] == "parent_ts"
        assert "_kc_status_turn" not in base
        assert a.status_metadata_for_turn("C123", "m1", None) is None

    @pytest.mark.asyncio
    async def test_every_own_clear_goes_out_after_an_abandoned_refresh(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls, gate = [], asyncio.Event()

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing" and calls.count("processing") == 2:
                await gate.wait()  # this refresh hangs; its caller gives up on it

        a._app.client.agents_sessions_setStatus = _set_status
        meta = self._turn_meta(a, "m1")
        await a.send_typing("C123", metadata=meta)
        a._agent_session_states.clear()  # the next refresh is due
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await a.send_typing("C123", metadata=meta)
        # That processing request may still land after any one clear: the turn's later clears
        # (the final bounded stop) go out too instead of being skipped as repeats.
        await a.stop_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["processing", "processing", "active", "active"]

    @pytest.mark.asyncio
    async def test_a_refresh_cancelled_by_the_turns_clear_also_forces_its_clears(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls, gate = [], asyncio.Event()

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                await gate.wait()

        a._app.client.agents_sessions_setStatus = _set_status
        meta = self._turn_meta(a, "m1")
        a._agent_session_states[("", "C123", "parent_ts")] = ("active", __import__("time").monotonic())
        refresh = asyncio.ensure_future(a.send_typing("C123", metadata=meta))
        await asyncio.sleep(0.02)  # in flight
        await a.stop_typing("C123", metadata=meta)  # cancels the in-flight refresh
        await a.stop_typing("C123", metadata=meta)
        refresh.cancel()
        assert calls == ["processing", "active", "active"]

    @pytest.mark.asyncio
    async def test_a_failed_refresh_also_keeps_own_clears_going_out(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                raise TimeoutError("no answer")  # the request may have reached Slack

        a._app.client.agents_sessions_setStatus = _set_status
        meta = self._turn_meta(a, "m1")
        await a.stop_typing("C123", metadata=self._turn_meta(a, "m0"))
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["active", "processing", "active", "active"]

    @pytest.mark.asyncio
    async def test_a_rejected_refresh_does_not_force_clears(self):
        class _Answered(Exception):  # slack_sdk's SlackApiError shape: the answer rides on it
            response = {"ok": False, "error": "ratelimited"}

        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                raise _Answered("rejected")

        a._app.client.agents_sessions_setStatus = _set_status
        meta = self._turn_meta(a, "m1")
        await a.stop_typing("C123", metadata=self._turn_meta(a, "m0"))
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        # Slack answered: the write did not land, so the repeated clear is skipped as on live.
        assert calls == ["active", "processing"]

    @pytest.mark.asyncio
    async def test_an_unowned_clear_is_never_forced(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                raise TimeoutError("no answer")

        a._app.client.agents_sessions_setStatus = _set_status
        await a.stop_typing("C123", metadata=self._turn_meta(a, "m0"))
        await a.send_typing("C123", metadata=self._turn_meta(a, "m1"))
        # A post or a background receipt in the thread carries no turn token: live's skip.
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        assert calls == ["active", "processing"]

    @pytest.mark.asyncio
    async def test_a_card_start_takes_the_thread_from_the_finishing_turn(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                raise TimeoutError("no answer")

        a._app.client.agents_sessions_setStatus = _set_status
        meta = self._turn_meta(a, "m1")
        await a.stop_typing("C123", metadata=self._turn_meta(a, "m0"))
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        a._revoke_status_marks("C123", "parent_ts")  # a card started in the thread
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["active", "processing", "active"]

    @pytest.mark.asyncio
    async def test_a_forced_clear_does_not_restart_the_repeat_clock(self):
        import time
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()

        async def _set_status(**kw):
            if kw["status"] == "processing":
                raise TimeoutError("no answer")

        a._app.client.agents_sessions_setStatus = _set_status
        key = ("", "C123", "parent_ts")
        old = time.monotonic() - 40
        a._agent_session_states[key] = ("active", old)
        meta = self._turn_meta(a, "m1")
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        # As on live, a later clear still sees the active from 40 s ago (it goes out at 60 s).
        assert a._agent_session_states[key] == ("active", old)

    @pytest.mark.asyncio
    async def test_a_turn_sends_no_processing_after_its_own_clear(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls, gate = [], asyncio.Event()

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "active" and calls.count("active") == 1:
                await gate.wait()  # the turn's clear is slow

        a._app.client.agents_sessions_setStatus = _set_status
        meta = self._turn_meta(a, "m1")
        clear = asyncio.ensure_future(a.stop_typing("C123", metadata=meta))
        await asyncio.sleep(0.02)
        tick = asyncio.ensure_future(a.send_typing("C123", metadata=meta))  # queues on the lock
        await asyncio.sleep(0.02)
        gate.set()
        await clear
        await tick
        assert calls == ["active"]
        await a.send_typing("C123", metadata=self._turn_meta(a, "m2"))  # the next turn
        assert calls == ["active", "processing"]

    @pytest.mark.asyncio
    async def test_a_repeated_clear_is_skipped_as_on_live(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        meta = self._turn_meta(a, "m1")
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["processing", "active"]

    @pytest.mark.asyncio
    async def test_a_repeated_pause_is_skipped_as_on_live(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        await a.send_typing("C123", metadata=self._turn_meta(a, "m1"))
        for _ in range(2):
            await asyncio.to_thread(a.pause_typing_for_chat, "C123")
            for _ in range(20):
                await asyncio.sleep(0.01)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["processing", "suspended"]

    @pytest.mark.asyncio
    async def test_no_later_clear_over_a_turn_keyed_with_its_workspace(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        await a.send_typing("C123", metadata={"thread_id": "parent_ts", "slack_team_id": "T1"})
        await asyncio.sleep(0.2)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["active", "processing"]

    @pytest.mark.asyncio
    async def test_failed_pause_keeps_the_last_sent_processing(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "suspended":
                raise RuntimeError("rejected")

        a._app.client.agents_sessions_setStatus = _set_status
        await a.send_typing("C123", metadata=self._turn_meta(a, "m1"))
        await asyncio.to_thread(a.pause_typing_for_chat, "C123")
        for _ in range(20):
            await asyncio.sleep(0.01)
        await asyncio.to_thread(a.resume_typing_for_chat, "C123")
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert calls == ["processing", "suspended"]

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
