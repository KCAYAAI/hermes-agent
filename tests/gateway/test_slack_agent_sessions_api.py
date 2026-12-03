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

    # KC: a clear is skipped as a repeat only when the adapter knows what Slack shows. A
    # "processing" write that got no answer (the typing loop gave up on it, or it failed) may
    # still reach Slack after the turn's clear, so for a while after it every clear goes out.
    # Otherwise repeats are skipped as on live: an extra clear from a finished turn can land on
    # the next turn's working line (r40 review passes 1 and 2).

    @staticmethod
    def _abandon_refresh_then_clear(a, calls):
        import asyncio

        gate = asyncio.Event()

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing" and calls.count("processing") == 2:
                await gate.wait()  # this refresh hangs; its caller gives up on it

        a._app.client.agents_sessions_setStatus = _set_status
        return gate

    @pytest.mark.asyncio
    async def test_every_clear_goes_out_after_an_abandoned_refresh(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []
        self._abandon_refresh_then_clear(a, calls)
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        a._agent_session_states.clear()  # the next refresh is due
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await a.send_typing("C123", metadata=meta)
        # That processing request may still land at Slack after any one clear: the turn's
        # later clears (the final bounded stop) must go out too, not be skipped as repeats.
        await a.stop_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["processing", "processing", "active", "active"]

    @pytest.mark.asyncio
    async def test_a_failed_refresh_also_keeps_clears_going_out(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                raise TimeoutError("no answer")  # the request may have reached Slack

        a._app.client.agents_sessions_setStatus = _set_status
        meta = {"thread_id": "parent_ts"}
        await a.stop_typing("C123", metadata=meta)
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["active", "processing", "active", "active"]

    @pytest.mark.asyncio
    async def test_clears_go_back_to_skipping_repeats_once_the_window_ends(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if kw["status"] == "processing":
                raise TimeoutError("no answer")

        a._app.client.agents_sessions_setStatus = _set_status
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        key = next(iter(a._status_unconfirmed))
        a._status_unconfirmed[key] = 0.0  # the window has passed
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["processing", "active"]

    @pytest.mark.asyncio
    async def test_a_repeated_clear_is_skipped_as_on_live(self):
        # Pass 2 blocker: a finished turn's repeated clear landed on the next turn's card.
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["processing", "active"]

    @pytest.mark.asyncio
    async def test_a_repeated_pause_is_skipped_as_on_live(self):
        # Pass 2 blocker: a second pause in one thread also re-suspended a sibling thread.
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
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
        # A background-process receipt clears the thread with no workspace in its metadata...
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        # ...then the person's next turn in that thread tracks it under its workspace.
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
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        await asyncio.to_thread(a.pause_typing_for_chat, "C123")
        for _ in range(20):
            await asyncio.sleep(0.01)
        await asyncio.to_thread(a.resume_typing_for_chat, "C123")
        for _ in range(20):
            await asyncio.sleep(0.01)
        # As on live: a rejected pause does not make the resume send a second processing.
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
