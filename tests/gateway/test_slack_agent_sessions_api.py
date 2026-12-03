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

    # KC: the working line must always clear. Slack moves a session to processing on its own
    # (chat.startStream, a refresh that landed after we gave up on it), so the adapter's
    # memory of "last sent active" is not proof the thread shows active. Only a repeated
    # processing refresh is skipped; there is no delayed re-clear (r40 pass 2: a timer cannot
    # tell the next turn's card-only or other-workspace-keyed activity from an idle thread).

    @pytest.mark.asyncio
    async def test_second_clear_is_sent_even_right_after_the_first(self):
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._app.client.agents_sessions_setStatus = AsyncMock()
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        # Slack flips the session back to processing here (late refresh / stream start);
        # the turn's final bounded stop must still reach Slack.
        await a.stop_typing("C123", metadata=meta)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["processing", "active", "active"]

    @pytest.mark.asyncio
    async def test_suspended_is_sent_even_when_last_sent_was_suspended(self):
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
        assert statuses == ["processing", "suspended", "suspended"]

    @pytest.mark.asyncio
    async def test_abandoned_refresh_does_not_suppress_the_next_clear(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        gate = asyncio.Event()
        calls = []

        async def _set_status(**kw):
            calls.append(kw["status"])
            if len(calls) == 3:
                await gate.wait()  # the next turn's first refresh hangs; the caller gives up on it

        a._app.client.agents_sessions_setStatus = _set_status
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await a.send_typing("C123", metadata=meta)
        # That processing write may still land at Slack: the clear that follows must go out.
        await a.stop_typing("C123", metadata=meta)
        assert calls == ["processing", "active", "processing", "active"]

    # r40 pass 1 review findings (Fable 5.2, Astra 6.2): the candidate's delayed re-clear wrote
    # active over a running turn. These pin that a finished turn's clear never fires later.

    @pytest.mark.asyncio
    async def test_no_later_clear_over_a_turn_keyed_with_its_workspace(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._STATUS_SETTLE_DELAYS_S = (0.05,)  # pass 1's knob; inert once the settle is gone
        a._app.client.agents_sessions_setStatus = AsyncMock()
        # A background-process receipt clears the thread with no workspace in its metadata...
        await a.stop_typing("C123", metadata={"thread_id": "parent_ts"})
        # ...then the person's next turn in that thread tracks it under its workspace.
        await a.send_typing("C123", metadata={"thread_id": "parent_ts", "slack_team_id": "T1"})
        await asyncio.sleep(0.2)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["active", "processing"]

    @pytest.mark.asyncio
    async def test_no_later_clear_over_a_card_only_turn(self):
        import asyncio
        _slack_mod._AGENT_SESSIONS_SUPPORTED = True
        a = self._adapter()
        a._STATUS_SETTLE_DELAYS_S = (0.05,)
        a._app.client.agents_sessions_setStatus = AsyncMock()
        meta = {"thread_id": "parent_ts"}
        await a.send_typing("C123", metadata=meta)
        await a.stop_typing("C123", metadata=meta)
        # The next turn opens only a native card (chat.startStream sets processing at Slack) and
        # never calls send_typing: nothing in the adapter may write active over it later.
        await asyncio.sleep(0.2)
        statuses = [c.kwargs["status"] for c in a._app.client.agents_sessions_setStatus.call_args_list]
        assert statuses == ["processing", "active"]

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
        # As on live: a rejected pause does not make the resume send a second processing, which
        # a turn-end cancel could otherwise leave landing after the final clear.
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
