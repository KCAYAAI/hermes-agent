"""A bare silence marker stays silent once the serving bot already posted in the same Slack thread.

Agents often answer through a script (kc-slack-workflows, the Web API, ``hermes send``) and then end
the turn with ``[SILENT]`` so the thread does not get the answer twice. The gateway never saw that
post, so it sent "The model returned only a silence marker..." (brief:
kc-hermes-slack/docs/briefs/silence-after-tool-post.md). Slack reports the post back as an own-bot
message event; Bolt's self-event filter acks it before any listener runs, so the adapter records it
in its ``before_authorize`` middleware and the gateway asks the answering adapter at the silence seam.
"""
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from tests.gateway.test_active_turn_recovery import _close_store_handles, _db_runner, _entry_for
from tests.gateway.test_gateway_silence_tokens import _runner
from tests.gateway.test_slack_ignore_other_user_mentions import (  # adapter, _redirect_cache: fixtures
    BOT_USER_ID, CHANNEL_ID, _redirect_cache, adapter,
)
import plugins.platforms.slack.adapter as _slack_mod

THREAD = "1700000000.000100"
OTHER_PROFILE_BOT = "U_OTHER_PROFILE_BOT"
DM_CHANNEL = "D0001"


def _slack_source(*, chat_id=CHANNEL_ID, chat_type="group", thread_id=THREAD):
    return SessionSource(platform=Platform.SLACK, chat_id=chat_id, chat_type=chat_type,
                         user_id="U_HUMAN", thread_id=thread_id)


def _human_event(source):
    return MessageEvent(text="can you post the checkout?", source=source, message_id="1700000001.000200",
                        reply_expected=None)


def _own_post_body(*, user=BOT_USER_ID, channel=CHANNEL_ID, thread_ts=THREAD, ts=None, subtype=None):
    """The Events API / Socket Mode envelope Slack sends for a bot-token ``chat.postMessage``."""
    event = {"type": "message", "channel": channel, "user": user, "bot_id": "B_SELF", "text": "Checkout posted.",
             "ts": ts or f"{time.time():.6f}", "thread_ts": thread_ts}
    if subtype:
        event["subtype"] = subtype
    return {"type": "event_callback", "team_id": "T1", "event": event}


def _gateway(monkeypatch, tmp_path, slack, *, post=None, store=None):
    """A runner whose answering adapter is ``slack``; ``post`` is delivered by Slack mid-turn."""
    runner = _runner(monkeypatch, tmp_path)
    if store is not None:
        runner.session_store = store
    delivery = SimpleNamespace(send=AsyncMock(), own_post_in_thread_since=slack.own_post_in_thread_since)
    runner._delivery_adapter_for = lambda _source: delivery

    def finish(result):
        async def run_agent(**_kwargs):
            if post is not None:
                slack._note_own_bot_post(post())
            return result
        runner._run_agent = AsyncMock(side_effect=run_agent)
    return runner, delivery, finish


def _silent_result(**changes):
    return {"final_response": "[SILENT]", "failed": False, "api_calls": 3, "messages": [], **changes}


def _turn_sends(delivery):
    """Turn output the gateway sent itself (the unrelated "no home channel" nag is not one)."""
    return [c.args[1] for c in delivery.send.await_args_list if "home channel" not in str(c.args[1])]


def _warning():
    from gateway.run_turn import _unexpected_silence_reply
    return _unexpected_silence_reply()


@pytest.mark.asyncio
async def test_same_thread_post_mid_turn_keeps_the_marker_silent(monkeypatch, tmp_path, adapter, caplog):
    source = _slack_source()
    runner, delivery, finish = _gateway(monkeypatch, tmp_path, adapter, post=lambda: _own_post_body())
    finish(_silent_result())
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        response = await runner._handle_message_with_agent(_human_event(source), source, "lane", 1)
    assert not response
    assert _turn_sends(delivery) == []
    lines = [r.getMessage() for r in caplog.records if "already posted in this thread" in r.getMessage()]
    assert len(lines) == 1
    assert "session=sess-silent" in lines[0] and f"chat={CHANNEL_ID}" in lines[0]
    assert all("silence marker rejected" not in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("post", [
    lambda: _own_post_body(thread_ts="1700000000.999999"),
    lambda: _own_post_body(channel="C_SOMEWHERE_ELSE"),
    lambda: _own_post_body(user=OTHER_PROFILE_BOT),
    lambda: _own_post_body(ts=f"{time.time() - 600:.6f}"),
    lambda: _own_post_body(thread_ts=None),
], ids=["other-thread", "other-channel", "other-profile-bot", "posted-before-turn", "top-level-post"])
async def test_posts_that_do_not_answer_this_turn_keep_the_warning(monkeypatch, tmp_path, adapter, post):
    source = _slack_source()
    runner, _, finish = _gateway(monkeypatch, tmp_path, adapter, post=post)
    finish(_silent_result())
    assert await runner._handle_message_with_agent(_human_event(source), source, "lane", 1) == _warning()


@pytest.mark.asyncio
async def test_no_post_keeps_the_warning(monkeypatch, tmp_path, adapter):
    source = _slack_source()
    runner, _, finish = _gateway(monkeypatch, tmp_path, adapter)
    finish(_silent_result())
    assert await runner._handle_message_with_agent(_human_event(source), source, "lane", 1) == _warning()


@pytest.mark.asyncio
async def test_dm_keeps_the_warning_after_a_mid_turn_post(monkeypatch, tmp_path, adapter):
    source = _slack_source(chat_id=DM_CHANNEL, chat_type="dm")
    runner, _, finish = _gateway(monkeypatch, tmp_path, adapter,
                                 post=lambda: _own_post_body(channel=DM_CHANNEL))
    finish(_silent_result(final_response="NO_REPLY"))
    assert await runner._handle_message_with_agent(_human_event(source), source, "lane", 1) == _warning()


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [{"failed": True}, {"interrupted": True}, {"partial": True}],
                         ids=["failed", "interrupted", "partial"])
async def test_unhealthy_turns_keep_the_warning_after_a_mid_turn_post(monkeypatch, tmp_path, adapter, changes):
    source = _slack_source()
    runner, _, finish = _gateway(monkeypatch, tmp_path, adapter, post=lambda: _own_post_body())
    finish(_silent_result(**changes))
    response = await runner._handle_message_with_agent(_human_event(source), source, "lane", 1)
    assert response
    if not changes.get("failed"):
        assert response == _warning()


@pytest.mark.asyncio
async def test_gateway_own_thread_messages_do_not_count(monkeypatch, tmp_path, adapter):
    """Tool-progress / interim messages the gateway itself sent are not an answer from a tool."""
    source = _slack_source()
    ts = f"{time.time():.6f}"
    adapter._bot_message_ts.add(ts)  # what SlackAdapter.send() records for its own post
    runner, _, finish = _gateway(monkeypatch, tmp_path, adapter, post=lambda: _own_post_body(ts=ts))
    finish(_silent_result())
    assert await runner._handle_message_with_agent(_human_event(source), source, "lane", 1) == _warning()


@pytest.mark.asyncio
async def test_normal_reply_is_delivered_once(monkeypatch, tmp_path, adapter):
    source = _slack_source()
    runner, delivery, finish = _gateway(monkeypatch, tmp_path, adapter, post=lambda: _own_post_body())
    finish(_silent_result(final_response="Checkout is posted above."))
    assert await runner._handle_message_with_agent(_human_event(source), source, "lane", 1) == (
        "Checkout is posted above.")
    assert _turn_sends(delivery) == []  # the caller delivers the returned text, once


@pytest.mark.asyncio
@pytest.mark.parametrize("posted", [True, False], ids=["posted", "not-posted"])
async def test_crash_recovery_reads_the_live_verdict(monkeypatch, tmp_path, adapter, posted):
    from gateway.delivery_ledger import sweep_recoverable
    source = _slack_source()
    _, store = _db_runner(tmp_path)
    runner, _, finish = _gateway(monkeypatch, tmp_path, adapter, store=store,
                                 post=(lambda: _own_post_body()) if posted else None)
    finish(_silent_result(agent_persisted=False))
    try:
        # Finish the real turn, then crash before the adapter sends or clears the turn token.
        await runner._handle_message_with_agent(_human_event(source), source, store._generate_session_key(source), 1)
        _close_store_handles(store)
        recovered, store = _db_runner(tmp_path)
        assert await recovered._recover_unclean_sessions() == (0, 0 if posted else 1)
        assert bool(sweep_recoverable(deliverable_platforms={"slack"})) is not posted
        assert _entry_for(store, source).active_turn_token is None
    finally:
        _close_store_handles(store)


# --- adapter record ------------------------------------------------------------------------------


def test_record_matches_only_the_serving_bot_and_the_exact_thread(adapter):
    adapter._team_bot_user_ids = {"T2": "U_BOT_TEAM2"}
    since = time.time() - 1
    adapter._note_own_bot_post(_own_post_body(user=OTHER_PROFILE_BOT))
    adapter._note_own_bot_post(_own_post_body(user="U_HUMAN"))
    assert adapter.own_post_in_thread_since(CHANNEL_ID, THREAD, since) is False
    adapter._note_own_bot_post(_own_post_body(user="U_BOT_TEAM2"))  # same app, another workspace
    assert adapter.own_post_in_thread_since(CHANNEL_ID, THREAD, since) is True
    assert adapter.own_post_in_thread_since(CHANNEL_ID, "1700000000.999999", since) is False
    assert adapter.own_post_in_thread_since(CHANNEL_ID, THREAD, time.time() + 60) is False


@pytest.mark.parametrize("body", [
    {"type": "event_callback", "event": {"type": "reaction_added", "user": BOT_USER_ID, "ts": "9.9"}},
    _own_post_body(subtype="message_changed"),
    _own_post_body(subtype="message_deleted"),
    {"type": "block_actions", "user": {"id": BOT_USER_ID}},
    None,
], ids=["reaction", "edit", "delete", "interaction", "no-body"])
def test_non_post_events_are_not_recorded(adapter, body):
    adapter._note_own_bot_post(body)
    assert adapter.own_post_in_thread_since(CHANNEL_ID, THREAD, 0) is False


def test_record_is_bounded_and_expires(adapter, monkeypatch):
    now = time.time()
    for i in range(adapter._OWN_THREAD_POSTS_MAX + 50):
        adapter._note_own_bot_post(_own_post_body(thread_ts=f"1600000000.{i:06d}", ts=f"{now:.6f}"))
    assert len(adapter._own_thread_posts) <= adapter._OWN_THREAD_POSTS_MAX
    adapter._note_own_bot_post(_own_post_body(ts=f"{now:.6f}"))
    monkeypatch.setattr(_slack_mod.time, "time", lambda: now + adapter._OWN_THREAD_POST_TTL_S + 1)
    adapter._note_own_bot_post(_own_post_body(thread_ts="1700000000.555555"))
    assert adapter.own_post_in_thread_since(CHANNEL_ID, THREAD, now - 1) is False


@pytest.mark.asyncio
async def test_bolt_acks_self_events_before_listeners_so_the_middleware_records_them(adapter):
    """Bolt's IgnoringSelfEvents drops the bot's own message before any listener runs; only the
    adapter's ``before_authorize`` middleware sees it (real slack-bolt objects)."""
    async_app_mod = pytest.importorskip("slack_bolt.async_app")
    if not isinstance(getattr(async_app_mod, "AsyncApp", None), type) or not hasattr(async_app_mod, "__file__"):
        pytest.skip("real slack-bolt is not installed")
    import asyncio
    from slack_bolt.authorization import AuthorizeResult
    from slack_bolt.request.async_request import AsyncBoltRequest

    async def authorize(**_kwargs):
        return AuthorizeResult(enterprise_id=None, team_id="T1", bot_user_id=BOT_USER_ID, bot_id="B_SELF",
                               bot_token="xoxb-fake")

    app = async_app_mod.AsyncApp(
        authorize=authorize, signing_secret="secret", request_verification_enabled=False,
        before_authorize=_slack_mod._slack_per_request_proxy_middleware(None, adapter._note_own_bot_post))
    seen = []

    @app.event("message")
    async def _listener(event):
        seen.append(event["ts"])

    since = time.time() - 1
    await app.async_dispatch(AsyncBoltRequest(body=_own_post_body(), mode="socket_mode"))
    await asyncio.sleep(0.2)
    assert seen == []  # the listener (and so _handle_slack_message) never sees it
    assert adapter.own_post_in_thread_since(CHANNEL_ID, THREAD, since) is True
