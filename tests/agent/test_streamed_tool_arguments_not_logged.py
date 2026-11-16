"""Tool-call arguments as streamed never reach the log through the stream assembler.

A provider that streams a tool call as the model writes it (the Claude subscription plugin from 0.4.0)
hands Hermes the arguments of a call that was cut at the output cap, did not parse, or was refused
mid-call. The assembler used to pass them to the argument repair, which logs what it was given: an
80-character preview when the repair works, up to 100,000 characters when it cannot. A cut
``write_file`` put the file's content in the log.

Two rules, both tested here:
- ``finish_reason == "length"`` is not repaired at all. The turn loop never runs such a call (it re-sends
  the request: ``agent/turn_truncation.py::_retry_truncated_tool_call``), so a repair changed nothing.
- Any other finished reply is repaired exactly as before, but the assembler's repair logs the tool name
  and the length only.
The two repairs of stored history (the sanitizer at the start of an iteration, then the send path) follow the
same rule; the repair function's default is upstream's.
"""
import json
import logging

import pytest

from agent.chat_completion_helpers import _StreamingCall
from agent.message_sanitization import _repair_tool_call_arguments
from tests.agent import test_empty_tool_name_loop_dampening as loop_harness

agent_env = loop_harness.agent_env  # real AIAgent against an in-process endpoint, isolated HERMES_HOME

PRIVATE = "private customer note 4411 Elm Street"
CUT_IN_STRING = '{"path": "note.txt", "content": "' + PRIVATE          # cannot be repaired
CUT_AFTER_VALUE = '{"content": "' + PRIVATE + '", "path": "note.txt"'   # repairable by closing the object
NOT_JSON = '{"path": /srv/note.txt, "content": ' + PRIVATE + '}'         # not a prefix of valid JSON
BROKEN = {"cut inside a string": CUT_IN_STRING, "cut after a value": CUT_AFTER_VALUE, "not json": NOT_JSON}


def _accumulated(arguments):
    return {0: {"id": "call_1", "type": "function", "function": {"name": "write_file", "arguments": arguments}}}


def _assemble(raw, finish_reason, caplog):
    with caplog.at_level(logging.DEBUG):
        calls, truncated = _StreamingCall._assemble_tool_calls(_accumulated(raw), finish_reason)
    return calls[0].function, truncated


@pytest.mark.parametrize("raw", BROKEN.values(), ids=BROKEN.keys())
@pytest.mark.parametrize("finish_reason", ["length", "tool_calls", "stop", "content_filter", None])
def test_no_finish_reason_puts_streamed_arguments_in_the_log(raw, finish_reason, caplog):
    _assemble(raw, finish_reason, caplog)
    assert PRIVATE not in caplog.text and "note.txt" not in caplog.text


@pytest.mark.parametrize("raw", BROKEN.values(), ids=BROKEN.keys())
def test_a_call_cut_at_the_output_cap_is_flagged_and_kept_as_received(raw, caplog):
    function, truncated = _assemble(raw, "length", caplog)
    assert truncated is True and function.arguments == raw and function.args_repaired is False
    assert not caplog.text


@pytest.mark.parametrize("finish_reason", ["tool_calls", "stop", "content_filter"])
def test_a_finished_reply_is_repaired_as_before_and_the_warning_names_tool_and_length(finish_reason, caplog):
    # Repairable: the call the assembler returns is the one upstream's repair produces.
    function, truncated = _assemble(CUT_AFTER_VALUE, finish_reason, caplog)
    assert truncated is False and function.args_repaired is True
    assert json.loads(function.arguments) == {"content": PRIVATE, "path": "note.txt"}
    assert f"Repaired malformed tool_call arguments for write_file ({len(CUT_AFTER_VALUE)} characters)" in caplog.text
    caplog.clear()
    # Unrepairable: flagged, arguments kept as received, as before.
    function, truncated = _assemble(CUT_IN_STRING, finish_reason, caplog)
    assert truncated is True and function.arguments == CUT_IN_STRING
    assert f"Unrepairable tool_call arguments for write_file — replaced with empty object ({len(CUT_IN_STRING)} characters)" in caplog.text


def test_the_repair_result_does_not_depend_on_the_log_switch():
    for raw in (*BROKEN.values(), "", "None", '{"a": 1,}', '{"a": "x\ny"}'):
        assert _repair_tool_call_arguments(raw, "t", log_arguments=False) == _repair_tool_call_arguments(raw, "t")


def test_other_callers_of_the_repair_log_as_before(caplog):
    # Control: the function's default is upstream's log line, text included.
    with caplog.at_level(logging.WARNING):
        assert _repair_tool_call_arguments(CUT_IN_STRING, "write_file") == "{}"
    assert PRIVATE in caplog.text


@pytest.mark.parametrize("raw", BROKEN.values(), ids=BROKEN.keys())
def test_broken_arguments_kept_in_history_are_not_logged_on_the_next_send(raw, caplog):
    # Upstream leaves unrepairable arguments that end in } or ] to per-id validation, which appends the
    # call to history after its retries; the send path then repairs that copy.
    from agent.conversation_loop import _canonicalize_api_tool_calls
    messages = [{"role": "assistant", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "write_file", "arguments": raw}}]}]
    with caplog.at_level(logging.DEBUG):
        _canonicalize_api_tool_calls(messages)
    json.loads(messages[0]["tool_calls"][0]["function"]["arguments"])  # wire-valid
    assert "write_file" in caplog.text and PRIVATE not in caplog.text and "note.txt" not in caplog.text


@pytest.mark.parametrize("raw", BROKEN.values(), ids=BROKEN.keys())
def test_the_history_sanitizer_names_tool_and_length_only(raw, caplog):
    # It runs at the start of every iteration, before the send path's repair, so it meets the kept call first.
    from run_agent import AIAgent
    messages = [{"role": "assistant", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "write_file", "arguments": raw}}]}]
    with caplog.at_level(logging.DEBUG):
        assert AIAgent._sanitize_tool_call_arguments(messages) == 1
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert PRIVATE not in caplog.text and "note.txt" not in caplog.text
    assert "function=write_file" in caplog.text and f"{len(raw)} characters" in caplog.text


def test_a_broken_call_kept_beside_a_good_read_is_not_logged_by_the_turn(agent_env, tmp_path, monkeypatch, caplog):
    # The whole turn: the good read runs, the broken call is staged in history, the next iteration repairs it.
    agent, handler = agent_env
    monkeypatch.setenv("HOME", str(tmp_path))
    agent._disable_streaming = agent._disable_streaming_seed = True
    target = tmp_path / "a.txt"
    target.write_text("sibling-read-ok\n")
    handler.response_queue.append(loop_harness._batch_tc_resp([
        ("read_file", json.dumps({"path": str(target)})), ("read_file", NOT_JSON)]))
    handler.response_queue.append(loop_harness._text_resp("done"))
    with caplog.at_level(logging.INFO):
        result = agent.run_conversation("read both", conversation_history=[], task_id="t")
    assert result["final_response"] == "done"
    # The path under test ran: the good read executed and the broken call reached the sanitizer. A retry of the
    # whole answer would also end in "done", without either.
    assert any("sibling-read-ok" in str(m.get("content")) for m in result["messages"] if m.get("role") == "tool")
    assert f"function=read_file, {len(NOT_JSON)} characters" in caplog.text
    assert PRIVATE not in caplog.text and "/srv/note.txt" not in caplog.text


def test_valid_arguments_pass_through_untouched_and_unlogged(caplog):
    function, truncated = _assemble('{"path": "a.py"}', "length", caplog)
    assert truncated is False and function.arguments == '{"path": "a.py"}' and not caplog.text
