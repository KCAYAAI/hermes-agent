"""KC: two upstream features stay off: the note about changed memory, and ``skills repair-official --restore``."""
import io
from types import SimpleNamespace

from agent import memory_delta
from agent.system_prompt import invalidate_system_prompt
from agent.turn_context import substitute_api_content
from hermes_constants import get_hermes_home
from rich.console import Console

from hermes_cli.skills_hub import do_repair_official
from tests.agent.test_memory_delta import KEPT, PORT, chat


def test_an_open_chat_gets_only_what_the_user_typed(chat):
    chat.save(PORT, KEPT)
    assert chat.send("one") == "one"
    chat.save("Staging uses port 9090")
    assert chat.send("two") == "two"
    assert all("api_content" not in row or row["api_content"] == row["content"] for row in chat.stored())


def test_a_repair_with_restore_changes_no_file(tmp_path, monkeypatch):
    skills, official = get_hermes_home() / "skills", tmp_path / "optional/widget"
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(tmp_path / "optional"))
    for folder, body in ((official, "official"), (skills / "widget", "my edit")):
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(f"---\nname: widget\ndescription: demo\n---\n{body}\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in skills.rglob("*") if path.is_file()}
    out = io.StringIO()
    console = Console(file=out, width=200)
    assert do_repair_official("widget", restore=True, skip_confirm=True, console=console) is False  # exits non-zero
    assert "turned off" in out.getvalue()
    assert {path: path.read_bytes() for path in skills.rglob("*") if path.is_file()} == before


def test_text_that_looks_like_a_note_is_replayed_as_it_was_sent():
    sent = "Fictional example only:\n\n" + memory_delta._HEAD + '\nAdded to memory: "Port 9090"'
    row = {"role": "user", "content": [{"type": "text", "text": "Hello"}], "api_content": sent}
    agent = SimpleNamespace()
    memory_delta.drop_superseded_notes(agent, [row])
    assert row["api_content"] == sent and memory_delta.without_memory_note(sent) == sent
    substitute_api_content(row)
    assert row["content"] == sent


def test_a_memory_folder_that_cannot_be_opened_does_not_fail_the_prompt_rebuild():
    def load_from_disk():
        raise FileExistsError("memories")

    agent = SimpleNamespace(_cached_system_prompt="old", _memory_store=SimpleNamespace(load_from_disk=load_from_disk))
    invalidate_system_prompt(agent)
    assert agent._cached_system_prompt is None
