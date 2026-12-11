"""skill_manage must not make every other skill lookup wait.

- ``_find_skill`` read the frontmatter of every skill it walked past before it reached the
  folder-name match (up to every SKILL.md in the tree, on every walk of every write); it now reads
  frontmatter only when no folder or categorized name matched.
- Every successful write still retires the shared lookup index, as live does (Astra r47 pass 3: a
  managed body patch can change which skills a name means). The rebuild that follows runs in a
  child process in the gateway (test_skills_tool_lookup_subprocess.py), so it no longer stalls.
"""

import json
from contextlib import contextmanager
from unittest.mock import patch

import pytest

import tools.skill_manager_tool as smt
import tools.skills_tool as st


@contextmanager
def _roots(*dirs):
    with patch("tools.skills_tool.SKILLS_DIR", dirs[0]), \
         patch("agent.skill_utils.get_all_skills_dirs", return_value=list(dirs)):
        yield


def _skill(root, rel, fm_name=None, body="Step 1: Do the thing."):
    d = root.joinpath(*rel.split("/"))
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {fm_name or d.name}\ndescription: A test skill.\n---\n\n# T\n\n{body}\n",
        encoding="utf-8")
    return d


@pytest.fixture
def frontmatter_reads(monkeypatch):
    calls = []
    real = smt._read_frontmatter_name

    def counting(skill_md):
        calls.append(skill_md)
        return real(skill_md)

    monkeypatch.setattr(smt, "_read_frontmatter_name", counting)
    return calls


# --- _find_skill: folder names first, frontmatter only on a miss ---------------------------------

def test_a_folder_name_match_reads_no_frontmatter(tmp_path, frontmatter_reads):
    for i in range(30):
        _skill(tmp_path, f"cat{i % 3}/filler-{i:02d}")
    target = _skill(tmp_path, "zzz/target")
    with _roots(tmp_path):
        assert smt._find_skill("target") == {"path": target}
    assert frontmatter_reads == []


def test_a_categorized_match_reads_no_frontmatter(tmp_path, frontmatter_reads):
    for i in range(10):
        _skill(tmp_path, f"cat/filler-{i}")
    target = _skill(tmp_path, "zzz/target")
    with _roots(tmp_path):
        assert smt._find_skill("zzz/target") == {"path": target}
    assert frontmatter_reads == []


def test_a_folder_name_in_a_later_root_still_beats_a_display_name_in_an_earlier_one(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    _skill(first, "cat/other-folder", fm_name="wanted")
    wanted = _skill(second, "cat/wanted")
    with _roots(first, second):
        assert smt._find_skill("wanted") == {"path": wanted}


def test_a_display_name_is_still_found_when_no_folder_matches(tmp_path):
    _skill(tmp_path, "cat/filler")
    shown = _skill(tmp_path, "cat/folder-name", fm_name="display-name")
    with _roots(tmp_path):
        assert smt._find_skill("display-name") == {"path": shown}


def test_an_ambiguous_display_name_still_resolves_to_nothing(tmp_path):
    _skill(tmp_path, "a/one", fm_name="shared")
    _skill(tmp_path, "b/two", fm_name="shared")
    with _roots(tmp_path):
        assert smt._find_skill("shared") is None


# --- _record_success: every successful write retires the lookup index ----------------------------

def _join_refreshes():
    import threading
    for t in threading.enumerate():
        if t.name == "skill-lookup-refresh":
            t.join(timeout=30)


@pytest.fixture(autouse=True)
def _fresh_index():
    _join_refreshes()
    st.clear_skills_cache()
    st._SKILL_LOOKUP_INDEX.clear()
    st._SKILL_LOOKUP_REFRESH.clear()
    yield
    _join_refreshes()
    st._SKILL_LOOKUP_INDEX.clear()
    st._SKILL_LOOKUP_REFRESH.clear()


def _view(name):
    return json.loads(st.skill_view(name))


@pytest.fixture
def home_root():
    """The hermetic profile's real skills root: skill_manage and skill_view both resolve it unpatched."""
    from hermes_constants import get_hermes_home
    root = get_hermes_home() / "skills"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def skill_tree(home_root):
    d = _skill(home_root, "cat/test-skill")
    (d / "references").mkdir()
    (d / "references" / "notes.md").write_text("old note\n", encoding="utf-8")
    assert _view("test-skill")["success"] is True  # publish the index, as a busy gateway always has
    _join_refreshes()
    return d


def _ok(raw):
    result = json.loads(raw)
    assert result.get("success"), result
    return result


def _generation_moved(call):
    before = st._LOOKUP_GENERATION
    _ok(call())
    return st._LOOKUP_GENERATION != before


_REWRITE = "---\nname: test-skill\ndescription: Rewritten.\n---\n\n# T\n\nNew body.\n"


@pytest.mark.parametrize("kwargs", [
    pytest.param(dict(action="patch", old_string="Do the thing.", new_string="Do it now."), id="body-patch"),
    pytest.param(dict(action="patch", content=_REWRITE), id="full-rewrite"),
    pytest.param(dict(action="edit", content=_REWRITE), id="legacy-edit"),
    pytest.param(dict(action="patch", file_path="references/notes.md", old_string="old note",
                      new_string="new note"), id="supporting-file-patch"),
    pytest.param(dict(action="patch", old_string="name: test-skill", new_string="name: renamed-skill"),
                 id="rename"),
    pytest.param(dict(action="patch", file_path="SKILL.md", old_string="Do the thing.",
                      new_string="Do it now."), id="explicit-skill-md"),
    pytest.param(dict(action="write_file", file_path="references/added.md", file_content="added\n"),
                 id="write-file"),
    pytest.param(dict(action="remove_file", file_path="references/notes.md"), id="remove-file"),
    pytest.param(dict(action="delete"), id="delete"),
])
def test_every_successful_write_retires_the_index(skill_tree, kwargs):
    assert _generation_moved(lambda: smt.skill_manage(name="test-skill", **kwargs))


def test_a_create_retires_the_index(skill_tree):
    content = "---\nname: brand-new\ndescription: New.\n---\n\n# N\n\nBody.\n"
    assert _generation_moved(lambda: smt.skill_manage(
        action="create", name="brand-new", content=content, category="cat"))


def test_a_batch_body_patch_retires_the_index(skill_tree):
    """Background review writes arrive in the operations shape (Fable r47 pass 3)."""
    assert _generation_moved(lambda: smt.skill_manage(action="", name="", operations=[
        {"action": "patch", "name": "test-skill", "old_string": "Do the thing.", "new_string": "Do it now."}]))


def test_a_body_patch_is_visible_to_the_next_lookup(skill_tree):
    _ok(smt.skill_manage(action="patch", name="test-skill",
                         old_string="Do the thing.", new_string="Do it now."))
    assert "Do it now." in _view("test-skill")["content"]


def test_a_rolled_back_batch_retires_the_index_after_restoring(skill_tree, monkeypatch):
    """A lookup can rebuild between an op's clear and the rollback; the restored names must not be
    served from that index (Fable r47 pass 3, predates r47)."""
    import tools.skill_manager_batch as smb
    restored_at = []
    real_restore = smb._restore_snapshot

    def restore(*a, **k):
        result = real_restore(*a, **k)
        restored_at.append(st._LOOKUP_GENERATION)
        return result

    monkeypatch.setattr(smb, "_restore_snapshot", restore)
    result = json.loads(smt.skill_manage(action="", name="", operations=[
        {"action": "patch", "name": "test-skill", "old_string": "Do the thing.", "new_string": "Do it now."},
        {"action": "patch", "name": "test-skill", "old_string": "no such text", "new_string": "x"}]))
    assert result.get("success") is not True
    assert "Do the thing." in (skill_tree / "SKILL.md").read_text(encoding="utf-8")
    assert restored_at and st._LOOKUP_GENERATION != restored_at[-1]


# --- Astra r47 pass-1 findings: each must expose a new name collision as live does -------------

@pytest.fixture
def collision_tree(home_root):
    a = _skill(home_root, "cat/a-skill", fm_name="old-name")
    _skill(home_root, "cat/b-skill", fm_name="shared")
    (a / "references").mkdir()
    (a / "references" / "notes.md").write_text("note\n", encoding="utf-8")
    assert _view("shared")["success"] is True
    _join_refreshes()
    return a


def _shared_is_refused(*holders):
    from agent.skill_utils import AMBIGUOUS_SKILL_PREFIX
    view = _view("shared")
    assert view["success"] is False and view["error"].startswith(AMBIGUOUS_SKILL_PREFIX), view
    for holder in holders:
        assert any(str(holder) in m for m in view.get("matches", [])), (holder, view)
    return True


@pytest.mark.parametrize("action", ["patch", "edit"])
def test_full_rewrite_with_ignored_file_path_exposes_new_collision(collision_tree, action):
    content = "---\nname: shared\ndescription: A test skill.\n---\n\n# T\n\nBody.\n"
    _ok(smt.skill_manage(action=action, name="a-skill", content=content, file_path="references/notes.md"))
    assert "name: shared" in (collision_tree / "SKILL.md").read_text(encoding="utf-8")
    assert _shared_is_refused(collision_tree)


def test_patch_to_regular_file_backing_skill_md_exposes_new_collision(collision_tree):
    source = collision_tree / "references" / "source.md"
    source.write_text((collision_tree / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8")
    (collision_tree / "SKILL.md").unlink()
    (collision_tree / "SKILL.md").symlink_to("references/source.md")
    assert _view("old-name")["success"] is True
    _join_refreshes()
    _ok(smt.skill_manage(action="patch", name="a-skill", file_path="references/source.md",
                         old_string="name: old-name", new_string="name: shared"))
    assert _shared_is_refused()


def test_rejected_absolute_patch_target_is_never_opened(skill_tree, tmp_path, monkeypatch):
    outside = tmp_path / "outside" / "SKILL.md"
    outside.parent.mkdir()
    outside.write_text("---\nname: outside\ndescription: d\n---\nbody\n", encoding="utf-8")
    opened = []
    real_index_name, real_read = st._frontmatter_name, smt._read_frontmatter_name
    monkeypatch.setattr(st, "_frontmatter_name", lambda p: opened.append(str(p)) or real_index_name(p))
    monkeypatch.setattr(smt, "_read_frontmatter_name", lambda p: opened.append(str(p)) or real_read(p))
    result = json.loads(smt.skill_manage(action="patch", name="test-skill", file_path=str(outside),
                                         old_string="body", new_string="changed"))
    assert result.get("success") is not True
    assert str(outside) not in opened
    assert "body" in outside.read_text(encoding="utf-8")


def test_body_patch_after_external_rename_exposes_collision_to_writer(collision_tree, monkeypatch):
    skill_md = collision_tree / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8").replace("name: old-name", "name: shared"),
                        encoding="utf-8")  # a rename outside skill_manage (another process)
    monkeypatch.setattr(st, "_refresh_in_background", lambda key: None)  # no refresh lands first
    _ok(smt.skill_manage(action="patch", name="a-skill", old_string="Do the thing.", new_string="Do it now."))
    assert _shared_is_refused()


def test_identical_copies_that_a_managed_patch_makes_different_collide(home_root, monkeypatch):
    """Astra r47 pass 3: a byte-identical deeper copy ranks below the original, so the name still
    resolves; a managed body patch makes them different skills, and the next lookup must refuse."""
    a = _skill(home_root, "cat/a", fm_name="shared")
    assert _view("shared")["success"] is True
    _join_refreshes()
    b = home_root / "cat" / "nested" / "b"
    b.mkdir(parents=True)
    (b / "SKILL.md").write_bytes((a / "SKILL.md").read_bytes())
    monkeypatch.setattr(st, "_refresh_in_background", lambda key: None)  # no refresh lands first
    _ok(smt.skill_manage(action="patch", name="a", old_string="Do the thing.", new_string="Do it now."))
    assert _shared_is_refused(a, b)


def test_a_batch_full_rewrite_exposes_a_new_collision(collision_tree):
    content = "---\nname: shared\ndescription: A test skill.\n---\n\n# T\n\nBody.\n"
    _ok(smt.skill_manage(action="", name="", operations=[
        {"action": "patch", "name": "a-skill", "content": content}]))
    assert _shared_is_refused(collision_tree)
