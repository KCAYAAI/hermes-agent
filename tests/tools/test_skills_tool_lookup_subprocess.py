"""In the gateway the lookup index is built in a child process.

The gateway is one Python process serving every profile. A build makes thousands of system calls,
and each one waits for the GIL again, so a 1 s build took about 5 minutes under load. The child
does the walk and hands back the finished maps; any failure falls back to the in-process build.
"""

import errno
import logging
import os
import subprocess

import pytest

import tools.skills_tool as st


def _skill(root, rel, fm_name=None):
    d = root.joinpath(*rel.split("/"))
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {fm_name or d.name}\ndescription: d\n---\nbody\n",
                                encoding="utf-8")
    return d


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "skills"
    _skill(root, "cat/alpha")
    _skill(root, "cat/renamed-dir", fm_name="beta")
    _skill(root, "pkg")
    (root / "pkg" / "references").mkdir()
    (root / "pkg" / "references" / "ref.md").write_text("ref\n", encoding="utf-8")
    (root / "flat.md").write_text("# flat\n", encoding="utf-8")
    (root / "linked").symlink_to(root / "cat", target_is_directory=True)
    return str(root)


_FIELDS = ("signature", "stats", "skill_mds", "root_skill", "by_folder", "by_frontmatter",
           "by_filename", "linked_dirs", "plain")


def _fields(index):
    return {name: getattr(index, name) for name in _FIELDS}


@pytest.fixture
def in_gateway(monkeypatch):
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.delenv("HERMES_SKILL_LOOKUP_SUBPROCESS", raising=False)


def test_the_child_build_equals_the_in_process_build(tree, in_gateway, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_LOOKUP_SUBPROCESS", "0")
    local = st._build_lookup_index(tree)
    monkeypatch.delenv("HERMES_SKILL_LOOKUP_SUBPROCESS")
    spawned = []
    real_run = subprocess.run
    monkeypatch.setattr(st.subprocess, "run", lambda *a, **k: spawned.append(a) or real_run(*a, **k))
    # The parent's walk must not run: a silent fallback would make this test pass without the child.
    monkeypatch.setattr(st, "_build_lookup_fields", lambda key: pytest.fail("built in-process"))
    child = st._build_lookup_index(tree)
    assert len(spawned) == 1
    assert _fields(child) == _fields(local)
    # Types survive the trip: the signature is compared with == against a fresh in-process walk.
    monkeypatch.undo()
    assert st._index_is_current(tree, child)


def test_a_process_relative_link_keeps_the_build_in_process(tmp_path, in_gateway, monkeypatch):
    """A child does not hold the gateway's descriptors: a SKILL.md reached through /proc/self/fd/N
    reads as nothing there. The child must hand such a tree back to the in-process walk."""
    root = tmp_path / "skills"
    (root / "cat" / "fd-skill").mkdir(parents=True)
    doc = tmp_path / "outside.md"
    doc.write_text("---\nname: display-only\ndescription: d\n---\nbody\n", encoding="utf-8")
    fd = os.open(doc, os.O_RDONLY)
    try:
        (root / "cat" / "fd-skill" / "SKILL.md").symlink_to(f"/proc/self/fd/{fd}")
        monkeypatch.setenv("HERMES_SKILL_LOOKUP_SUBPROCESS", "0")
        local = st._build_lookup_index(str(root))
        assert "display-only" in local.by_frontmatter
        monkeypatch.delenv("HERMES_SKILL_LOOKUP_SUBPROCESS")
        child = st._build_lookup_index(str(root))
        assert _fields(child) == _fields(local)
    finally:
        os.close(fd)


def test_a_child_failure_does_not_log_its_stderr(tree, in_gateway, monkeypatch, caplog):
    monkeypatch.setattr(st.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 3, b"", b"Traceback ... PRIVATE-DETAIL-FROM-CHILD"))
    with caplog.at_level(logging.WARNING, logger=st.logger.name):
        st._build_lookup_index(tree)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "exited 3" in text
    assert "PRIVATE-DETAIL" not in text


def test_outside_the_gateway_the_build_stays_in_process(tree, monkeypatch):
    monkeypatch.delenv("_HERMES_GATEWAY", raising=False)
    monkeypatch.setattr(st.subprocess, "run", lambda *a, **k: pytest.fail("spawned a child"))
    assert st._build_lookup_index(tree).skill_mds


def test_the_switch_turns_the_child_off(tree, in_gateway, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_LOOKUP_SUBPROCESS", "0")
    monkeypatch.setattr(st.subprocess, "run", lambda *a, **k: pytest.fail("spawned a child"))
    assert st._build_lookup_index(tree).skill_mds


@pytest.mark.parametrize("failure", ["spawn", "exit", "garbage", "timeout"])
def test_a_failed_child_falls_back_to_the_in_process_build(tree, in_gateway, monkeypatch, caplog, failure):
    def broken(cmd, **kwargs):
        if failure == "spawn":
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        if failure == "exit":
            return subprocess.CompletedProcess(cmd, 1, b"", b"Traceback: boom")
        return subprocess.CompletedProcess(cmd, 0, b"not marshal data", b"")

    monkeypatch.setattr(st.subprocess, "run", broken)
    monkeypatch.setenv("HERMES_SKILL_LOOKUP_SUBPROCESS", "0")
    expected = _fields(st._build_lookup_index(tree))
    monkeypatch.delenv("HERMES_SKILL_LOOKUP_SUBPROCESS")
    with caplog.at_level(logging.WARNING, logger=st.logger.name):
        got = st._build_lookup_index(tree)
    assert _fields(got) == expected
    assert any("in-process" in r.getMessage() for r in caplog.records)


def test_a_name_too_long_in_the_child_is_raised_as_in_process(tree, in_gateway, monkeypatch):
    import marshal
    monkeypatch.setattr(st.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 0, marshal.dumps(("oserror", errno.ENAMETOOLONG)), b""))
    with pytest.raises(OSError) as exc:
        st._build_lookup_index(tree)
    assert exc.value.errno == errno.ENAMETOOLONG


def test_generation_and_start_are_taken_before_the_child_runs(tree, in_gateway, monkeypatch):
    """A clear that lands while the child walks must still win: the build keeps the old generation."""
    real_run = subprocess.run

    def clear_during(*a, **k):
        st.clear_skill_lookup_index()
        return real_run(*a, **k)

    before = st._LOOKUP_GENERATION
    monkeypatch.setattr(st.subprocess, "run", clear_during)
    index = st._build_lookup_index(tree)
    assert index.generation == before
    assert st._LOOKUP_GENERATION == before + 1


def test_the_child_does_not_inherit_a_shell_or_stdin(tree, in_gateway, monkeypatch):
    seen = {}
    real_run = subprocess.run

    def spy(cmd, **kwargs):
        seen.update(kwargs, cmd=cmd)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(st.subprocess, "run", spy)
    st._build_lookup_index(tree)
    assert seen["cmd"][0] == st.sys.executable
    assert seen.get("shell") in (None, False)
    assert seen["stdin"] == subprocess.DEVNULL
    assert seen["timeout"] > 0
    assert os.path.realpath(seen["cmd"][-1]) == os.path.realpath(tree)


def test_a_reply_in_another_format_builds_in_process(tree, in_gateway, monkeypatch):
    """After an in-place update the child may run newer code than this process loaded."""
    import marshal
    monkeypatch.setenv("HERMES_SKILL_LOOKUP_SUBPROCESS", "0")
    expected = _fields(st._build_lookup_index(tree))
    monkeypatch.delenv("HERMES_SKILL_LOOKUP_SUBPROCESS")
    fields = tuple(expected[name] for name in _FIELDS)
    monkeypatch.setattr(st.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 0, marshal.dumps(("ok", st._LOOKUP_CHILD_FORMAT + 1, fields)), b""))
    builds = []
    real = st._build_lookup_fields
    monkeypatch.setattr(st, "_build_lookup_fields", lambda key: builds.append(key) or real(key))
    assert _fields(st._build_lookup_index(tree)) == expected
    assert builds == [tree]


def test_the_child_gets_the_interpreter_options_isolation_drops(tree, in_gateway, monkeypatch):
    seen = {}
    real_run = subprocess.run
    monkeypatch.setattr(st.sys, "dont_write_bytecode", True)
    monkeypatch.setattr(st.subprocess, "run", lambda cmd, **k: seen.update(cmd=cmd) or real_run(cmd, **k))
    st._build_lookup_index(tree)
    assert "-B" in seen["cmd"][:seen["cmd"].index("-c")]


# --- The child's link scan (Neon, Fable, Astra r47 pass 3) ---------------------------------------

def test_a_two_hop_chain_through_a_descriptor_is_seen(tmp_path):
    """x -> /tmp/hop -> /proc/self/fd/0: neither the first link text nor the final realpath names
    /proc, but the chain does."""
    hop = tmp_path / "hop"
    hop.symlink_to("/proc/self/fd/0")
    root = tmp_path / "skills"
    (root / "cat" / "s").mkdir(parents=True)
    (root / "cat" / "s" / "SKILL.md").symlink_to(hop)
    assert st._tree_has_process_relative_link(str(root))


def test_a_relative_link_into_dev_stdin_is_seen(tmp_path):
    root = tmp_path / "skills"
    d = root / "cat" / "s"
    d.mkdir(parents=True)
    ups = "../" * (len(d.parts) - 1)
    (d / "SKILL.md").symlink_to(f"{ups}dev/stdin")
    assert st._tree_has_process_relative_link(str(root))


def test_a_directory_component_link_into_proc_is_seen(tmp_path):
    hop_dir = tmp_path / "hopdir"
    hop_dir.symlink_to("/proc/self/fd", target_is_directory=True)
    root = tmp_path / "skills"
    (root / "cat" / "s").mkdir(parents=True)
    (root / "cat" / "s" / "SKILL.md").symlink_to(hop_dir / "0")
    assert st._tree_has_process_relative_link(str(root))


def test_ordinary_links_are_not_process_relative(tree):
    assert not st._tree_has_process_relative_link(tree)


@pytest.mark.parametrize("where", ["pkg/references", "pkg/.venv", "node_modules"])
def test_the_scan_skips_what_the_index_walk_skips(tmp_path, where):
    """A link the index walk never enters (a skill's support dir, an excluded dir) neither hands the
    tree back nor makes the child walk a large external tree."""
    root = tmp_path / "skills"
    _skill(root, "pkg")
    parent = root.joinpath(*where.split("/"))
    parent.mkdir(parents=True, exist_ok=True)
    big = tmp_path / "big"
    (big / "deep").mkdir(parents=True)
    (big / "deep" / "fd").symlink_to("/proc/self/fd/0")
    (parent / "external").symlink_to(big, target_is_directory=True)
    assert not st._tree_has_process_relative_link(str(root))


def test_a_link_loop_ends_the_scan(tmp_path):
    root = tmp_path / "skills"
    _skill(root, "cat/s")
    (root / "cat" / "loop").symlink_to(root, target_is_directory=True)
    assert not st._tree_has_process_relative_link(str(root))


def test_a_hand_back_is_logged_at_warning(tmp_path, in_gateway, caplog):
    root = tmp_path / "skills"
    (root / "cat" / "s").mkdir(parents=True)
    (root / "cat" / "s" / "SKILL.md").symlink_to("/proc/self/fd/0")
    with caplog.at_level(logging.WARNING, logger=st.logger.name):
        st._build_lookup_index(str(root))
    assert any("built in-process" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
