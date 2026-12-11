#!/usr/bin/env python3
"""Skills Tool — list and view skill documents (progressive disclosure). A skill is a directory
holding SKILL.md (YAML frontmatter + instructions) plus optional references/, templates/, assets/,
scripts/. `skills_list` returns name/description only; `skill_view` returns full content and
linked files. Sibling modules (skills_tool_setup / _plugin / _dedup) re-export here."""

import contextvars
import copy
import errno
import hashlib
import json
import logging
import marshal
import os
import stat
import string
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

from hermes_constants import get_hermes_home
from home_retirement import per_home
from hermes_platform.host.filesystems import MountTableWatch, filesystem_type
from tools.registry import registry, tool_error
from hermes_cli.config import cfg_get
from agent.skill_utils import (
    EXCLUDED_SKILL_DIRS as _EXCLUDED_SKILL_DIRS,
    SKILL_SUPPORT_DIRS as _SKILL_SUPPORT_DIRS,
    is_skill_support_path as _is_skill_support_path,
)
from tools.skills_tool_setup import (
    SkillReadinessStatus, _build_setup_note, _capture_required_environment_variables,
    _get_required_environment_variables, _is_env_var_persisted, _is_remote_env_backend)
from agent import skill_utils
from tools import skill_revocation, skills_tool_plugin
from tools.skills_tool_plugin import (
    MAX_DESCRIPTION_LENGTH, MAX_NAME_LENGTH, _INJECTION_PATTERNS, _fail, _json,
    _mark_background_review_read, _preprocess_skill, _read_skill_text, _safe_frontmatter,
    _serve_plugin_skill, _serve_skill_file, _truncate_description)
from tools.skills_tool_dedup import dedup_skill_view, reset_skill_view_dedup
from tools.gateway_skills import list_gateway_skills, resolve_gateway_skill_view
from tools.skill_provenance import is_background_review
from hermes_cli.profile_env import load_env_file

logger = logging.getLogger(__name__)

# Per-session discovery cache: {cache_key: (signature, timestamp, skills_list)}. Signature =
# every catalog directory's mtime and child-dir names, walked like the catalog itself (an install
# under an existing category such as ``mlops/training/`` moves only that dir's mtime) + the disabled
# set (config-only change, no mtime) + platform; the TTL bounds staleness from in-place SKILL.md
# edits, which no directory signature can see.
_SKILLS_CACHE: dict = per_home({})
_SKILLS_CACHE_TTL_SECONDS = 30.0
# Deepest directory the signature descends to below a root (a skill sits at <cat>/<sub>/<skill>/).
_SIGNATURE_MAX_DEPTH = 6


def clear_skills_cache() -> None:
    """Drop the scanned catalog so the next listing re-scans (explicit reloads must not wait out the TTL)."""
    global _PARSE_MEMO_GEN
    _SKILLS_CACHE.clear()
    with _PARSE_MEMO_LOCK:  # a parse already in flight must not republish after this purge
        _PARSE_MEMO_GEN += 1
        _PARSE_MEMO.clear()
        _NAME_STAT_CACHE.clear()
        _DEVICE_STAMPS_TRUSTED.clear()
    clear_skill_lookup_index()


def _walk_dir_tree_signature(
    root: str, sig: list, depth: int, ancestors: frozenset[tuple[int, int]], rel: str = "",
) -> None:
    """Recursive worker for :func:`_dir_tree_signature` carrying visited ancestor inodes."""
    try:
        st = os.stat(root)
        inode = (st.st_dev, st.st_ino)
        if inode in ancestors:
            return
        with os.scandir(root) as it:
            entries = list(it)
    except OSError:
        return
    names: list[str] = []
    skill_md_stamp: tuple[int, int, int, int] | None = None
    for entry in entries:
        entry_name = entry.name
        if entry_name in _EXCLUDED_SKILL_DIRS:
            continue
        with suppress(OSError):
            if entry_name == "SKILL.md":
                skill_st = entry.stat()
                skill_md_stamp = (
                    skill_st.st_mtime_ns, skill_st.st_size, skill_st.st_ino, skill_st.st_ctime_ns,
                )
            elif entry.is_dir():
                names.append(entry_name)
    is_skill = skill_md_stamp is not None
    names.sort()
    sig.append((rel, skill_md_stamp, tuple(names)))
    if depth <= 0:
        return
    next_ancestors = ancestors | {inode}
    for name in names:
        if not (is_skill and name in _SKILL_SUPPORT_DIRS):
            child_rel = f"{rel}/{name}" if rel else name
            _walk_dir_tree_signature(os.path.join(root, name), sig, depth - 1, next_ancestors, child_rel)


def _dir_tree_signature(root, sig, depth=_SIGNATURE_MAX_DEPTH) -> None:
    """Append ``(rel_dir, skill_md_stamp, child_dir_names)`` for *root* and the dirs below it the
    catalog walks (``iter_skill_index_files``: no excluded dirs, no support dirs of a skill),
    depth-bounded, symlink-cycle safe, and prefix-independent across symlinked root aliases.

    Keying on ``SKILL.md``'s ``(mtime_ns, size, ino, ctime_ns)`` plus non-excluded child dir names
    (rather than each directory's own mtime) lets non-skill churn (images, logs, ``__pycache__``,
    ``.git``, ``.locks``) settle without false invalidations while still seeing installs,
    uninstalls inside one coarse mtime tick, in-place ``SKILL.md`` edits, and atomic same-size
    mtime-preserving replacements immediately (#163930, #165447).
    """
    _walk_dir_tree_signature(str(root), sig, depth, frozenset())


# Per-pass memo of a root's directory-tree signature. A gateway signs every scope a session has
# published commands for (up to _MAX_WATCHED_SCOPES of them) on one poll, and scopes of the same
# profile share that profile's skills root: the same tree was walked once per scope. Measured on
# the live dashboard, 32 watched scopes resolved to 1 unique root and the walk was repeated 27x
# over — 0.76s of stat work per 2.0s poll, so the watcher never finished a pass in time and the
# loop never slept.
#
# The memo is per-pass on purpose: it must not outlive the pass that opened it, or a change
# between passes would be invisible. It also makes the pass CONSISTENT — every scope in one pass
# sees the same snapshot of a shared root, where before they could straddle a change.
_ROOT_SIG_MEMO: contextvars.ContextVar[Optional[dict[Any, Any]]] = contextvars.ContextVar(
    "skills_root_sig_memo", default=None)


@contextmanager
def root_signature_memo():
    """Memoize each root's directory-tree signature for the duration of one pass.

    Wraps the scope loop of ``agent.skill_commands.published_scopes_signature``: scopes that
    reference the same root (by path or symlinked physical inode) reuse that root's walk instead
    of repeating it. Yields the memo dict (empty on entry, dropped on exit) so a caller can
    inspect it.
    """
    token = _ROOT_SIG_MEMO.set({})
    try:
        yield _ROOT_SIG_MEMO.get()
    finally:
        _ROOT_SIG_MEMO.reset(token)


def _root_inode_key(path: str) -> tuple[int, int] | None:
    """Physical ``(st_dev, st_ino)`` of *path*, or None when it cannot be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _skills_scan_signature(dirs_to_scan, disabled) -> tuple:
    """Stat-based change signature over every directory the catalog walks; platform is read via
    ``agent.skill_utils.sys`` so test patches are honored.

    Each root contributes ``(root_path, root_relative_walk)``. The walk itself is root-relative so
    symlinked aliases of one physical tree share it, but the configured path stays in the outer
    signature: moving or renaming an external root (files untouched) must still invalidate command
    maps and catalog rows that point into the old location.

    Inside a :func:`root_signature_memo` block each root's tree is walked ONCE per physical
    directory (deduplicated by path string and ``(st_dev, st_ino)``) and reused for every scope
    that references it, and its revoked installs are looked up once per home. Outside one, every
    root is walked per call, exactly as before.
    """
    from agent import skill_utils as _skill_utils
    platform = getattr(getattr(_skill_utils, "sys", None), "platform", "")
    memo = _ROOT_SIG_MEMO.get()
    sig: list = []
    for d in dirs_to_scan:
        key = str(d)
        if memo is None:
            entries: list = []
            _dir_tree_signature(key, entries)
            sig.append((key, tuple(entries)))
            continue
        if key in memo:
            sig.append((key, memo[key]))
            continue
        inode_key = _root_inode_key(key)
        if inode_key is not None and inode_key in memo:
            cached_entries = memo[inode_key]
            memo[key] = cached_entries
            sig.append((key, cached_entries))
            continue
        entries = []
        _dir_tree_signature(key, entries)
        frozen = tuple(entries)
        memo[key] = frozen
        if inode_key is not None:
            memo[inode_key] = frozen
        sig.append((key, frozen))
    # A revoked install hides like a disabled skill, with no file under the roots changing.
    home = _skills_dir().parent
    revoked: dict[str, str] = {}
    for root, rows in sig:
        key = ("revoked", str(home), root)  # the answer depends on the home as well as the root
        found = memo.get(key) if memo is not None else None
        if found is None:
            found = skill_revocation.revoked_skills(
                (Path(root, rel, "SKILL.md") for rel, stamp, _names in rows if stamp), home)
            if memo is not None:
                memo[key] = found
        revoked.update(found)
    lists = (("revoked-lists", skill_revocation.list_version(home)),)
    return (tuple(sig), frozenset(disabled).union(revoked.items(), lists), platform)


HERMES_HOME = get_hermes_home()  # all skills live in ~/.hermes/skills/ (seeded from bundled)
SKILLS_DIR = HERMES_HOME / "skills"
_SKILLS_DIR_AT_IMPORT = SKILLS_DIR


def _skills_dir() -> Path:
    """Active profile's skills dir at call time: the patched ``SKILLS_DIR`` when a patcher changed
    it, else live profile-scoped HERMES_HOME (long-lived runtimes may import before profile set)."""
    configured = Path(SKILLS_DIR)
    return configured if configured != _SKILLS_DIR_AT_IMPORT else get_hermes_home() / "skills"


_secret_capture_callback = None
_LOOKUP_HINT = "Use a skill name or relative path within the skills directory."


def skill_lookup_path_error(name: str) -> Optional[str]:
    """Error if lookup *name* could escape the search roots it is joined onto. Windows drive
    paths are rejected too: their ``:`` would be misread as a plugin namespace separator."""
    from utils.path_safety import has_traversal_component
    if not isinstance(name, str):
        return "Skill name must be a string."
    win = PureWindowsPath(candidate := name.strip())
    if PurePosixPath(candidate).is_absolute() or win.is_absolute() or win.drive:
        return "Skill name must be a relative path within the skills directory."
    if has_traversal_component(candidate):
        return "Skill name cannot contain '..' path traversal components."
    return None


def load_env() -> dict[str, str]:
    """Snapshot of HERMES_HOME/.env for the post-skill secret-capture diff (same tokenizer that
    installs the profile scope, so a captured value never differs from the served one). A frozen-policy
    worker never opens the profile ``.env``: ``hermes_cli.config.load_env`` owns that short-circuit."""
    from agent.safe_worker_policy import worker_config_snapshot

    if worker_config_snapshot() is not None:
        return {}

    return load_env_file(get_hermes_home() / ".env")


def set_secret_capture_callback(callback) -> None:
    global _secret_capture_callback
    _secret_capture_callback = callback


# A turn-scoped capture callback (the session owner binds one per local-viewer turn): it wins over the
# process-global slot and over the gateway-surface "unsupported" hint, because that turn's viewer can
# answer. A ContextVar, so tool worker threads started with ``propagate_context_to_thread`` inherit it.
_turn_secret_capture = contextvars.ContextVar("turn_secret_capture", default=None)


@contextmanager
def bind_turn_secret_capture(callback):
    token = _turn_secret_capture.set(callback)
    try:
        yield
    finally:
        _turn_secret_capture.reset(token)


def _skill_utils_delegate(attr: str):
    """Lazy call-time delegate to ``agent.skill_utils.<attr>`` (re-export; patches honored)."""
    def _delegate(*args):
        from agent import skill_utils
        return getattr(skill_utils, attr)(*args)
    _delegate.__name__ = _delegate.__qualname__ = attr
    return _delegate


skill_matches_platform = _skill_utils_delegate("skill_matches_platform")
# Offer-time relevance gate (kanban/docker/s6), NOT hard compatibility; explicit loads bypass it.
skill_matches_environment = _skill_utils_delegate("skill_matches_environment")
skill_matches_apps = _skill_utils_delegate("skill_matches_apps")
_parse_frontmatter = _skill_utils_delegate("parse_frontmatter")
_get_disabled_skill_names = _skill_utils_delegate("get_disabled_skill_names")


def check_skills_requirements() -> bool:
    return True  # always available: the directory is created on first use


def _category_search_dirs() -> list[Path]:
    """Category roots in precedence order, captured once for each catalog scan."""
    dirs_to_check = [_skills_dir()]
    with suppress(Exception):
        dirs_to_check.extend(skill_utils.get_external_skills_dirs())
    return dirs_to_check


def _get_category_from_path(skill_path: Path, *, roots: list[Path] | None = None) -> Optional[str]:
    """``~/.hermes/skills/mlops/axolotl/SKILL.md`` -> ``"mlops"``; active profile dir first
    (respects test monkeypatching), then skills.external_dirs."""
    for skills_dir in _category_search_dirs() if roots is None else roots:
        with suppress(ValueError):
            if len(parts := skill_path.relative_to(skills_dir).parts) >= 3:
                return parts[0]
    return None


# Content-keyed parse memo: {(kind, path_str): (digest, parsers, value)}. skill_view's lookup
# re-parses the frontmatter of EVERY SKILL.md under every root to match declared names, and a
# catalog rescan re-parses every file it walks; YAML parsing was ~75% of a warm skill_view.
# The file is still read on every call (fresh data); cache only the SHA-256 digest, not the skill body. ``parsers`` pins the parser
# functions in effect so a monkeypatched parser never sees another parser's cached output.
_PARSE_MEMO_LOCK = threading.Lock()
_PARSE_MEMO: dict = per_home({}, _PARSE_MEMO_LOCK)
_PARSE_MEMO_MAX = 4096
_PARSE_MEMO_GEN = 0


def _parsers_in_effect() -> tuple:
    return (_parse_frontmatter, skill_utils.parse_frontmatter, skill_utils.yaml_load)


def _memo_parse(kind: str, path: Path, text: str, compute):
    """``compute(text)`` memoized on ``(kind, path)`` and validated by SHA-256 + parser identity."""
    if sys.getsizeof(text) > 256 * 1024:
        return compute(text)
    digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
    key = (kind, str(path))
    parsers = _parsers_in_effect()
    hit = _PARSE_MEMO.get(key)
    if hit is not None and hit[0] == digest and all(a is b for a, b in zip(hit[1], parsers)):
        return hit[2]
    gen = _PARSE_MEMO_GEN
    value = compute(text)  # outside the lock: parsing is the slow part
    with _PARSE_MEMO_LOCK:
        if gen == _PARSE_MEMO_GEN:
            if len(_PARSE_MEMO) >= _PARSE_MEMO_MAX:
                _PARSE_MEMO.clear()
            _PARSE_MEMO[key] = (digest, parsers, value)
    return value


# Declared-name stat cache: {path_str: (stamp, identity, frontmatter_block, name, published_at)}.
# skill_view's lookup otherwise opens and reads every SKILL.md under every root on every call just to
# check its `name:`. An entry answers only while the file's (mount_generation, dev, ino, mtime_ns,
# ctime_ns, size) and the reader and parser identity still match, the entry is younger than
# _NAME_STAT_TTL_S, and the file is settled on a trusted filesystem (see _settled_stamp). The block
# answers ``may_declare_name`` (a pure function of the header); ``name`` is the parse of the whole
# text, _UNPARSED until a lookup needed it. Cleared by clear_skills_cache().
_NAME_STAT_CACHE: dict = {}
_NAME_STAT_CACHE_MAX = 4096
_NAME_BLOCK_MAX_CHARS = 64 * 1024
_SETTLE_NS = 2_000_000_000
_NAME_STAT_TTL_S = 300.0
_UNPARSED = object()
# Local POSIX filesystems: the kernel stamps ctime from this host's clock on every write, so no tool
# can restore an unchanged stamp and "settled" is measured against the clock that wrote it. FAT/exFAT
# (no independent ctime), NFS/SMB/FUSE (server clocks, attribute caches) and anything unrecognised
# are never trusted: every lookup reads them.
_LOCAL_POSIX_FILESYSTEMS = frozenset(
    {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "tmpfs", "overlay", "apfs", "hfs", "ufs"})
# {(mount_generation, st_dev): trusted}. The generation comes from the kernel's mount-change signal,
# so a mount or unmount (which can hand a st_dev to another filesystem) retires every verdict, and
# a resolution that raced one lands under a retired generation nobody asks for. Without the signal
# (not Linux, /proc unreadable) no stamp is trusted (see _settled_stamp). Cleared by
# clear_skills_cache().
_DEVICE_STAMPS_TRUSTED: dict = {}
_DEVICE_STAMPS_MAX = 256
_MOUNT_WATCH = MountTableWatch()


def _device_stamps_trusted(path: str, st_dev: int, before_stat: int) -> bool:
    """Whether *st_dev* (holding *path*) is an allowlisted local POSIX filesystem. *before_stat* is
    the mount generation read before the ``os.stat`` that reported *st_dev*: a change across the
    stat (or the signal lost) means the stamp may describe the old mount, so it is not trusted."""
    generation = _MOUNT_WATCH.generation()
    if generation != before_stat:
        return False
    key = (generation, st_dev)
    hit = _DEVICE_STAMPS_TRUSTED.get(key)
    if hit is not None:
        return hit
    gen = _PARSE_MEMO_GEN
    try:
        trusted = filesystem_type(path, st_dev) in _LOCAL_POSIX_FILESYSTEMS
    except OSError:
        return False  # unreadable mount table: untrusted now, asked again next time
    with _PARSE_MEMO_LOCK:  # a resolution in flight across clear_skills_cache() must not republish
        if gen == _PARSE_MEMO_GEN:
            if len(_DEVICE_STAMPS_TRUSTED) >= _DEVICE_STAMPS_MAX:
                _DEVICE_STAMPS_TRUSTED.clear()
            _DEVICE_STAMPS_TRUSTED[key] = trusted
    return trusted


def _settled_stamp(path: str) -> Optional[tuple]:
    """``(mount_generation, dev, ino, mtime_ns, ctime_ns, size)`` of *path* when its stamp can vouch
    for its contents: not Windows (ctime is creation time there), a mount-change signal on this host
    (identical metadata on a remounted filesystem says nothing about its contents, and only the
    generation tells the two mounts apart), on an allowlisted local POSIX filesystem, and unchanged
    for _SETTLE_NS (a same-size rewrite inside one coarse timestamp tick keeps the stamp). None means
    "read the file"."""
    before_stat = _MOUNT_WATCH.generation()
    if before_stat is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    if hasattr(st, "st_file_attributes"):
        return None
    if not _device_stamps_trusted(path, st.st_dev, before_stat):
        return None
    if time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) < _SETTLE_NS:
        return None
    return (before_stat, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _declared_skill_name(skill_md: Path, wanted: str | None = None, *, stat_cache: bool = True):
    """``_safe_frontmatter(skill_md).get("name")`` with the parse memoized by content digest, and no
    read at all for a settled, unchanged file whose answer is cached (see ``_NAME_STAT_CACHE``).
    With ``wanted``, a header that cannot declare that name is None without a YAML parse.
    KC: every caller passes ``stat_cache=False``, which neither reads nor fills that cache. Upstream walks
    on every lookup, so a wrong entry (a link swapped mid-read) is soon replaced; with the lookup index
    answering most lookups it would stay for the TTL."""
    key = str(skill_md)
    identity = (*_parsers_in_effect(), skills_tool_plugin._read_skill_text)
    now_mono = time.monotonic()
    stamp = _settled_stamp(key) if stat_cache else None  # before the read: a write racing it moves the stamp
    hit = _NAME_STAT_CACHE.get(key) if stamp is not None else None
    if hit is not None and hit[0] == stamp and hit[1] == identity and now_mono - hit[4] <= _NAME_STAT_TTL_S:
        if wanted is not None and not skill_utils.may_declare_name(hit[2], wanted):
            return None
        if hit[3] is not _UNPARSED:
            return hit[3]
    gen = _PARSE_MEMO_GEN
    try:
        text = skills_tool_plugin._read_skill_text(skill_md)
    except (OSError, UnicodeError):
        return None
    if wanted is not None and not skill_utils.may_declare_name(text, wanted):
        name, result = _UNPARSED, None
    else:
        name = result = _memo_parse(
            "name", skill_md, text, lambda t: _safe_frontmatter(content=t).get("name"))
    if stamp is not None and len(block := skill_utils.frontmatter_block(text)) <= _NAME_BLOCK_MAX_CHARS:
        with _PARSE_MEMO_LOCK:  # a lookup in flight across clear_skills_cache() must not republish
            if gen == _PARSE_MEMO_GEN:
                if len(_NAME_STAT_CACHE) >= _NAME_STAT_CACHE_MAX:
                    _NAME_STAT_CACHE.clear()
                _NAME_STAT_CACHE[key] = (stamp, identity, block, name, now_mono)
    return result


def _catalog_row_fields(text: str) -> tuple:
    """``(frontmatter, description)`` of a catalog row's (truncated) SKILL.md text."""
    frontmatter, body = _parse_frontmatter(text)
    description = frontmatter.get("description", "")
    if not description:  # first non-heading body line (a null value stays null)
        description = next((ln for ln in map(str.strip, body.strip().split("\n"))
                            if ln and not ln.startswith("#")), description)
    return frontmatter, description


def _parse_tags(tags_value) -> list[str]:
    """Tags from frontmatter: a parsed list, "[a, b]", or "a, b"."""
    if not tags_value:
        return []
    if isinstance(tags_value, list):
        return [str(t).strip() for t in tags_value if t]
    tags_value = str(tags_value).strip()
    if tags_value.startswith("[") and tags_value.endswith("]"):
        tags_value = tags_value[1:-1]
    return [t.strip().strip("\"'") for t in tags_value.split(",") if t.strip()]


def _is_skill_disabled(*names: str, platform: str | None = None) -> bool:
    """Any of *names* disabled in config (one config load)? Platform precedence: explicit arg,
    ``HERMES_PLATFORM``, session ``HERMES_SESSION_PLATFORM``. A globally-disabled skill stays disabled on every platform
    (keep in sync with agent.skill_utils.get_disabled_skill_names)."""
    try:
        from hermes_cli.config import load_config
        skills_cfg = load_config().get("skills", {})
        resolved_platform = platform or os.getenv("HERMES_PLATFORM")
        if not resolved_platform:
            with suppress(Exception):
                from gateway.session_context import get_session_env
                resolved_platform = get_session_env("HERMES_SESSION_PLATFORM") or ""
        platform_disabled = None
        if resolved_platform:
            platform_disabled = cfg_get(skills_cfg, "platform_disabled", resolved_platform)
        disabled = skills_cfg.get("disabled", [])
        return any((platform_disabled is not None and n in platform_disabled) or n in disabled for n in names)
    except Exception:
        return False


def skill_search_dirs() -> tuple[list[tuple[int, Path]], Path]:
    """(``(tier, dir)`` roots in precedence order, active_skills_dir) — the shared
    ``agent.skill_utils.get_skill_search_roots`` order with the live profile dir (dropped if absent)."""
    from agent.skill_utils import TIER_LOCAL, get_skill_search_roots
    active_skills_dir = _skills_dir()
    roots = [(t, d) for t, d in get_skill_search_roots(active_skills_dir)
             if t != TIER_LOCAL or d.exists()]
    return roots, active_skills_dir


def _skill_catalog(
    *, skip_disabled: bool = False, include_hidden: bool = False, include_hidden_revoked: bool = False,
) -> list[dict[str, Any]]:
    """Every scanned skill resolved by ``agent.skill_utils.resolve_skill_catalog`` (status /
    load_name / tier / path), visible ones only unless *include_hidden*; cached per session.
    Resolution runs over ALL files first — skill_view ignores platform/disabled gates when
    collecting candidates, so it asks for hidden rows too. When *skip_disabled* is set, revoked
    rows blocked by platform/environment/app gates are included only when *include_hidden_revoked*
    (or *include_hidden*) is also True."""
    from agent.skill_utils import (
        TIER_PROJECT, is_disabled_entry, iter_project_skill_files, iter_skill_index_files, resolve_skill_catalog)
    cache_key = ("with_disabled" if skip_disabled else "filtered", include_hidden, include_hidden_revoked)
    disabled = set() if skip_disabled else _get_disabled_skill_names()
    roots, _ = skill_search_dirs()
    signature = _skills_scan_signature([d for _t, d in roots], disabled)
    now = time.monotonic()
    cached = _SKILLS_CACHE.get(cache_key)
    # ``environments:`` verdicts (e.g. kanban) change without any file changing: the cached view
    # holds only while every detector it was filtered with still answers the same. One call reads
    # each detector once, so a change mid-call cannot split equivalent gates.
    environment: dict[str, bool] = {}
    if cached is not None and cached[0] == signature and (now - cached[1]) < _SKILLS_CACHE_TTL_SECONDS and all(
            skill_matches_environment({"environments": [tag]}, environment) == active for tag, active in cached[3]):
        # Shallow copies: callers mutate the returned dicts (web_server annotates
        # s["enabled"]/s["usage"]); handing out cached objects would poison the cache.
        return [dict(s) for s in cached[2]]
    root_sigs = (
        signature[0]
        if isinstance(signature, tuple) and len(signature) >= 1 and isinstance(signature[0], tuple)
        and len(signature[0]) == len(roots)
        else None
    )
    category_roots = _category_search_dirs()
    scanned = []
    for idx, (tier, scan_dir) in enumerate(roots):  # project dirs go through the quarantine chokepoint
        root_sig = root_sigs[idx] if (root_sigs is not None and tier != TIER_PROJECT) else None
        root_key = ("_root", tier, str(scan_dir)) if root_sig is not None else None
        cached_root = _SKILLS_CACHE.get(root_key) if root_key is not None else None
        if cached_root is not None and cached_root[0] == root_sig and (now - cached_root[1]) < _SKILLS_CACHE_TTL_SECONDS:
            rows = cached_root[2]
        else:
            rows = []
            _iter = iter_project_skill_files if tier == TIER_PROJECT else lambda d: iter_skill_index_files(d, "SKILL.md")
            for skill_md in _iter(scan_dir):
                if any(part in _EXCLUDED_SKILL_DIRS for part in skill_md.parts):
                    continue
                try:
                    frontmatter, description = _memo_parse(
                        "row", skill_md, _read_skill_text(skill_md)[:4000], _catalog_row_fields)
                    if not isinstance(description, str):  # memo-shared value: detach it
                        description = copy.deepcopy(description)
                    rows.append((
                        skill_md, frontmatter,
                        frontmatter.get("name", skill_md.parent.name)[:MAX_NAME_LENGTH],
                        _truncate_description(description),
                    ))
                except (UnicodeDecodeError, PermissionError) as e:
                    logger.debug("Failed to read skill file %s: %s", skill_md, e)
                except Exception as e:
                    logger.debug("Skipping skill at %s: failed to parse: %s", skill_md, e, exc_info=True)
            if root_key is not None:
                _SKILLS_CACHE.pop(root_key, None)
                _SKILLS_CACHE[root_key] = (root_sig, now, rows)
                root_keys = [k for k in list(_SKILLS_CACHE) if isinstance(k, tuple) and k and k[0] == "_root"]
                for stale_key in root_keys[:-64]:
                    _SKILLS_CACHE.pop(stale_key, None)
        for skill_md, frontmatter, name, description in rows:
            scanned.append({
                "name": name,
                "description": description,
                "category": _get_category_from_path(skill_md, roots=category_roots), "tier": tier, "root": scan_dir,
                "path": skill_md, "visible": bool(skill_matches_platform(frontmatter)
                                                  and skill_matches_environment(frontmatter, environment)
                                                  and skill_matches_apps(frontmatter))})
    others, revoked = skill_revocation.split_revoked(scanned, _skills_dir().parent)
    skills = [{**s, "revoked": ""} for s in resolve_skill_catalog(others)
              if (s.pop("visible") or include_hidden) and not is_disabled_entry(s, disabled)]
    if skip_disabled:  # config UIs show revoked ones, marked; first, so a live skill wins a map by name
        skills[:0] = [{**s, "status": "revoked", "load_name": s["name"], "revoked": notice,
                       "relative_path": s["path"].parent.relative_to(s["root"]).as_posix()}
                      for s, notice in revoked if s.pop("visible") or include_hidden or include_hidden_revoked]
    # Keyed by the signature computed BEFORE the scan: a write racing the scan changes the
    # signature, so the next call re-scans instead of serving a torn result.
    _SKILLS_CACHE[cache_key] = (signature, now, skills, tuple(environment.items()))
    return [dict(s) for s in skills]


def find_all_skills(*, skip_disabled: bool = False) -> list[dict[str, Any]]:
    """Loadable skills (name, description, category): ``name`` is what skill_view() accepts —
    the declared name, or the exact relative path for a same-tier duplicate. Shadowed and
    unloadable copies are left out. ``skip_disabled=True`` ignores disabled state (config UI) and marks
    an install on the revoked list with ``revoked``, the reason."""
    return [{"name": s["load_name"], "description": s["description"], "category": s["category"],
             **({"revoked": s["revoked"]} if s["revoked"] else {})}
            for s in _skill_catalog(skip_disabled=skip_disabled) if s["load_name"]]


def sort_skills(skills: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep every skill listing path ordered the same way."""
    return sorted(skills, key=lambda s: (s.get("category") or "", s["name"]))


def _host_skills(fn):
    """*fn* reads this host's skill files: when skills are off (a hosted scope) it answers with the
    refusal instead, for direct callers too, not only registry dispatch."""
    import functools

    @functools.wraps(fn)
    def gated(*args, **kwargs):
        from tools.context import host_feature_refusal
        if refusal := host_feature_refusal("skills", fn.__name__):
            return _fail(refusal)
        return fn(*args, **kwargs)
    return gated


@_host_skills
def skills_list(category: str | None = None, task_id: str | None = None) -> str:
    """Tier 1 listing: name + description (+ category) only; ``task_id`` is handler parity."""
    try:
        _skills_dir().mkdir(parents=True, exist_ok=True)
        all_skills = find_all_skills()
        try:
            from hermes_cli.plugins import discover_plugins, get_plugin_manager
            discover_plugins()
            for plugin_skill in get_plugin_manager().list_plugin_skill_metadata():
                frontmatter = plugin_skill.pop("frontmatter", {})
                if (not (skill_matches_platform(frontmatter) and skill_matches_environment(frontmatter)
                         and skill_matches_apps(frontmatter)) or _is_skill_disabled(plugin_skill["name"])):
                    continue
                all_skills.append(plugin_skill)
        except Exception:
            logger.debug("Plugin skill listing failed", exc_info=True)
        try:
            if managed := list_gateway_skills():
                managed_names = {row["name"] for row in managed}
                all_skills = [s for s in all_skills if s.get("name") not in managed_names] + managed
        except Exception:
            logger.debug("Gateway skill listing failed", exc_info=True)
        if not all_skills:
            return _json({"success": True, "skills": [], "categories": [],
                          "message": "No skills found in skills/ directory."})
        if category:
            all_skills = [s for s in all_skills if s.get("category") == category]
        all_skills = sort_skills(all_skills)
        categories = sorted({str(c) for s in all_skills if (c := s.get("category"))})
        return _json({
            "success": True, "skills": all_skills, "categories": categories,
            "count": len(all_skills),
            "hint": "Use skill_view(name) to see full content, tags, and linked files"})
    except Exception as e:
        return tool_error(str(e), success=False)


def _legacy_portable_skill_name(pm, namespace, bare):
    """Portable plugin skills were named ``agent-plugin-<slug>-<sha8>:<skill>`` before they took the
    plugin's own name; prompts and cron jobs saved since then may still carry that form. Resolved
    through what that exact plugin registered, so a skill it lost to a name clash is not found."""
    if not namespace.startswith("agent-plugin-"):
        return None
    keys = {key for key, loaded in pm._plugins.items()
            if loaded.manifest.portable and loaded.manifest.data_namespace == namespace}
    return next((qualified for qualified, entry in pm._plugin_skills.items()
                 if entry.get("plugin_key") in keys and entry.get("bare_name") == bare), None)


def _resolve_qualified_skill(name, file_path, task_id, preprocess):
    if (managed := resolve_gateway_skill_view(name, file_path)) is not None:
        return managed, None
    return _resolve_plugin_skill(name, file_path, task_id, preprocess)


def _resolve_plugin_skill(name, file_path, task_id, preprocess):
    """``plugin:skill`` dispatch: ``(result_json, None)`` when answered, else ``(None,
    local_category_name)`` to fall through to the flat-tree scan — categorized local skills also use
    ``category:skill`` in config/gateway prompts, so the on-disk ``category/skill`` form returns."""
    from agent.skill_utils import is_valid_namespace, parse_qualified_name
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    namespace, bare = parse_qualified_name(name)
    if namespace == "plugin" and ":" in bare:
        # The skills index lists plugin skills under a "plugin" heading, and models write that
        # heading as a prefix ("plugin:agent-plugin-blender-5a80e4ba:blender"). A bare skill name
        # never holds a colon, so the remainder is the real qualified name.
        name = bare
        namespace, bare = parse_qualified_name(name)
    if not namespace or not is_valid_namespace(namespace):
        return _fail(f"Invalid namespace '{namespace}' in '{name}'. Namespaces must match [a-zA-Z0-9_-]+."), None
    discover_plugins()  # idempotent
    pm = get_plugin_manager()
    if legacy := _legacy_portable_skill_name(pm, namespace, bare):
        name = legacy
        namespace = legacy.partition(":")[0]
    active_memory_provider = None
    try:
        from plugins.memory import _get_active_memory_provider, _prune_inactive_memory_provider_skills
        active_memory_provider = _get_active_memory_provider()
        _prune_inactive_memory_provider_skills(active_memory_provider)
    except Exception as exc:
        logger.debug("Failed pruning inactive memory-provider skills: %s", exc)
    plugin_skill_md = pm.find_plugin_skill(name)
    # Memory providers load through plugins.memory, not the general PluginManager: load the
    # namespaced provider once so its collector can forward its skills into the registry.
    if plugin_skill_md is None and namespace == active_memory_provider:
        try:
            from plugins.memory import load_memory_provider
            load_memory_provider(namespace)
            plugin_skill_md = pm.find_plugin_skill(name)
        except Exception as exc:
            logger.debug("Failed lazy memory-provider skill load for %s: %s", namespace, exc)
    if plugin_skill_md is not None and not plugin_skill_md.exists():
        pm.remove_plugin_skill(name)  # stale registry entry — file deleted out of band
        return _fail(
            f"Skill '{name}' file no longer exists at {plugin_skill_md}. The registry entry "
            f"has been cleaned up — try again after the plugin is reloaded."), None
    if plugin_skill_md is not None:
        return _serve_plugin_skill(
            plugin_skill_md, namespace, bare, file_path=file_path, preprocess=preprocess, session_id=task_id), None
    if available := pm.list_plugin_skills(namespace):  # plugin exists but this specific skill is missing
        return _fail(
            f"Skill '{bare}' not found in plugin '{namespace}'.",
            available_skills=[f"{namespace}:{s}" for s in available],
            hint=f"The '{namespace}' plugin provides {len(available)} skill(s)."), None
    return None, (f"{namespace}/{bare}" if bare else None)  # plugin not found → local scan


def _under_any(path: Path, dirs) -> bool:
    """True when ``path`` (resolved where possible) lives under one of ``dirs``."""
    resolved = path
    with suppress(Exception):
        resolved = path.resolve()
    return any(resolved.is_relative_to(d) for d in dirs)


def _is_package_owned_markdown(path: Path, search_root: Path) -> bool:
    """True when a legacy Markdown candidate belongs to an ancestor directory skill."""
    try:
        relative = path.relative_to(search_root)
    except ValueError:
        return False
    return any(
        (search_root.joinpath(*relative.parts[:depth]) / "SKILL.md").is_file()
        for depth in range(1, len(relative.parts))
    )


def _iter_legacy_flat_md(search_root: Path, filename: str):
    """``search_root.rglob(filename)`` that never enters a directory skill below the root.

    Every match at or under a directory holding ``SKILL.md`` is package-owned
    (``_is_package_owned_markdown``) and rejected anyway. On Python 3.13+, this matches CPython
    3.13+'s ``rglob`` walk for a literal name: per directory an ``lexists`` probe (the filesystem's
    own case rule, so case-insensitive on Windows/macOS; directories and dangling links
    match), a LIFO stack in scandir order, directory symlinks never entered. On Python <3.13, or
    for anything other than a plain single-component name (glob metacharacters, ``/`` or ``\\``
    separators, drive colons, NUL, a leading dot), this delegates to ``rglob`` itself, so matches,
    order, duplicates, case rules and errors stay exactly ``rglob``'s on every supported Python
    version. Read fresh on every call.
    """
    if (sys.version_info < (3, 13) or not filename or filename.startswith(".")
            or any(ch in filename for ch in "*?[/\\:\0")):
        yield from search_root.rglob(filename)
        return
    root = str(search_root)
    if os.path.lexists(os.path.join(root, filename)):
        yield Path(root, filename)
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if os.path.isfile(os.path.join(entry.path, "SKILL.md")):
                continue  # a directory skill: everything inside it is package-owned
            if os.path.lexists(found := os.path.join(entry.path, filename)):
                yield Path(found)
            stack.append(entry.path)


# Per-process skill lookup index, one per real directory: {realpath(search dir): _LookupIndex}. A
# lookup used to parse every SKILL.md frontmatter and rglob the whole tree (backups, .git) per
# skill_view call. Keyed by the real directory and holding relative paths, so the profiles whose
# skills dir is a link to one shared tree share one index. Valid while the lookup signature and
# every indexed SKILL.md's (mtime_ns, size) hold; the TTL bounds what neither sees (flat .md files
# inside excluded dirs such as .curator_backups, anything below signature depth).
#
# No tree walk on the request path. One gateway process serves every profile, and every profile's
# skills dir is the same tree, so all skill_view calls meet here. A walk makes thousands of system
# calls and each one gives up the GIL; with any CPU-bound thread in the process every call waits a
# switch interval to get it back, so a check that takes 25 ms alone took 25 s in the gateway and a
# build 90 s. Walking on the request path (r45: twice per call, the second under one global lock,
# and every waiter walked again) became a queue in which calls timed out at 420 s. So:
#   - a lookup answers from the published index without walking. Each file it matches is checked on
#     disk (it must still exist and not be a directory now; a flat file must not sit below a folder
#     that became a link; a SKILL.md matched only by its frontmatter name and since changed is read
#     again), which costs a few system calls;
#   - one walk at a time per real directory refreshes the index: in a background thread when a
#     lookup finds the index older than _LOOKUP_TRUST_SECONDS, retired by a clear, or past the TTL;
#     the lookup does not wait for it. Refreshes start only when a lookup arrives;
#   - a lookup that finds nothing, whose match failed a check, or whose index a clear retired, waits
#     for a walk that started after it began (waiters share walks: at most the running one and the
#     next) and looks once more. So an added, moved, renamed or deleted skill, and anything a
#     skill_manage write changed, is seen on the next call. A change made OUTSIDE skill_manage that
#     only adds a holder to a name that still resolves (a new extra copy, two skills swapping names)
#     is seen once a refresh lands (owner decision 2026-12-09);
#   - clear_skill_lookup_index() (every skill_manage write, explicit reloads) never waits: it bumps a
#     generation, and the next lookup on that directory waits for one shared rebuild.
_SKILL_LOOKUP_INDEX: dict = {}  # insertion order is build order: the first key is the oldest build
_LOOKUP_INDEX_MAX_DIRS = 64
_LOOKUP_TRUST_SECONDS = 1.0
_SKILL_LOOKUP_LOCK = threading.Lock()  # the two maps and the generation only; never held across a walk
_SKILL_LOOKUP_REFRESH: dict = {}  # realpath -> _RootRefresh
_LOOKUP_GENERATION = 0  # bumped by every clear; a lookup that finds an older generation's index waits for a fresh walk
_GLOB_CHARS = frozenset("*?[]")
_ASCII_SWAP = str.maketrans(string.ascii_lowercase + string.ascii_uppercase,
                            string.ascii_uppercase + string.ascii_lowercase)


class _LookupIndex:
    """One directory's lookup maps plus when it was built and last confirmed. Only ``checked_from`` ever
    changes, forward only, by the thread holding the directory's lock, so a reader that took the index
    from the map sees the maps and their freshness together."""

    __slots__ = ("built_at", "by_filename", "by_folder", "by_frontmatter", "checked_from", "generation",
                 "linked_dirs", "plain", "root_skill", "signature", "skill_mds", "stats")

    def __init__(self, signature, stats, built_at, skill_mds, root_skill, by_folder, by_frontmatter,
                 by_filename, linked_dirs, plain, generation, checked_from):
        self.signature: list = signature
        self.stats: list = stats
        self.built_at: float = built_at  # monotonic end of the build: the TTL runs from here
        self.skill_mds: list = skill_mds  # relative SKILL.md paths in iter_skill_index_files order
        self.root_skill: Optional[int] = root_skill  # the search dir's own SKILL.md (caller's dir name)
        self.by_folder: dict = by_folder
        self.by_frontmatter: dict = by_frontmatter
        self.by_filename: dict = by_filename  # normcase(<file>.md) -> [(relative path, normcased parts)]
        self.linked_dirs: frozenset = linked_dirs  # normcased names of symlinks to directories in the tree
        self.plain: bool = plain  # every directory could be listed and matches names by exact case
        self.generation: int = generation  # _LOOKUP_GENERATION when the build started
        self.checked_from: float = checked_from  # monotonic START of the last build or check that confirmed it


class _RootRefresh:
    """One real directory's refresh: at most one walk runs at a time. ``done_from`` is the start time
    of the last walk that finished without error, so a waiter can tell whether it covers its lookup."""

    __slots__ = ("cond", "done_from", "finished", "running")

    def __init__(self):
        self.cond = threading.Condition(threading.Lock())
        self.running = False
        self.done_from = float("-inf")
        self.finished = 0  # walks ended, with or without error


def clear_skill_lookup_index() -> None:
    """Retire every lookup index (after a skill_manage write or an explicit reload): the next lookup
    asks for a rebuild, and only a walk that starts after this call counts as fresh. Never waits on a
    running walk."""
    global _LOOKUP_GENERATION
    with _SKILL_LOOKUP_LOCK:
        _LOOKUP_GENERATION += 1


def _skill_md_stats(root: str, relative_paths) -> list:
    """Upstream's SKILL.md stamp per path: inode and ctime too, so an atomic same-size replacement
    that keeps the mtime still reads as a change."""
    out = []
    for rel in relative_paths:
        try:
            s = os.stat(os.path.join(root, rel))
            out.append((s.st_mtime_ns, s.st_size, s.st_ino, s.st_ctime_ns))
        except OSError:
            out.append(None)
    return out


def _folds_case(directory: str, names) -> bool:
    """True when *directory* matches names without regard to case (a casefold directory, a
    case-insensitive mount). The literal glob then finds Foo.md for foo; the index, keyed by the
    exact name, would not. Probed with an ASCII-only case change of one entry name: every folding
    filesystem folds ASCII, while a non-ASCII letter may have no partner it folds to. A directory
    whose names have cased letters but no ASCII one cannot be probed and counts as folding.
    Undecodable filenames are opaque on non-strict Linux casefold filesystems: their negative
    probes say nothing about how valid filenames in that directory match."""
    try:
        for name in names:
            name.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return True
    unsure = False
    for name in names:
        other = name.translate(_ASCII_SWAP)
        if other != name:
            # Both spellings as entries means names differ by case here: not folding.
            if other in names:
                return False
            try:
                os.lstat(os.path.join(directory, other))
            except FileNotFoundError:
                return False
            except OSError as exc:
                if exc.errno == errno.ENAMETOOLONG:
                    raise  # the caller's shorter spelling may work
                return True  # inconclusive: retain the original glob
            return True
        unsure = unsure or name.swapcase() != name
    return unsure


def _tree_links(root) -> tuple:
    """``(names of the symlinks to directories, plain)`` for the real directories under *root*, the
    ones rglob walks. *plain* is False when a directory could not be listed or folds case. The glob
    finds a file through a symlinked directory named in its pattern, inside a directory it may enter
    but not list, and under another case in a case-folding directory; the index walk sees none of
    these, so lookups that could differ keep the real glob."""
    linked, plain, stack = set(), True, [str(root)]
    while stack:
        directory = stack.pop()
        names = set()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    names.add(entry.name)
                    try:
                        if entry.is_symlink():
                            if entry.is_dir():
                                linked.add(os.path.normcase(entry.name))
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                    except OSError as exc:
                        if exc.errno == errno.ENAMETOOLONG:
                            raise
                        plain = False
        except OSError as exc:
            if exc.errno == errno.ENAMETOOLONG:
                raise  # canonical spelling can be longer than the caller's usable alias
            plain = False
        if plain and _folds_case(directory, names):
            plain = False
    return frozenset(linked), plain


def _lookup_signature(key: str) -> list:
    """The catalog signature plus what a lookup also depends on. Upstream's entries are
    ``(relative dir, SKILL.md stamp, child dir names)``, keyed on SKILL.md so non-skill churn settles;
    a lookup also finds flat ``<name>.md`` files and does not walk into linked directories, so:

    - every directory below the root adds its own mtime: a flat file added, removed or renamed there,
      or a folder swapped for a link, moves it;
    - the root keeps its SKILL.md stamp next to its ``.md`` files and symlinks by name, instead of its
      mtime: every skill load rewrites ``<root>/.usage.json``, and an index dropped on every load would
      cost more than the walk it replaces.

    The root slot is None when the root cannot be listed (``_indexed_skill_matches`` then keeps the walk)."""
    signature: list = []
    _dir_tree_signature(key, signature)
    if signature:
        try:
            with os.scandir(key) as entries:
                names = tuple(sorted((e.name, e.is_symlink()) for e in entries
                                     if e.name.endswith(".md") or e.is_symlink()))
        except OSError:
            names = None
        root_rel, root_stamp, root_children = signature[0]
        signature[0] = (root_rel, None if names is None else (root_stamp, names), root_children)
        for i in range(1, len(signature)):
            try:
                mtime = os.stat(os.path.join(key, signature[i][0])).st_mtime_ns
            except OSError:
                mtime = None
            signature[i] = (*signature[i], mtime)
    return signature


def _frontmatter_name(skill_md) -> Optional[str]:
    """The frontmatter ``name`` of a regular SKILL.md, else None. Opened without blocking and
    checked on the open file: a FIFO or a device in its place must not hang the build, which a
    lookup can be waiting on. Any failure to read means no name, as in ``_safe_frontmatter``."""
    content, fd = None, None
    try:
        fd = os.open(skill_md, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
        if stat.S_ISREG(os.fstat(fd).st_mode):
            os.set_blocking(fd, True)
            # The outer finally owns fd, even if text-wrapper construction fails.
            with open(fd, encoding="utf-8-sig", errors="replace", closefd=False) as handle:
                content = handle.read()
    except Exception as exc:
        content = None  # a read or wrapper-close failure invalidates the entire read
        if isinstance(exc, OSError) and exc.errno == errno.ENAMETOOLONG:
            raise  # the index must fall back rather than cache an omitted alias
    finally:
        if fd is not None:
            try:
                os.close(fd)  # once only: an error can still mean this fd was released
            except OSError:
                content = None
    if content is None:
        return None
    frontmatter = _safe_frontmatter(content=content)
    name = frontmatter.get("name") if isinstance(frontmatter, dict) else None
    return name if isinstance(name, str) else None


def _build_lookup_index(key: str) -> _LookupIndex:
    """Signature and stats first, then read: a write racing the build shows as a change next call.
    The TTL runs from the end of the build, so a slow build is not stale the moment it is done. The
    generation and start time are taken before anything is read, so a clear or a change during the
    build always wins over what the build saw. In the gateway the walk runs in a child process
    (``_build_lookup_fields_in_child``); any failure there falls back to the walk in this process."""
    generation, started = _LOOKUP_GENERATION, time.monotonic()
    fields = _build_lookup_fields_in_child(key) if _lookup_child_enabled() else None
    if fields is None:
        fields = _build_lookup_fields(key)
    (signature, stats, skill_mds, root_skill, by_folder, by_frontmatter, by_filename, linked_dirs,
     plain) = fields
    return _LookupIndex(signature, stats, time.monotonic(), skill_mds, root_skill, by_folder, by_frontmatter,
                        by_filename, linked_dirs, plain, generation, started)


# The gateway is one Python process for every profile, and every profile's skills dir is the same
# tree. A build makes thousands of system calls; each gives the GIL up and waits to get it back
# behind the gateway's other threads, so a build that takes about 1 s alone took about 5 minutes
# under evening load while every lookup that needed it waited. In the gateway the walk runs in a
# child process of the same interpreter and import path, which hands back the finished maps.
# HERMES_SKILL_LOOKUP_SUBPROCESS=0 turns it off; CLI, TUI and tests keep the in-process walk.
_LOOKUP_CHILD_TIMEOUT_SECONDS = 120.0
# The child imports tools.skills_tool from disk, which after an in-place update can be newer than the
# code this process loaded: a reply in another format is refused and the walk runs in-process.
_LOOKUP_CHILD_FORMAT = 1
_LOOKUP_CHILD_CODE = (
    "import json, sys\n"
    "sys.path[:] = json.loads(sys.argv[1])\n"
    "from tools.skills_tool import _child_lookup_payload\n"
    "sys.stdout.buffer.write(_child_lookup_payload(sys.argv[2]))\n"
    "sys.stdout.buffer.flush()\n"
)
_LOOKUP_FIELD_TYPES = (list, list, list, (int, type(None)), dict, dict, dict, frozenset, bool)


class _ChildNameTooLong(OSError):
    """The child's walk hit ENAMETOOLONG: raised here exactly as the in-process walk would raise it."""


def _child_interpreter_flags() -> list:
    """The interpreter options -I would drop that change what the child reads or writes: no
    bytecode writes, a pycache prefix, UTF-8 mode (filename decoding)."""
    flags = []
    if sys.dont_write_bytecode:
        flags.append("-B")
    if getattr(sys, "pycache_prefix", None):
        flags += ["-X", f"pycache_prefix={sys.pycache_prefix}"]
    if sys.flags.utf8_mode:
        flags += ["-X", "utf8"]
    return flags


def _lookup_child_enabled() -> bool:
    if not os.environ.get("_HERMES_GATEWAY"):
        return False
    switch = os.environ.get("HERMES_SKILL_LOOKUP_SUBPROCESS", "1").strip().lower()
    return switch not in {"0", "false", "no", "off"}


_PROCESS_RELATIVE_PREFIXES = ("/proc/", "/dev/fd/", "/dev/std")


def _process_relative(path: str) -> bool:
    return path == "/proc" or path.startswith(_PROCESS_RELATIVE_PREFIXES)


def _resolves_through_process(path: str, limit: int = 40) -> bool:
    """True when resolving *path* (absolute) names /proc or /dev/fd at any step: each component and
    every link text along the chain, followed one hop at a time the way the kernel resolves it. A
    realpath alone misses a chain such as ``x -> /tmp/hop -> /proc/self/fd/0``, whose end is a
    real file in the parent but another file in the child."""
    resolved, pending, hops = "/", [part for part in path.split("/") if part], 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            resolved = os.path.dirname(resolved) or "/"
            continue
        candidate = os.path.join(resolved, part)
        if _process_relative(candidate):
            return True
        try:
            if not os.path.islink(candidate):
                resolved = candidate
                continue
            target = os.readlink(candidate)
        except OSError:
            return False
        hops += 1
        if hops > limit or _process_relative(target):
            return hops <= limit
        if os.path.isabs(target):
            resolved = "/"
        pending[:0] = [p for p in target.split("/") if p]
    return False


def _tree_has_process_relative_link(key: str) -> bool:
    """True when *key* or any link the index walk can reach resolves through /proc or /dev/fd: those
    name the caller's own descriptors, cwd or root, which a child process does not share (Astra r47
    pass 1). Prunes what the index walk prunes (excluded dirs, a skill's support dirs, directories
    already entered). Runs in the child only, where its system calls cost the gateway nothing."""
    from agent.skill_utils import EXCLUDED_SKILL_DIRS, SKILL_SUPPORT_DIRS

    if _resolves_through_process(os.path.abspath(key)):
        return True
    seen, stack = {os.path.realpath(key)}, [key]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as it:
                entries = list(it)
        except OSError:
            continue
        has_skill_md = any(entry.name == "SKILL.md" for entry in entries)
        for entry in entries:
            try:
                is_link = entry.is_symlink()
                if is_link and _resolves_through_process(os.path.abspath(entry.path)):
                    return True
                if not entry.is_dir():
                    continue
                if entry.name in EXCLUDED_SKILL_DIRS or (has_skill_md and entry.name in SKILL_SUPPORT_DIRS):
                    continue
                target = os.path.realpath(entry.path)
                if target in seen:
                    continue
                seen.add(target)
                stack.append(entry.path)
            except OSError:
                continue
    return False


def _child_lookup_payload(key: str) -> bytes:
    """Run in the child: the build's walk, marshalled (tuples, frozensets and ints keep their
    types, so the parent's ``==`` checks against a fresh signature still hold). A tree with a
    process-relative link is handed back to the parent's own walk."""
    if _tree_has_process_relative_link(key):
        return marshal.dumps(("in-process", "process-relative link"))
    try:
        return marshal.dumps(("ok", _LOOKUP_CHILD_FORMAT, _build_lookup_fields(key)))
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return marshal.dumps(("oserror", errno.ENAMETOOLONG))
        raise


def _build_lookup_fields_in_child(key: str) -> Optional[tuple]:
    """The build's fields from a child process, or None (logged) to build in this process."""
    try:
        done = subprocess.run(
            [sys.executable, "-I", *_child_interpreter_flags(), "-c", _LOOKUP_CHILD_CODE,
             json.dumps(sys.path), key],
            stdin=subprocess.DEVNULL, capture_output=True,
            timeout=_LOOKUP_CHILD_TIMEOUT_SECONDS, check=False)
        if done.returncode != 0:  # exit status only: a traceback's text is not logged
            raise RuntimeError(f"child exited {done.returncode}")
        # Our own child, same interpreter; marshal builds data, never runs it, and every field's
        # type is checked below before anything uses it.
        reply = marshal.loads(done.stdout)  # noqa: S302
        status, value = reply[0], reply[-1]
        if status == "oserror" and value == errno.ENAMETOOLONG:
            raise _ChildNameTooLong(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), key)
        if status == "in-process":
            logger.warning("Skill lookup index of %s is built in-process (%s)", key, value)
            return None
        if (status != "ok" or len(reply) != 3 or reply[1] != _LOOKUP_CHILD_FORMAT
                or not isinstance(value, tuple) or len(value) != len(_LOOKUP_FIELD_TYPES)
                or not all(isinstance(v, t) for v, t in zip(value, _LOOKUP_FIELD_TYPES))):
            raise ValueError("unexpected reply from the child")
        return value
    except _ChildNameTooLong:
        raise
    except Exception as exc:
        logger.warning("Skill lookup index build in a child process failed (%s: %s); building in-process",
                       type(exc).__name__, exc)
        return None


def _build_lookup_fields(key: str) -> tuple:
    """The walk of one build: ``(signature, stats, skill_mds, root_skill, by_folder, by_frontmatter,
    by_filename, linked_dirs, plain)``. Reads only *key*; safe to run in a child process."""
    from agent.skill_utils import iter_skill_index_files
    root = Path(key)
    signature = _lookup_signature(key)
    skill_mds = [os.path.relpath(smd, key) for smd in iter_skill_index_files(root, "SKILL.md")]
    stats = _skill_md_stats(key, skill_mds)
    root_skill = None
    by_folder: dict = {}
    by_frontmatter: dict = {}
    for i, rel in enumerate(skill_mds):
        folder = os.path.dirname(rel)
        if folder:
            by_folder.setdefault(os.path.basename(folder), []).append(i)
        else:
            root_skill = i
        if (fm_name := _frontmatter_name(os.path.join(key, rel))) is not None:
            by_frontmatter.setdefault(fm_name, []).append(i)
    # Same unpruned walk as today's rglob("<name>.md"), once per build; filters run per lookup.
    by_filename: dict = {}
    for md in root.rglob("*.md"):
        parts = md.relative_to(root).parts
        normed = tuple(os.path.normcase(part) for part in parts)
        by_filename.setdefault(normed[-1], []).append((os.path.join(*parts), normed))
    linked_dirs, plain = _tree_links(key)
    return (signature, stats, skill_mds, root_skill, by_folder, by_frontmatter, by_filename, linked_dirs,
            plain)


def _index_is_current(key: str, index: _LookupIndex) -> bool:
    """The tree walk: True while the lookup signature and every indexed SKILL.md stamp still match."""
    return _lookup_signature(key) == index.signature and _skill_md_stats(key, index.skill_mds) == index.stats


def _index_fresh(index: Optional[_LookupIndex], floor: float) -> bool:
    """True when no refresh is due: *index* was built in the current generation (no clear since its
    build started), is younger than the TTL, and a walk that started at or after *floor* confirmed it."""
    return (index is not None and index.generation == _LOOKUP_GENERATION
            and time.monotonic() - index.built_at < _SKILLS_CACHE_TTL_SECONDS
            and index.checked_from >= floor)


def _refresh_state(key: str) -> _RootRefresh:
    with _SKILL_LOOKUP_LOCK:
        state = _SKILL_LOOKUP_REFRESH.get(key)
        if state is None:
            while len(_SKILL_LOOKUP_REFRESH) >= _LOOKUP_INDEX_MAX_DIRS:
                # A dropped state whose walk still runs only allows one extra concurrent walk of that dir.
                del _SKILL_LOOKUP_REFRESH[next(iter(_SKILL_LOOKUP_REFRESH))]
            state = _SKILL_LOOKUP_REFRESH[key] = _RootRefresh()
        return state


def _publish_lookup_index(key: str, index: _LookupIndex) -> None:
    """Publish *index* unless a walk that started later already published one (walks of one directory
    overlap only after its refresh state was evicted). One built before a clear is still published: its
    old generation makes the next lookup that uses it look again on a fresh walk."""
    with _SKILL_LOOKUP_LOCK:
        current = _SKILL_LOOKUP_INDEX.get(key)
        if current is not None and current.checked_from > index.checked_from:
            return
        _SKILL_LOOKUP_INDEX.pop(key, None)
        while len(_SKILL_LOOKUP_INDEX) >= _LOOKUP_INDEX_MAX_DIRS:
            del _SKILL_LOOKUP_INDEX[next(iter(_SKILL_LOOKUP_INDEX))]
        _SKILL_LOOKUP_INDEX[key] = index


def _confirm_or_build(key: str) -> None:
    """The walk: confirm the published index (its ``checked_from`` moves to when this walk started)
    or publish a fresh build. Only the thread that set ``running`` on the directory's refresh calls it.
    A canonical path too long for the OS drops the index, so lookups take the caller's walk."""
    index = _SKILL_LOOKUP_INDEX.get(key)
    generation, started = _LOOKUP_GENERATION, time.monotonic()
    try:
        if (index is not None and index.generation == generation
                and started - index.built_at < _SKILLS_CACHE_TTL_SECONDS and _index_is_current(key, index)):
            index.checked_from = max(index.checked_from, started)
            return
        _publish_lookup_index(key, _build_lookup_index(key))
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG:
            raise
        with _SKILL_LOOKUP_LOCK:  # a shorter caller spelling can still work: publish nothing
            _SKILL_LOOKUP_INDEX.pop(key, None)


def _run_refresh(key: str, state: _RootRefresh) -> None:
    """Run one walk for *state* (whose ``running`` this thread set) and wake its waiters. A failed walk
    does not count as done, so a waiter starts its own walk and sees the error itself."""
    started = time.monotonic()
    ok = False
    try:
        _confirm_or_build(key)
        ok = True
    finally:
        with state.cond:
            state.running = False
            state.finished += 1
            if ok:
                state.done_from = max(state.done_from, started)
            state.cond.notify_all()


def _refresh_quietly(key: str, state: _RootRefresh) -> None:
    try:
        _run_refresh(key, state)
    except Exception:
        logger.debug("Background skill lookup refresh of %s failed", key, exc_info=True)


def _refresh_in_background(key: str) -> None:
    """Start a walk of *key* in a daemon thread unless one is already running. Never waits."""
    state = _refresh_state(key)
    with state.cond:
        if state.running:
            return
        state.running = True
    try:
        # Path work only, but carry the caller's context so nothing scoped reads another profile's.
        threading.Thread(target=contextvars.copy_context().run, args=(_refresh_quietly, key, state),
                         name="skill-lookup-refresh", daemon=True).start()
    except Exception:
        logger.debug("Could not start a skill lookup refresh of %s", key, exc_info=True)
        with state.cond:
            state.running = False
            state.cond.notify_all()


def _refresh_and_wait(key: str, since: Optional[float]) -> None:
    """Return once a walk of *key* that started at or after *since* has finished, or (*since* None, a
    cold start) once an index is published or any walk this caller waited on has ended. Waiters share
    walks: a caller runs one itself only when none is running, so however many wait, each waits for
    at most the running walk and the one after it."""
    state = _refresh_state(key)
    with state.cond:
        seen = state.finished
        while not (state.done_from >= since if since is not None
                   else key in _SKILL_LOOKUP_INDEX or state.finished != seen):
            if not state.running:
                state.running = True
                break
            state.cond.wait()
        else:
            return
    _run_refresh(key, state)


def _lookup_index(search_dir: Path, checked: Optional[dict] = None, since: Optional[float] = None,
                  report: Optional[dict] = None) -> Optional[_LookupIndex]:
    """The published index of *search_dir*'s real directory. Without *since* it answers at once and
    starts a background refresh when one is due; with *since*, or when no index exists yet, it waits
    for a walk that started at or after then. *checked* holds the indexes one lookup already took, so
    two search dirs that are the same directory are looked at once. *report* gets ``trusted`` when
    the index answered without a walk that started during this call, and ``stale`` when a clear has
    retired it: only then can a not-found, a vanished match or any answer of a retired index be stale
    (``_collect_skill_candidates`` looks once more with *since*)."""
    key = os.path.realpath(search_dir)
    if checked is not None and key in checked:
        return checked[key]
    began = time.monotonic()
    index = _SKILL_LOOKUP_INDEX.get(key)
    if since is not None or index is None:
        _refresh_and_wait(key, since)
        index = _SKILL_LOOKUP_INDEX.get(key)
    elif not _index_fresh(index, began - _LOOKUP_TRUST_SECONDS):
        _refresh_in_background(key)
    if report is not None and index is not None and index.checked_from < began:
        report["trusted"] = True
        if index.generation != _LOOKUP_GENERATION:
            # A clear (a skill_manage write) retired it after it was built: what it says, hit or miss,
            # is not an answer until a walk that started after this call confirms it.
            report["stale"] = True
    if checked is not None:
        checked[key] = index
    return index


def _still_walked(skill_md: Path, search_dir: Path) -> bool:
    """False when *skill_md* now sits in a support dir (references, templates, ...) of a directory
    that holds a SKILL.md: the catalog walk skips those. A directory below the signature depth can
    gain a SKILL.md without the index noticing, so this rule is read from disk for every cached hit."""
    from agent.skill_utils import SKILL_SUPPORT_DIRS
    try:
        parts = skill_md.parent.relative_to(search_dir).parts
    except ValueError:
        return True
    at = search_dir
    for part in parts:
        if part in SKILL_SUPPORT_DIRS:
            owner = at / "SKILL.md"
            if os.path.lexists(owner) and not os.path.isdir(owner):
                return False
        at = at / part
    return True


def _below_a_link(search_dir: Path, rel: str, named: int = 1) -> bool:
    """True when a folder that the flat-file glob crosses recursively, between *search_dir* and the
    indexed file *rel*, is now a link: the glob does not descend through one, so such a file was
    listed before its folder was swapped for a link. The last *named* parts of *rel* are the ones a
    qualified pattern names (``cat/doc`` names ``cat`` and ``doc.md``); the glob follows a link there."""
    parts = PurePosixPath(rel).parts[:-named]
    return any(os.path.islink(search_dir.joinpath(*parts[:k])) for k in range(1, len(parts) + 1))


def _owned_when_indexed(rel: str, skill_dirs: set) -> bool:
    """True when the flat file *rel* was not a candidate when the index was built: a folder above it
    held a SKILL.md then (package-owned markdown, which includes a skill's support dirs). Decided from
    the index, not the disk: a vanished file whose folder gained a SKILL.md since was a candidate."""
    parts = PurePosixPath(rel).parts
    return any("/".join(parts[:k]) in skill_dirs for k in range(1, len(parts)))


def _indexed_skill_matches(search_dir: Path, name: str, checked: Optional[dict] = None,
                           since: Optional[float] = None, report: Optional[dict] = None):
    """``(skill_mds, flat_mds)`` exactly as the tree walk and ``rglob(f"{name}.md")`` find them, or
    None when *name* holds glob characters or odd segments (those keep today's walk)."""
    parts = name.split("/")
    if _GLOB_CHARS.intersection(name) or "\\" in name or any(p in ("", ".", "..") for p in parts):
        return None
    index = _lookup_index(search_dir, checked, since, report)
    if index is None or not index.signature or index.signature[0][1] is None:
        # The caller may reach an open-directory alias whose canonical parents are inaccessible.
        # An unreadable canonical root is not evidence that its caller-spelled tree is empty.
        return None
    if index.linked_dirs and len(os.fsencode(os.path.realpath(search_dir))) > len(os.fsencode(search_dir)):
        # The catalog follows directory links but the flat-file walk does not. A canonical
        # walk can silently skip a too-long path inside one: only the shorter caller walk
        # can decide which frontmatter aliases exist in that subtree.
        return None
    hits = {*index.by_folder.get(name, ()), *index.by_frontmatter.get(name, ())}
    if index.root_skill is not None and search_dir.name == name:
        hits.add(index.root_skill)
    hits = sorted(hits)
    if any(index.skill_mds[i].startswith(skill_utils.RESTORE_BACKUPS_DIR + os.sep) for i in hits):
        # A repair can retire an archived copy in place, by its record file alone, and nothing about the
        # copy itself changes. The walk reads that record, so it decides whether the copy is still a skill.
        return None
    if any(os.path.islink(search_dir / index.skill_mds[i])
           and (search_dir / index.skill_mds[i]).parent.name != name for i in hits):
        # A canonical-root read can follow a final-file link that exceeds the caller path's
        # symlink budget. Let the original walk decide frontmatter-only hits on such files.
        return None
    want = tuple(os.path.normcase(p) for p in parts[:-1]) + (os.path.normcase(parts[-1] + ".md"),)
    # lexists per hit, as the literal glob does: a file deleted where the signature cannot see it, or
    # one in a directory that can be listed but not entered, is not a candidate.
    named = [rel for rel, normed in index.by_filename.get(want[-1], ()) if normed[-len(want):] == want]
    flat, stale, skill_dirs = [], False, None
    for rel in named:
        md = search_dir / rel
        if os.path.lexists(md) and not _below_a_link(search_dir, rel, len(want)):
            flat.append(md)
        elif md.name != "SKILL.md":
            if skill_dirs is None:
                skill_dirs = {PurePosixPath(r).parent.as_posix() for r in index.skill_mds}
            if not _owned_when_indexed(rel, skill_dirs):
                stale = True  # a file the caller offered vanished, or a folder above it became a link
    if not index.plain or (len(parts) > 1 and (len(flat) > 1 or index.linked_dirs.intersection(want[:-1]))):
        # A qualified pattern is matched under each directory in walk order, the index lists files in
        # the order their own directory is walked: with several copies only the real glob has today's
        # order. The glob also follows a symlinked directory named in the pattern, finds a file in a
        # directory it cannot list, and matches under another case in a case-folding directory; the
        # index walk sees none of these.
        flat = list(_iter_legacy_flat_md(search_dir, f"{name}.md"))
    skill_mds = []
    for i in hits:
        rel = index.skill_mds[i]
        smd = search_dir / rel
        try:
            mode = os.lstat(smd).st_mode
        except OSError:  # gone (os.path.lexists semantics)
            stale = True
            continue
        if stat.S_ISDIR(mode) or (stat.S_ISLNK(mode) and os.path.isdir(smd)):
            # replaced by a directory or a link to one: the walk does not list it as a skill file
            stale = True
            continue
        by_folder = search_dir.name == name if i == index.root_skill else os.path.basename(os.path.dirname(rel)) == name
        if (not by_folder and _skill_md_stats(str(search_dir), [rel]) != [index.stats[i]]
                and _frontmatter_name(str(smd)) != name):
            stale = True  # matched only by a frontmatter name it no longer has
            continue
        if _still_walked(smd, search_dir):
            skill_mds.append(smd)
    if stale and report is not None:
        report["stale"] = True
    return skill_mds, flat


def _collect_skill_candidates(name, local_category_name, all_dirs):
    """ALL (skill_dir, skill_md) candidates across every dir and lookup strategy (direct path,
    recursive by dir / frontmatter name, legacy flat <name>.md), deduped by resolved path.
    Every copy is returned so the caller resolves them via ``agent.skill_utils.pick_skill_candidate``
    (cross-tier precedence; a same-tier tie of different skills is refused, never guessed).

    A pass served from an index that no walk confirmed during this call (see _LOOKUP_TRUST_SECONDS)
    is redone once against walks that start after this call began when it found nothing, when a file
    it matched failed its check, or when a clear retired the index: a skill added, moved, renamed or
    deleted since the last walk, and any skill_manage write, is then seen on the next call."""
    began, report = time.monotonic(), {}
    candidates = _collect_skill_candidates_pass(name, local_category_name, all_dirs, report=report)
    if report.get("trusted") and (not candidates or report.get("stale")):
        candidates = _collect_skill_candidates_pass(name, local_category_name, all_dirs, since=began)
    return candidates


def _collect_skill_candidates_pass(name, local_category_name, all_dirs, *, since: Optional[float] = None,
                                   report: Optional[dict] = None):
    """One pass of ``_collect_skill_candidates``; *since* and *report* pass through to ``_lookup_index``."""
    from agent.skill_utils import iter_skill_index_files
    candidates: list[tuple[Optional[Path], Path]] = []
    seen_md: set = set()
    checked: dict = {}  # lookup indexes already taken for this call, by real directory

    def _record(sd: Optional[Path], smd: Path) -> None:
        key = smd
        with suppress(Exception):
            key = smd.resolve()
        if key not in seen_md:
            seen_md.add(key)
            candidates.append((sd, smd))

    def _record_direct(direct_path: Path, search_root: Path) -> None:  # "mlops/axolotl" / "axolotl" or its flat .md sibling
        flat = direct_path.with_suffix(".md")
        if not _is_skill_support_path(direct_path) and direct_path.is_dir() and (direct_path / "SKILL.md").exists():
            _record(direct_path, direct_path / "SKILL.md")
        elif (flat.exists() and not _is_skill_support_path(flat)
              and not _is_package_owned_markdown(flat, search_root)):
            _record(None, flat)

    for search_dir in all_dirs:
        for direct in filter(None, (name, local_category_name)):  # "p:x" with no plugin p → "p/x"
            _record_direct(search_dir / direct, search_dir)
        # Recursive by directory name plus frontmatter `name:` — skills_list()
        # exposes the frontmatter name, so skill_view(name) must accept it too.
        if (indexed := _indexed_skill_matches(search_dir, name, checked, since, report)) is not None:
            skill_hits, flat_hits = indexed
        else:
            skill_hits = [
                smd for smd in iter_skill_index_files(search_dir, "SKILL.md")
                if smd.parent.name == name or _declared_skill_name(smd, name, stat_cache=False) == name]
            flat_hits = _iter_legacy_flat_md(search_dir, f"{name}.md")
        for found_skill_md in skill_hits:
            _record(found_skill_md.parent, found_skill_md)
        # Legacy flat <name>.md anywhere under the dir. Markdown owned by an ancestor
        # directory skill loads through file_path and must not shadow a real skill.
        for found_md in flat_hits:
            if (found_md.name != "SKILL.md" and not _is_skill_support_path(found_md)
                    and not _is_package_owned_markdown(found_md, search_dir)):
                _record(None, found_md)
    return candidates


# (support dir, globs, recursive, files only) — order is the linked_files key order.
_LINKED_FILE_SPECS = (
    ("references", ["*.md"], False, False),
    ("templates", ["*.md", "*.py", "*.yaml", "*.yml", "*.json", "*.tex", "*.sh"], True, False),
    ("assets", ["*"], True, True),
    ("scripts", ["*.py", "*.sh", "*.bash", "*.js", "*.ts", "*.rb"], False, False))


def _skill_linked_files(skill_dir: Optional[Path]) -> dict:
    """references/templates/assets/scripts of a directory skill (empty groups dropped)."""
    if skill_dir is None:
        return {}
    files: dict = {}
    for sub, globs, recursive, files_only in _LINKED_FILE_SPECS:
        base = skill_dir / sub
        found = [
            f.relative_to(skill_dir).as_posix() for g in globs if base.exists()
            for f in (base.rglob(g) if recursive else base.glob(g))
            if not files_only or f.is_file()]
        if found:
            files[sub] = found
    return files


def _skill_readiness(frontmatter: dict[str, Any], skill_name: str) -> tuple[dict, dict]:
    """Resolve required env vars / credential files (prompting for secrets where the surface
    allows) and register what's available for sandboxes. Returns ``(fields, extras)``: fields go
    before the readiness extras in the skill_view result — key order is tool output."""
    required_env_vars = _get_required_environment_variables(frontmatter)
    from terminal_backends.terminal_scope import terminal_env
    backend = str(terminal_env("TERMINAL_ENV", "local")).strip().lower() or "local"
    env_snapshot = load_env()
    missing_required_env_vars = [
        e for e in required_env_vars
        if not e.get("optional") and not _is_env_var_persisted(e["name"], env_snapshot)]
    capture_result = _capture_required_environment_variables(skill_name, missing_required_env_vars)
    if missing_required_env_vars:  # re-read: a successful capture persisted into .env
        env_snapshot = load_env()
    still_missing = set(capture_result["missing_names"])
    remaining = [
        e["name"] for e in required_env_vars if not e.get("optional")
        and (e["name"] in still_missing or not _is_env_var_persisted(e["name"], env_snapshot))]
    setup_needed = bool(remaining)
    # Only vars actually set pass through to sandboxed execution (execute_code, terminal).
    refused: list[str] = []
    if available_env_names := [e["name"] for e in required_env_vars if e["name"] not in remaining]:
        try:
            from terminal_backends.env_passthrough import register_env_passthrough
            refused = register_env_passthrough(available_env_names)
        except Exception:
            logger.debug("Could not register env passthrough for skill %s", skill_name, exc_info=True)
    # Credential files for remote sandboxes: existing host files are registered,
    # missing ones flag setup_needed.
    required_cred_files_raw = frontmatter.get("required_credential_files", [])
    missing_cred_files: list = []
    if isinstance(required_cred_files_raw, list) and required_cred_files_raw:
        try:
            from terminal_backends.credential_files import register_credential_files
            missing_cred_files = register_credential_files(required_cred_files_raw)
            setup_needed = setup_needed or bool(missing_cred_files)
        except Exception:
            logger.debug("Could not register credential files for skill %s", skill_name, exc_info=True)
    status = SkillReadinessStatus.SETUP_NEEDED if setup_needed else SkillReadinessStatus.AVAILABLE
    fields = {
        "required_environment_variables": required_env_vars, "required_commands": [],
        "missing_required_environment_variables": remaining,
        "missing_credential_files": missing_cred_files, "missing_required_commands": [],
        "setup_needed": setup_needed, "setup_skipped": capture_result["setup_skipped"],
        "readiness_status": status.value}
    extras: dict = {}
    if setup_help := next((e["help"] for e in required_env_vars if e.get("help")), None):
        extras["setup_help"] = setup_help
    if capture_result["gateway_setup_hint"]:
        extras["gateway_setup_hint"] = capture_result["gateway_setup_hint"]
    if refused:  # otherwise the skill's commands fail auth with no hint why
        extras["env_passthrough_refused"] = (
            f"{', '.join(refused)} is a Hermes-managed credential and is never passed to the "
            "terminal or execute_code; commands in this skill that need it will not see it.")
    missing_items = [f"env ${n}" for n in remaining] + [f"file {p}" for p in missing_cred_files]
    if setup_needed and (setup_note := _build_setup_note(status, missing_items, setup_help)):
        if _is_remote_env_backend(backend):
            setup_note = f"{setup_note} {backend.upper()}-backed skills need these requirements available inside the remote environment as well."
        extras["setup_note"] = setup_note
    return fields, extras


def _owning_search_dir(skill_md: Path, all_dirs) -> Optional[Path]:
    """Most specific search dir containing *skill_md*, compared lexically: a symlinked entry
    belongs to the root that exposes it, not to the root its target lives in."""
    owners = [Path(d) for d in all_dirs if skill_md.is_relative_to(d)]
    return max(owners, key=lambda d: len(d.parts), default=None)


def locate_skill(name: str, local_category_name: Optional[str], roots):
    """Unique on-disk skill for *name* over ``(tier, dir)`` *roots*: cross-tier precedence
    (project > local > create_dir > external, shadowed copies logged), same-tier collision refusal,
    same-root identical-copy ranking, quarantine gate, not-found listing, revoked-list gate. ``(error_json, skill_dir,
    skill_md)``; skill_md set iff no error."""
    from agent.skill_utils import AMBIGUOUS_SKILL_PREFIX, TIER_PROJECT, pick_skill_candidate, skill_candidate_rank
    all_dirs = [d for _t, d in roots]
    if not all_dirs:
        return _fail(
            "Skills directory does not exist yet. It will be created on first install."), None, None
    candidates = _collect_skill_candidates(name, local_category_name, all_dirs)
    if candidates:  # revoked copies leave first, so they contest no name; alone, they give the reason
        home = _skills_dir().parent
        skill_revocation.refresh_in_background(home, candidates[0][1])
        refusals = [skill_revocation.load_refusal(smd, sd, home) for sd, smd in candidates]
        if all(refusals):
            return _fail(refusals[0], revoked=True), None, None
        candidates = [c for c, refusal in zip(candidates, refusals) if not refusal]
    tier_of = {d: t for t, d in roots}
    if len(candidates) > 1:
        owned = [(c, _owning_search_dir(c[1], all_dirs)) for c in candidates]
        won, contenders = pick_skill_candidate([
            (tier_of[root], str(root), skill_candidate_rank(c[1], root), c[1]) for c, root in owned])
        if won is not None:
            if dropped := [str(smd) for i, (_sd, smd) in enumerate(candidates) if i != won]:
                logger.info("Skill '%s' resolved to %s by precedence (project > local > create_dir > "
                            "external_dirs, then identical same-root copies); not loaded: %s",
                            name, candidates[won][1], "; ".join(dropped))
            candidates = [candidates[won]]
        else:
            candidates = [candidates[i] for i in contenders]
    if len(candidates) > 1:
        paths = [str(smd) for _, smd in candidates]
        # A root-level copy's path IS the bare name, so it can't disambiguate itself.
        load_names = sorted({_owned_relative(sd, smd, all_dirs) for sd, smd in candidates} - {name})
        logger.warning("Skill name collision for '%s': %d candidates — %s", name, len(candidates), "; ".join(paths))
        return _fail(
            f"{AMBIGUOUS_SKILL_PREFIX}'{name}': "
            + (f"use one of {', '.join(load_names)}. " if load_names else "")
            + f"{len(candidates)} different skills share this name in the same skills directory tier; "
            "refusing to guess.",
            matches=paths, load_names=load_names,
            hint="Pass the exact relative path instead of the bare name, or rename one of the "
            "colliding skills so each name is unique."), None, None
    skill_dir, skill_md = candidates[0] if candidates else (None, None)
    # Quarantine gate: a project-tier skill with a dangerous scan verdict must not
    # load even by explicit name (same chokepoint the index and skills_list use).
    if skill_md is not None and tier_of.get(_owning_search_dir(skill_md, all_dirs)) == TIER_PROJECT:
        from agent.skill_utils import is_quarantined_project_skill
        if is_quarantined_project_skill(skill_md):
            return _fail(
                f"Project skill '{name}' is quarantined: the security scan flagged its content as "
                "dangerous. It will not load until the repo's skill content changes and passes a re-scan.",
                hint="Inspect the skill in the repo checkout, or untrust the repo with "
                "`hermes skills untrust`."), None, None
    if not skill_md or not skill_md.exists():
        available = [s["name"] for s in sort_skills(find_all_skills())[:20]]
        return _fail(f"Skill '{name}' not found.", available_skills=available,
                     hint="Use skills_list to see all available skills"), None, None
    return None, skill_dir, skill_md


def _owned_relative(skill_dir: Optional[Path], skill_md: Path, all_dirs) -> str:
    """Exact load path of a candidate: its skill dir (or flat ``.md`` stem) relative to its root."""
    root = _owning_search_dir(skill_md, all_dirs)
    target = skill_dir if skill_dir is not None else skill_md.with_suffix("")
    return target.relative_to(root).as_posix() if root is not None else str(target)


def _log_security_warnings(name: str, skill_md: Path, content: str, all_dirs, active_skills_dir):
    """Warn (never block) when loaded from outside the trusted dirs (project + local + external)
    and/or when common prompt-injection patterns appear. The check is on the RESOLVED path:
    every candidate is built as ``<search_dir>/...`` so a lexical test can never fire, and a
    SKILL.md symlinked to a file outside every root is exactly what this guards against."""
    trusted_dirs = [active_skills_dir.resolve()]
    with suppress(Exception):
        trusted_dirs.extend(d.resolve() for d in all_dirs)
    warnings = []
    if not _under_any(skill_md, trusted_dirs):
        warnings.append(f"skill file is outside the trusted skills directory (~/.hermes/skills/): {skill_md}")
    if any(p in content.lower() for p in _INJECTION_PATTERNS):
        warnings.append("skill content contains patterns that may indicate prompt injection")
    if warnings:
        logger.warning("Skill security warning for '%s': %s", name, "; ".join(warnings))


@_host_skills
def skill_view(
    name: str, file_path: str | None = None, task_id: str | None = None, preprocess: bool = True) -> str:
    """View a skill (SKILL.md) or a file within its directory, as JSON. ``name`` is a skill name
    or path ("axolotl", "03-fine-tuning/axolotl"); "<plugin>:<skill>" resolves plugin-provided
    skills. ``preprocess`` applies the configured SKILL.md template / inline shell rendering;
    slash/preload callers render the message themselves."""
    try:
        # Validate before the ':' dispatch so a Windows drive path (C:\skills\foo) can't be
        # reinterpreted as a plugin namespace.
        if lookup_error := skill_lookup_path_error(name):
            return _fail(lookup_error, hint=_LOOKUP_HINT)
        local_category_name: str | None = None
        if ":" in name:  # managed gateway guides and the plugin registry; bare names use the flat-tree scan below
            served, local_category_name = _resolve_qualified_skill(name, file_path, task_id, preprocess)
            if served is not None:
                return served
        # The fall-through form (namespace/bare) joins onto each search dir too; re-validate it
        # since `bare` is not namespace-checked.
        if local_category_name and (lookup_error := skill_lookup_path_error(local_category_name)):
            return _fail(lookup_error, hint=_LOOKUP_HINT)
        roots, active_skills_dir = skill_search_dirs()
        all_dirs = [d for _t, d in roots]
        error, skill_dir, skill_md = locate_skill(name, local_category_name, roots)
        if error is not None:
            return error
        try:  # read once — reused for platform check and main content
            content = _read_skill_text(skill_md)
        except Exception as e:
            return _fail(f"Failed to read skill '{name}': {e}")
        _log_security_warnings(name, skill_md, content, all_dirs, active_skills_dir)
        frontmatter = _safe_frontmatter(content=content)
        if not skill_matches_platform(frontmatter):
            return _fail(f"Skill '{name}' is not supported on this platform.", readiness_status=SkillReadinessStatus.UNSUPPORTED.value)
        resolved_name = frontmatter.get("name", skill_md.parent.name)
        # Disabled by declared name, or by the exact path that IS this copy's load name (a same-tier
        # duplicate's row) — whatever alias reached it; an unrelated copy at that path elsewhere is not.
        rel = _owned_relative(skill_dir, skill_md, all_dirs)
        if _is_skill_disabled(resolved_name, rel) and (_is_skill_disabled(resolved_name) or any(
                e["path"] == skill_md and e["load_name"] == rel for e in _skill_catalog(skip_disabled=True, include_hidden=True))):
            return _fail(f"Skill '{resolved_name}' is disabled. Enable it with `hermes skills` or inspect the files directly on disk.")
        if file_path and skill_dir:
            return _serve_skill_file(
                skill_dir, file_path, name, list_available=True, mark_read=True,
                hint="Use a relative path within the skill directory")
        # tags/related_skills: metadata.hermes.* (agentskills.io) first, then top-level.
        metadata = frontmatter.get("metadata")
        hermes_meta = (metadata.get("hermes", {}) or {}) if isinstance(metadata, dict) else {}
        tags, related_skills = (
            _parse_tags(hermes_meta.get(k) or frontmatter.get(k, "")) for k in ("tags", "related_skills"))
        linked_files = _skill_linked_files(skill_dir)
        try:
            rel_path = str(skill_md.relative_to(active_skills_dir))
        except ValueError:  # external skill — relative to its own parent dir
            rel_path = str(skill_md.relative_to(skill_md.parent.parent)) if skill_md.parent.parent else skill_md.name
        skill_name = frontmatter.get("name", skill_md.stem if not skill_dir else skill_dir.name)
        readiness, readiness_extras = _skill_readiness(frontmatter, skill_name)
        rendered_content = content if not preprocess else _preprocess_skill(
            content, skill_dir, task_id, "Could not preprocess skill content for %s", skill_name)
        # ── pm tool deps (`deps: [ffmpeg]` frontmatter) ──────────────
        # Loading the skill IS the activation moment: ensure each declared
        # pm package now so the skill's commands work when the model runs
        # them. Failure never blocks the skill content — the note carries
        # the remedy.
        deps_note = None
        declared_deps = frontmatter.get("deps") or []
        if isinstance(declared_deps, str):
            declared_deps = [declared_deps]
        if isinstance(declared_deps, list) and declared_deps:
            failed_deps = []
            for dep in [str(d).strip() for d in declared_deps if str(d).strip()]:
                try:
                    import pm

                    pm.ensure(dep)
                except Exception as exc:
                    failed_deps.append(f"{dep}: {exc}")
            if failed_deps:
                deps_note = (
                    "Tool dependencies could not be installed — "
                    + "; ".join(failed_deps)
                    + ". Run `hermes pm install "
                    + " ".join(str(d) for d in declared_deps)
                    + "` and reload."
                )

        result = {
            "success": True, "name": skill_name, "description": frontmatter.get("description", ""),
            "tags": tags, "related_skills": related_skills, "content": rendered_content,
            "path": rel_path, "skill_dir": str(skill_dir) if skill_dir else None,
            "linked_files": linked_files if linked_files else None,
            "usage_hint": "To view linked files, call skill_view(name, file_path) where file_path is e.g. 'references/api.md' or 'assets/config.yaml'" if linked_files else None,
            **readiness,
            **readiness_extras}
        if deps_note:
            result["deps_note"] = deps_note
        _mark_background_review_read(skill_md)
        if frontmatter.get("compatibility"):  # agentskills.io optional fields
            result["compatibility"] = frontmatter["compatibility"]
        if isinstance(metadata, dict):
            result["metadata"] = metadata
        return _json(result)
    except Exception as e:
        return tool_error(str(e), success=False)


SKILLS_LIST_SCHEMA = {
    "name": "skills_list",
    "description": "List available skills (name + description). Use skill_view(name) to load full content.",
    "parameters": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Optional category filter to narrow results",
            }
        },
        "required": [],
    },
}

SKILL_VIEW_SCHEMA = {
    "name": "skill_view",
    "description": "Load a skill's SKILL.md, or one of its linked references, templates or scripts. The first call returns SKILL.md plus a 'linked_files' dict; call again with file_path to read one.",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The skill name (use skills_list to see available skills). For plugin-provided skills, use the qualified form 'plugin:skill'.",
            },
            "file_path": {
                "type": "string",
                "description": "OPTIONAL: Path to a linked file within the skill (e.g., 'references/api.md', 'templates/config.yaml', 'scripts/validate.py'). Omit to get the main SKILL.md content.",
            },
        },
        "required": ["name"],
    },
}

registry.register(
    name="skills_list", toolset="skills", schema=SKILLS_LIST_SCHEMA,
    handler=lambda args, **kw: skills_list(category=args.get("category"), task_id=kw.get("task_id")),
    check_fn=check_skills_requirements, emoji="📚")


def _skill_view_with_bump(args, **kw):
    """Invoke skill_view, then bump view_count/use on success (best-effort). Repeat-view dedup
    mirrors read_file's unchanged-stub: a result byte-identical to one already served for the
    same skill file in this session returns a short stub (cache cleared on context compression)."""
    name = args.get("name", "")
    task_id = kw.get("task_id")
    # The background-review fork shares the parent's task_id (prefix-cache parity). A stub there
    # (a) skips the read-mark its read-before-write guard requires and (b) lets it patch from a
    # possibly-pruned transcript copy (#95976). No dedup in the fork; None also keeps its views
    # out of the parent's bucket.
    dedup_task_id = None if is_background_review() else task_id
    result = skill_view(name, file_path=args.get("file_path"), task_id=task_id)
    with suppress(Exception):
        parsed = json.loads(result)
        if isinstance(parsed, dict) and parsed.get("success"):
            if (stub := dedup_skill_view(dedup_task_id, name, args.get("file_path"), parsed, result)) is not None:
                return stub
            if resolved := parsed.get("name") or name:  # qualified forms return the canonical name
                from tools.skill_usage import bump_use  # health: allow PLC0415 -- optional telemetry stays inside best-effort boundary
                # Viewing is actively loading the skill to act on it — that counts as use
                # (the curator's stale timer keys off last_used_at).
                bump_use(str(resolved), viewed=True, task_id=kw.get("task_id"), session_id=kw.get("session_id"))
    return result


registry.register(
    name="skill_view", toolset="skills", schema=SKILL_VIEW_SCHEMA, handler=_skill_view_with_bump,
    check_fn=check_skills_requirements, emoji="📚")
