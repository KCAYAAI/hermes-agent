"""The deletion fence: retired-id checks, retirement of sessions with their receipts and routes."""


import json
import sqlite3
import time
from persistence.core.errors import AuthorityRefusal
from persistence.conversation.sessions import PROVIDER_OUTAGE_PREFIX
from persistence.sqlite._state.keys import admission_fingerprint, prefix_range
from persistence.core.canonical import canonical_json as _json
from persistence.sqlite.authority._queue_hold import QUEUE_HOLD_PREFIX


RETIRED_PREFIX = 'gateway.retired_session.v1.'


VIEWER_CLOSE_PREFIX = 'gateway.viewer_close.v1:'


def retired_in(conn, session_id):
    return conn.execute('SELECT 1 FROM state_meta WHERE key=?', (RETIRED_PREFIX + session_id,)).fetchone() is not None


def create_conflict(conn, session_id):
    """``(code, message)`` refusing a create of the explicit *session_id*, else None: a live row, or a
    deleted (retired) id. A row recreated beside the fence would list fine and refuse every turn."""
    if conn.execute('SELECT 1 FROM sessions WHERE id=?', (session_id,)).fetchone():
        return 'session_exists', 'Session already exists'
    if retired_in(conn, session_id):
        return 'session_deleted', 'Session was deleted; its id cannot be reused'
    return None


_TRANSCRIPT_FIELDS = frozenset({'messages', 'last_reasoning', 'tools', '_turn_user_row'})


def _compact_result(conn, admission_id):
    """A retired result keeps the exact-retry outcome (final response, flags, usage/accounting)
    but not the transcript copies a turn result carries (cumulative ``messages``, reasoning, the
    settled ``_turn_user_row``)."""
    from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX, encode_result, load_result
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (RESULT_PREFIX + admission_id,)).fetchone()
    if saved is None:
        return
    value = load_result(saved[0])
    result = value.get('result')
    if isinstance(result, dict):
        value['result'] = {**{k: v for k, v in result.items() if k not in _TRANSCRIPT_FIELDS}, 'messages': []}
    conn.execute('UPDATE state_meta SET value=? WHERE key=?', (_json(encode_result(value)), RESULT_PREFIX + admission_id))


def retire_terminal_receipts(conn, session_ids, *, media_root):
    from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX, WORKER_PREFIX, identity_key
    for sid in session_ids:
        admissions = conn.execute('SELECT * FROM session_admissions WHERE target_session_id=?', (sid,)).fetchall()
        workers = conn.execute('SELECT * FROM worker_executions WHERE session_id=?', (sid,)).fetchall()
        states = {r['status'] for r in [*admissions, *workers]} - {'terminal'}
        if states:
            raise AuthorityRefusal('unknown_execution' if 'unknown' in states else 'session_busy')
        for raw in admissions:
            row = dict(raw)
            from persistence.sqlite.conversation._store.media import retire_media
            retire_media(conn, json.loads(row['payload_json']), row['request_id'], media_root=media_root)
            # Keep the digest for exact retries, not another copy of user input/history.
            row['payload_json'] = '{}'
            row['lineage_json'] = '[]'
            row['retired_at'] = time.time()
            _compact_result(conn, row['admission_id'])
            conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                         (ADMISSION_PREFIX + row['admission_id'], _json(row)))
            conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                         (identity_key(row['principal_id'], sid, row['request_id']), json.dumps(row['admission_id'])))
        for raw in workers:
            row = dict(raw)
            receipts = [dict(r) for r in conn.execute(
                'SELECT sequence,payload_digest,result_json FROM worker_receipts WHERE execution_id=? ORDER BY sequence',
                (row['execution_id'],))]
            # A terminal worker can only replay an explicit ``execution.finish`` receipt. Every
            # other result (history/context reads) is user data that must not outlive the delete,
            # even when it is the last one: settlement terminalizes a failed worker without a
            # finish receipt. Digests stay so a late duplicate is still recognised as a conflict.
            closing = admission_fingerprint(canonical_target=sid,
                payload={'operation': 'execution.finish', 'payload': {}})
            for receipt in receipts:
                if receipt['payload_digest'] != closing:
                    receipt['result_json'] = None
            row['receipts'] = receipts
            row['retired_at'] = time.time()
            conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?)',
                         (WORKER_PREFIX + row['execution_id'], _json(row)))
            conn.execute('DELETE FROM worker_receipts WHERE execution_id=?', (row['execution_id'],))
            from persistence.sqlite.workers._receipt import drop_annotation_pages
            drop_annotation_pages(conn, row['execution_id'])
        conn.execute('DELETE FROM worker_executions WHERE session_id=?', (sid,))
        conn.execute('DELETE FROM session_admissions WHERE target_session_id=?', (sid,))


_LIVE_LEDGER_SQL = """SELECT 1 FROM session_admissions WHERE target_session_id=? AND status IN ('queued','started','unknown')
    UNION ALL SELECT 1 FROM worker_executions WHERE session_id=? AND status IN ('registered','running','unknown') LIMIT 1"""


def retire_sessions(conn, session_ids, *, expiring=(), media_root):
    """The complete deletion fence for ids that are being deleted in this transaction.

    Terminal receipts alone are not enough: without the ``RETIRED_PREFIX`` marker an exact
    retry of a settled request reports ``not_found`` instead of its terminal receipt, a late
    accounting/constructor backfill recreates the deleted row, and the same request is then
    admitted a second time against it. Every delete path (canonical mutate, legacy
    ``delete_session*``, prunes and sweeps) must publish the whole fence, so it lives here once.
    The marker of an id in *expiring* (a housekeeping sweep's) ages out at the retry horizon."""
    from persistence.sqlite.conversation._store.media import retire_spillover
    retire_spillover(conn, session_ids)  # before the caller's DELETEs take the pointers away
    retire_terminal_receipts(conn, session_ids, media_root=media_root)
    retire_mutation_receipts(conn, session_ids)
    retire_routes(conn, session_ids, expiring=expiring)
    from persistence.sqlite.conversation._store.local import retire_local_receipts
    retire_local_receipts(conn, session_ids)


_MUTATION_TRANSCRIPT_FIELDS = ('target_message', 'summary', 'title')


_RECEIPT_SESSION_PATHS = ('$.result.session_id', '$.result.target_message.session_id',
                          '$.result.target_session_id', '$.result.previous_target_session_id')


def retire_mutation_receipts(conn, session_ids):
    """Keep each exact-retry mutation receipt (digest, ids, revision) but drop the user content
    a rewind/compress/rename result carries, so a retry after the delete cannot read it back."""
    if not session_ids:
        return
    named = ' OR '.join(f"json_extract(value,'{path}') IN (SELECT value FROM json_each(?1))"
                        for path in _RECEIPT_SESSION_PATHS)
    rows = conn.execute(
        "SELECT key,value FROM state_meta WHERE key GLOB 'gateway.mutation.v1.*' AND "
        f"CASE WHEN json_valid(value) THEN ({named}) END", (json.dumps(list(session_ids)),)).fetchall()
    for key, raw in rows:
        receipt = json.loads(raw)
        result = receipt.get('result')
        if isinstance(result, dict) and any(f in result for f in _MUTATION_TRANSCRIPT_FIELDS):
            receipt['result'] = {k: (None if k in _MUTATION_TRANSCRIPT_FIELDS else v) for k, v in result.items()}
            conn.execute('UPDATE state_meta SET value=? WHERE key=?', (_json(receipt), key))


_DERIVED_LOCAL_PREFIXES = ('bot-chat:', 'a2a:')


_DERIVED_API_SQL = ("(source='bot_room' OR (source='api_server' AND id GLOB 'api-" + '[0-9a-f]' * 16 + "'))")


def _local_conversations(conn):
    """``(members, derived)``: member id -> every id of its local conversation (the creation id
    (policy, FIFO, generation), each receipt lineage segment and the current target), and the ids
    of every derived (Bot Chat, A2A) conversation. One prefix scan, not a lookup per swept id.
    Malformed receipts name nothing."""
    from persistence.sqlite.conversation._store.local import POLICY_PREFIX
    members, derived = {}, set()
    for (raw,) in conn.execute('SELECT value FROM state_meta WHERE key GLOB ?', (POLICY_PREFIX + '*',)):
        try:
            receipt = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(receipt, dict):
            continue
        entry, lineage = receipt.get('entry'), receipt.get('lineage')
        ids = tuple(x for x in [receipt.get('session_id'), *(lineage if isinstance(lineage, list) else []),
                                entry.get('session_id') if isinstance(entry, dict) else None] if isinstance(x, str))
        members.update(dict.fromkeys(ids, ids))
        if str(receipt.get('request_id') or '').startswith(_DERIVED_LOCAL_PREFIXES):
            derived.update(ids)
    return members, derived


def _derived_api_sessions(conn, session_ids):
    """The ids among *session_ids* of derived API sessions (``_DERIVED_API_SQL``)."""
    return {row[0] for row in conn.execute(
        f"SELECT id FROM sessions WHERE {_DERIVED_API_SQL} AND id IN (SELECT value FROM json_each(?))",
        (json.dumps(list(session_ids)),))}


def retire_prunable(conn, session_ids, *, media_root, filter_quiet=None):
    """Sweep variant of :func:`retire_sessions`: fence the idle sessions and return only those ids.
    A session with live or unknown work is skipped, so one busy row cannot abort a whole
    prune/empty-session sweep (explicit deletes still refuse with ``session_busy``). A local
    reset/compression conversation is swept only whole: while any of its ids is kept or has live
    work (the owner's queued admission continues on the current segment), every one is skipped.

    A sweep's markers age out at the retry horizon: housekeeping retires thousands of ids a pass
    (cron), and a permanent marker each would grow ``state_meta`` without bound. A derived id's
    stays (Bot Chat, A2A context, header-less chat, a chain's next generation, hosted-room
    member): its conversation resumes on the next generation, and the generation walk stops at the
    first unfenced id, so an aged-out marker would send the next turn back to the swept generation.
    A Bot Chat's mailbox receipts also outlive the horizon. A caller-named API id is not derived:
    its marker ages out, so the caller can use that id again, as for any other swept session."""
    swept, (conversations, derived) = set(session_ids), _local_conversations(conn)

    def removable(sid):
        whole = conversations.get(sid, (sid,))
        return swept.issuperset(whole) and not any(conn.execute(_LIVE_LEDGER_SQL, (x, x)).fetchone() for x in whole)
    quiet = [sid for sid in session_ids if removable(sid)]
    if filter_quiet is not None and quiet:
        # Iterate to fixed point so compression-parent retention and whole-conversation
        # retention both hold before retire_sessions mutates tombstones/routes.
        while quiet:
            filtered = filter_quiet(conn, quiet)
            kept_set = set(filtered)
            whole_ok = [sid for sid in filtered if kept_set.issuperset(conversations.get(sid, (sid,)))]
            if len(whole_ok) == len(quiet):
                quiet = whole_ok
                break
            quiet = whole_ok
    derived |= _derived_api_sessions(conn, quiet)
    retire_sessions(conn, quiet, expiring=[sid for sid in quiet if sid not in derived], media_root=media_root)
    return quiet


def entry_session_id(raw):
    """The ``session_id`` a stored routing/receipt JSON object names, else None. Unrelated rows
    are not validated here: a malformed one (an array, invalid JSON) names no target, so it can
    neither be retired nor abort the delete of a different session; the routing loader skips it too."""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return value.get('session_id') if isinstance(value, dict) else None


def entry_session_id_sql(json_expr):
    """SQL twin of :func:`entry_session_id`: the text ``session_id`` of a stored JSON object, else
    NULL; never raises. Like ``json.loads`` it takes the LAST top-level ``session_id`` member
    (``json_extract`` would take the first) and matches escaped keys. A non-text id (number,
    array, object) is NULL: it names no target (the twin raised ``TypeError`` on unhashable ids
    and aborted the whole delete; here such a malformed route is simply left alone). Each JSON
    read sits in its own ``CASE WHEN`` because ``AND`` does not short-circuit on malformed text.
    ``json_valid(x, 2)`` accepts JSON5 so NaN/Infinity (which ``json.dumps`` writes for float
    nan/inf) parse as they do for ``json.loads``; other JSON5-only syntax (comments, unquoted
    keys) is never written by ``json.dumps``."""
    last_id = (f"(SELECT CASE WHEN j.type = 'text' THEN j.value END FROM json_each({json_expr}) AS j "
               "WHERE j.key = 'session_id' ORDER BY j.id DESC LIMIT 1)")
    # The flags argument of json_valid needs SQLite 3.45; an older library keeps strict JSON (NaN
    # entries are then left alone, as before this change) instead of failing every retirement.
    valid = f"json_valid({json_expr}, 2)" if sqlite3.sqlite_version_info >= (3, 45, 0) else f"json_valid({json_expr})"
    return (f"(CASE WHEN {valid} THEN CASE WHEN json_type({json_expr}) = 'object' "
            f"THEN {last_id} END END)")


def _mark_retired_many(conn, keys, *, expires, **fields):
    """Write the retirement marker of every key in ONE statement (KC: set-based, one shared
    ``retired_at``), so a bulk delete or prune does not step once per id under the writer mutex.

    Replace: the marker is a fact, not a receipt; re-retiring an id that was recreated beside its
    tombstone must not abort the delete that removes it again (and restarts its horizon). An
    ``expires`` (sweep) marker ages out at the horizon and never shortens a permanent one. A
    permanent marker without ``own`` (an earlier release's, maybe another profile's shared fence)
    stays unscoped: it is the only fence of that profile's route. An earlier release's sweep marker
    came only from this store's own sweep, so it is replaced as written."""
    keys = sorted(set(keys))
    if not keys:
        return
    value = {'retired_at': time.time(), **fields}
    batch = json.dumps(keys, ensure_ascii=False)
    if expires:
        conn.execute('INSERT INTO state_meta(key,value) SELECT j.value, ? FROM json_each(?) AS j WHERE true '
                     'ON CONFLICT(key) DO UPDATE '
                     "SET value=excluded.value WHERE json_valid(state_meta.value) "
                     "AND json_extract(state_meta.value, '$.expires')",
                     (json.dumps({**value, 'expires': True}), batch))
    else:
        conn.execute('INSERT INTO state_meta(key,value) SELECT j.value, ? FROM json_each(?) AS j WHERE true '
                     'ON CONFLICT(key) DO UPDATE SET value=CASE '
                     "WHEN NOT json_valid(state_meta.value) THEN json_remove(excluded.value, '$.own') "
                     "WHEN json_extract(state_meta.value, '$.own') IS NOT NULL "
                     "OR json_extract(state_meta.value, '$.expires') THEN excluded.value "
                     "ELSE json_remove(excluded.value, '$.own') END", (json.dumps(value), batch))


def _mark_retired(conn, key, *, expires, **fields):
    """One key's retirement marker: :func:`_mark_retired_many` of that key alone."""
    _mark_retired_many(conn, [key], expires=expires, **fields)


def retire_routes(conn, session_ids, *, expiring=()):
    # Set-based (KC): a fixed handful of statements whatever the number of ids or routes.
    ids, expiring = set(session_ids), set(expiring)
    if not ids:  # upstream bf161ee9773: nothing to retire, no statements
        return
    _mark_retired_many(conn, [RETIRED_PREFIX + sid for sid in ids if sid in expiring], expires=True, own=True)
    _mark_retired_many(conn, [RETIRED_PREFIX + sid for sid in ids if sid not in expiring], expires=False, own=True)
    gone = [prefix + sid for sid in ids
            for prefix in ('gateway.api.settings.v1.', QUEUE_HOLD_PREFIX, 'codex.persistent_turn.v1.', 'skill_review.count.v1.',
                           VIEWER_CLOSE_PREFIX, 'gateway.prompts.v1.')]
    conn.execute('DELETE FROM state_meta WHERE key IN (SELECT value FROM json_each(?))',
                 (json.dumps(sorted(gone), ensure_ascii=False),))
    # The chat's provider-outage records, one per route, on the key index. The route digest holds no ':', so a
    # key with one after the prefix belongs to another chat whose id starts with '<sid>:'. Set-based (KC): every
    # chat's ``[lo, hi)`` range and the 1-based start of its route digest travel in one JSON parameter.
    ranges = [[*prefix_range(PROVIDER_OUTAGE_PREFIX + sid + ':'), len(PROVIDER_OUTAGE_PREFIX + sid + ':') + 1]
              for sid in sorted(ids)]
    conn.execute("DELETE FROM state_meta WHERE key IN (SELECT m.key FROM json_each(?) AS j JOIN state_meta AS m "
                 "ON m.key >= json_extract(j.value, '$[0]') AND m.key < json_extract(j.value, '$[1]') "
                 "AND instr(substr(m.key, json_extract(j.value, '$[2]')), ':') = 0)",
                 (json.dumps(ranges, ensure_ascii=False),))
    # Set-based (KC): one statement, not one Python step per routing row under the writer mutex
    # (the per-row scan convoys on the GIL in a busy multiplex gateway).
    conn.execute(f'DELETE FROM gateway_routing WHERE {entry_session_id_sql("entry_json")} '
                 'IN (SELECT value FROM json_each(?))', (json.dumps(sorted(ids)),))  # ids: a one-shot iterator is read once
