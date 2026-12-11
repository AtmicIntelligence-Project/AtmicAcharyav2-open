"""
Expert review of understood conversations, before they are served from the answer cache
and before they can be published.

/understood stores every understood conversation as 'pending'; cache_lookup only serves
'approved' rows, and utils/scripts/publish_review.py only exports rows that are approved
AND carry a reviewer sign-off. Rejected rows stay in the table (training data), unserved.

Approving records who reviewed it and when. The reviewer is confirming two things:
  1. the content is accurate, and
  2. it contains no identifying or sensitive personal story
Paraphrase or remove such detail first — `edit` rewrites a turn in place.

The rows carry no session id, user id, email or IP: the link is erased when the visit
ends (db.unlink_session), so "who asked this" is not a question this table can answer.

Usage:
  python utils/scripts/review_cache.py DB list [pending|approved|rejected|all]   (default: pending)
  python utils/scripts/review_cache.py DB approve --by "Name" SESSION_PREFIX [...]
  python utils/scripts/review_cache.py DB reject  SESSION_PREFIX [...]
  python utils/scripts/review_cache.py DB edit SESSION_PREFIX TURN question|answer "new text"

SESSION_PREFIX is the 8-character id that `list` prints (any unique prefix works).
"""
import json
import sqlite3
import sys
from datetime import datetime, timezone


def list_rows(con, status):
    where = "" if status == "all" else "WHERE status = ?"
    rows = con.execute(
        f"""SELECT session_id, id, status, created_at, reviewed_by, published_at, turns_json
            FROM cached_conversations {where} ORDER BY created_at""",
        () if status == "all" else (status,),
    ).fetchall()
    for sid, cid, st, created, by, published, turns_json in rows:
        key = (sid or cid)[:8]
        sign_off = f"reviewed by {by}" if by else "NOT SIGNED OFF"
        pub = f", published {published[:10]}" if published else ""
        print(f"\n=== {key}  [{st}]  {created[:16]}  {sign_off}{pub}")
        for t in json.loads(turns_json):
            print(f"  T{t['turn']}  conf={t.get('confidence')}")
            print(f"  Q: {t['query']}")
            print("  A: " + t["answer"].replace("\n", "\n     "))
    print(f"\n{len(rows)} {status} conversation(s)")


def _resolve(con, prefix):
    """The one row whose session id (or, once unlinked, row id) starts with `prefix`."""
    ids = [r[0] for r in con.execute(
        "SELECT id FROM cached_conversations WHERE COALESCE(session_id, id) LIKE ?", (prefix + "%",))]
    if len(ids) != 1:
        print(f"{prefix}: {'no match' if not ids else f'{len(ids)} matches, use a longer prefix'}")
        return None
    return ids[0]


def set_status(con, status, prefixes, by=None):
    now = datetime.now(timezone.utc).isoformat()
    for p in prefixes:
        cid = _resolve(con, p)
        if cid is None:
            continue
        con.execute(
            "UPDATE cached_conversations SET status = ?, reviewed_by = ?, reviewed_at = ? WHERE id = ?",
            (status, by, now if by else None, cid))
        print(f"{p}: {status}" + (f" (signed off by {by})" if by else ""))
    con.commit()


def edit_turn(con, prefix, turn, field, text):
    """Rewrite one turn — how an identifying or sensitive detail is paraphrased away.
    The edit sends the conversation back to 'pending' so it is signed off again."""
    cid = _resolve(con, prefix)
    if cid is None:
        return
    (turns_json,) = con.execute("SELECT turns_json FROM cached_conversations WHERE id = ?", (cid,)).fetchone()
    turns = json.loads(turns_json)
    hit = [t for t in turns if t["turn"] == turn]
    if not hit:
        print(f"{prefix}: no turn {turn}")
        return
    hit[0]["query" if field == "question" else "answer"] = text
    con.execute("UPDATE cached_conversations SET turns_json = ?, status = 'pending', "
                "reviewed_by = NULL, reviewed_at = NULL WHERE id = ?", (json.dumps(turns), cid))
    con.commit()
    print(f"{prefix}: turn {turn} {field} rewritten; back to pending for sign-off")


def main(argv):
    if len(argv) < 3 or argv[2] not in ("list", "approve", "reject", "edit"):
        sys.exit(__doc__)
    con = sqlite3.connect(argv[1])
    cmd = argv[2]
    if cmd == "list":
        status = argv[3] if len(argv) > 3 else "pending"
        if status not in ("pending", "approved", "rejected", "all"):
            sys.exit(__doc__)
        list_rows(con, status)
    elif cmd == "edit":
        if len(argv) != 7 or argv[5] not in ("question", "answer"):
            sys.exit(__doc__)
        edit_turn(con, argv[3], int(argv[4]), argv[5], argv[6])
    elif cmd == "approve":
        args = argv[3:]
        by = None
        if args and args[0] == "--by":
            if len(args) < 3:
                sys.exit(__doc__)
            by, args = args[1], args[2:]
        if not by:
            sys.exit("approve needs --by \"Reviewer name\": a published item must carry a sign-off.\n")
        if not args:
            sys.exit(__doc__)
        set_status(con, "approved", args, by)
    else:
        if len(argv) < 4:
            sys.exit(__doc__)
        set_status(con, "rejected", argv[3:])


if __name__ == "__main__":
    main(sys.argv)
