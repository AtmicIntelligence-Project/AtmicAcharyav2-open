"""
Build the quarterly published list for the side panel.

Exports every cached conversation that is BOTH 'approved' AND signed off by a named
reviewer (utils/scripts/review_cache.py approve --by "Name") to the JSON the frontend
reads, and stamps published_at on the rows it exported.

A row without a sign-off is never exported — that is the acceptance rule for
requirement 4 ("every published item has a review sign-off"). The frontend drops any
item missing reviewed_by/reviewed_at as well, so an unreviewed entry cannot reach the
panel even if this file is edited by hand.

Nothing identifying can ride along: the rows carry no session id, user id, email or IP
(the link is erased when the visit ends), the query embedding is dropped here, and the
reviewer has already confirmed the text itself holds no identifying or sensitive story.

Usage:
  python utils/scripts/publish_review.py DB [--out frontend/public/published.json] [--dry-run]

Then rebuild and deploy the frontend. Run it once a quarter.
"""
import argparse
import json
import pathlib
import sqlite3
import sys
from datetime import datetime, timezone

DEFAULT_OUT = pathlib.Path(__file__).resolve().parents[2] / "frontend/public/published.json"


def title_of(turns):
    """The first question, trimmed — the list needs a line, not the whole conversation."""
    q = (turns[0].get("query") or "Conversation").strip()
    return q if len(q) <= 80 else q[:77].rstrip() + "..."


def build(con):
    rows = con.execute(
        """SELECT id, turns_json, reviewed_by, reviewed_at, created_at
           FROM cached_conversations
           WHERE status = 'approved' AND reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL
           ORDER BY created_at"""
    ).fetchall()
    today = datetime.now(timezone.utc).date().isoformat()
    items = []
    for cid, turns_json, by, at, _created in rows:
        turns = json.loads(turns_json)
        items.append({
            "id": cid,
            "title": title_of(turns),
            "published_at": today,
            "reviewed_by": by,
            "reviewed_at": at[:10],
            # emb (the query vector) is dropped: the panel has no use for it.
            "turns": [{"question": t["query"], "answer": t["answer"],
                       "confidence": t.get("confidence")} for t in turns],
        })
    return items, [r[0] for r in rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    con = sqlite3.connect(a.db)
    items, ids = build(con)
    pending = con.execute(
        "SELECT COUNT(*) FROM cached_conversations WHERE status = 'approved' AND reviewed_by IS NULL"
    ).fetchone()[0]
    if pending:
        print(f"note: {pending} approved conversation(s) have no reviewer sign-off and were "
              f"left out. Re-approve them with: review_cache.py DB approve --by \"Name\" <id>",
              file=sys.stderr)

    print(f"{len(items)} conversation(s) ready to publish")
    for it in items:
        print(f"  {it['id'][:8]}  {it['reviewed_at']}  {it['reviewed_by']}: {it['title']}")
    if a.dry_run:
        return

    pathlib.Path(a.out).write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n")
    con.executemany("UPDATE cached_conversations SET published_at = ? WHERE id = ?",
                    [(datetime.now(timezone.utc).isoformat(), i) for i in ids])
    con.commit()
    print(f"wrote {a.out} — rebuild the frontend to publish it")


if __name__ == "__main__":
    main()
