"""Re-embed the questions of every cached conversation with the current embedding model.

cached_conversations.turns_json stores each turn's question vector (`emb`); cache_lookup compares a visitor's question
with it (cosine >= cfg.cache_cosine_threshold). After the embedding model changes the stored vectors are in the old
space, so approved answers would stop matching. Statuses, answers and reviews are untouched. Back the database up first.

Usage (repo root, the app's venv): python utils/scripts/reembed_cache.py DB_PATH [--dry-run]"""
import json, os, sqlite3, sys

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")
if len(sys.argv) < 2:
    sys.exit(__doc__)
db_path, dry = sys.argv[1], "--dry-run" in sys.argv
sys.path.insert(0, B); os.chdir(B)
import embedder

con = sqlite3.connect(db_path)
rows = con.execute("SELECT id, turns_json FROM cached_conversations").fetchall()
n = 0
for cid, tj in rows:
    turns = json.loads(tj)
    for t in turns:
        if not dry:
            t["emb"] = [float(x) for x in embedder.embed_query(t["query"])]
        n += 1
    if not dry:
        con.execute("UPDATE cached_conversations SET turns_json = ? WHERE id = ?", (json.dumps(turns), cid))
con.commit()
print(f"{'would re-embed' if dry else 're-embedded'} {n} questions in {len(rows)} cached conversations")
