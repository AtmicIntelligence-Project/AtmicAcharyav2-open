"""Fails if any git-tracked file (or, with --staged, any staged file) repeats Ashram corpus text.
Fingerprints = every 8-word run of backend/data/layer1.jsonl and layer2_*.jsonl (local only, never committed).
A file is flagged at THRESHOLD or more matching runs: book titles and a few names match a handful, passages match hundreds.
Usage (repo root): python utils/scripts/check_no_corpus.py [--staged] [path-to-other-checkout]"""
import json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THRESHOLD = 25
# Reviewed: runtime who's-who glossary (names + one-line descriptions); the app needs it to start.
ALLOWED = {"backend/data/whos_who.json"}
SKIP = (".jpg", ".png", ".ico", ".woff", ".woff2", ".svg", ".gif", ".webp", ".lock")
words = lambda t: re.findall(r"[a-z0-9']+", t.lower())

fp = set()
for f in ("layer1.jsonl", "layer2_biased.jsonl", "layer2_blind.jsonl"):
    path = os.path.join(ROOT, "backend", "data", f)
    if not os.path.exists(path):
        sys.exit(f"{path} missing: the check needs the corpus to compare against")
    for line in open(path, encoding="utf-8"):
        w = words(json.loads(line)["text"])
        fp.update(" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7)))

args = [a for a in sys.argv[1:] if a != "--staged"]
repo = args[0] if args else ROOT
cmd = ["git", "-C", repo, "diff", "--cached", "--name-only"] if "--staged" in sys.argv else ["git", "-C", repo, "ls-files"]
bad = []
for name in filter(None, subprocess.check_output(cmd, text=True).split("\n")):
    path = os.path.join(repo, name)
    if name.endswith(SKIP) or not os.path.isfile(path):
        continue
    try:
        w = words(open(path, encoding="utf-8").read())
    except UnicodeDecodeError:
        continue
    n = len(fp.intersection(" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7))))
    if n >= THRESHOLD and name not in ALLOWED:
        bad.append((n, name))
for n, name in sorted(bad, reverse=True):
    print(f"CORPUS TEXT  {n:6d} runs  {name}")
sys.exit(1 if bad else 0)
