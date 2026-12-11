"""
Build backend/data/topic_centroids.npz: one mean passage embedding per topic, where topic =
source file of each Production L2 chunk (id prefix before '::').

Embeds with embedder.embed_passages (needs the model; run where it is available). Chunks are
sampled (--per-topic, default 300) to keep CPU runs short.

Usage: python utils/scripts/build_topic_centroids.py [production_dir] [--per-topic N]
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

_BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")  # scripts live in utils/scripts
sys.path.insert(0, _BACKEND)
_DEFAULT_DIR = os.path.join(os.path.dirname(_BACKEND), "..", "AtmicAcharyav1-main", "upgrades", "Production")


def main() -> None:
    import numpy as np
    import topic
    from embedder import embed_passages

    args = sys.argv[1:]
    n = int(args.pop(args.index("--per-topic") + 1)) if "--per-topic" in args else 300
    if "--per-topic" in args:
        args.remove("--per-topic")
    d = args[0] if args else _DEFAULT_DIR
    by: dict[str, list[str]] = {}
    for p in glob.glob(os.path.join(d, "layer2_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                by.setdefault(r["id"].split("::")[0].removesuffix(".jsonl"), []).append(r["text"])
    random.seed(0)
    chunks = [(k, t) for k, ts in by.items() for t in random.sample(ts, min(n, len(ts)))]
    labels, cents = topic.build_centroids(chunks, embed_passages)
    os.makedirs(os.path.dirname(topic.CENTROIDS_PATH), exist_ok=True)
    np.savez(topic.CENTROIDS_PATH, labels=np.array(labels), centroids=cents)
    print(f"{len(labels)} topics -> {topic.CENTROIDS_PATH}")


if __name__ == "__main__":
    main()
