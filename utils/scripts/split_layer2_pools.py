"""
Re-split backend/data/layer2_{biased,blind}.jsonl by source file.

anchor_biased (scored against the Layer-1 anchor quote, found by meaning): teachings and dialogues.
anchor_blind  (BM25 + embedding RRF, found by names / keywords):         facts and stories.

Records move whole (stored embedding included); nothing is re-embedded. Run once after a
corpus rebuild, then restart the backend. Writes *.pre_pool_split backups first.
"""
import json
import os
import shutil

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "backend", "data")
BIASED = {"RAG_dialogues.jsonl", "RAG_core_teachings.jsonl", "RAG_compositions.jsonl", "RAG_gold_v2.jsonl"}
BLIND = {"RAG_bio.jsonl", "RAG_factual_v2.jsonl", "RAG_factual_summaries.jsonl", "RAG_animals_and_birds.jsonl",
         "RAG_devotees.jsonl", "RAG_misc.jsonl", "RAG_arunachala.jsonl", "RAG_facts.jsonl",
         "RAG_ashram_points.jsonl", "RAG_ashram_today.jsonl"}


def main():
    paths = {"biased": os.path.join(DATA, "layer2_biased.jsonl"), "blind": os.path.join(DATA, "layer2_blind.jsonl")}
    lines = [l for p in paths.values() for l in open(p, encoding="utf-8")]
    out = {"biased": [], "blind": []}
    for l in lines:
        src = json.loads(l)["id"].split("::")[0]
        if src not in BIASED | BLIND:
            raise SystemExit(f"{src} is in neither pool; add it to BIASED or BLIND")
        out["biased" if src in BIASED else "blind"].append(l)
    for p in paths.values():
        shutil.copy2(p, p + ".pre_pool_split")
    for k, p in paths.items():
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(out[k])
    print(f"biased {len(out['biased'])}, blind {len(out['blind'])}, total {len(lines)}")


if __name__ == "__main__":
    main()
