# Atmic Acharya

A chat app that answers questions **only from a curated text corpus**, shows the exact quotes it used, and rates how
well the answer is supported. It was built for the teachings of Sri Ramana Maharshi; the pipeline itself knows
nothing about him, so you can point it at any body of teaching or study material.

![Atmic Acharya: a question, the quote, the explanation, the reliability rating and the source chips](docs/ui.png)

## How it works

```mermaid
flowchart LR
    Q[Question] --> K[Keyword filter<br/>with aliases]
    K --> H[BM25 + embedding<br/>hybrid search]
    H --> C[Cross-encoder<br/>rerank]
    C --> L[LLM writes the answer<br/>from those passages only]
    L --> A[Answer, quotes,<br/>sources, reliability]
```

The corpus has two layers, searched the same way:

- **Layer 1, quotes**: short passages worth quoting. The best 2 are shown to the user.
- **Layer 2, context**: longer passages (stories, facts, dialogues). The best few go to the model only.

The keyword step narrows the search to passages that name what the question names (people, works, places, terms, and
their aliases). Then BM25 and embeddings are fused (RRF), a cross-encoder reranks, and the LLM answers using only
what was retrieved. Details and diagrams: [docs/architecture.md](docs/architecture.md).

## Quick start

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env     # set JWT_SECRET and ANTHROPIC_API_KEY (LLM_PROVIDER=claude)
# add your corpus to backend/data/ (next section), then:
uvicorn main:app --port 8000

cd ../frontend && npm ci && npx ng serve     # http://localhost:4200
```

Tests need no corpus, models or network: `python3 -m pytest` from the repo root.

## Use it for your own domain

**1. Provide a corpus** in `backend/data/`, one JSON object per line:

| File | Fields |
|---|---|
| `layer1.jsonl` | `id`, `text`, `bm25_index` (book / chapter label), `source_reference`, `bhagavan` (true = the founder's own words), `keywords` |
| `layer2_biased.jsonl`, `layer2_blind.jsonl` | `id`, `text`, `bm25_index`, `bhagavan`, `embedding`, `keywords`; blind also has `header` (source line) |

**2. Build the vectors and keywords**

```bash
python utils/scripts/reembed_layer2.py          # Layer 2 embeddings (EmbeddingNandi-450M)
python utils/scripts/build_citation_v3_vecs.py  # Layer 1 embeddings
python utils/scripts/build_keywords.py          # keywords per passage
```

**3. Replace what is specific to the original subject**

| What | Where |
|---|---|
| The answering rules and tone | `CLAUDE_SYSTEM_PROMPT` in `backend/prompt_builder.py` |
| Keyword lexicon and alias groups | `backend/data/keywords.json`, `backend/data/gazetteer.json` |
| Who's-who and glossary | `backend/data/whos_who.json`, `backend/glossary.py` |
| App name, texts, images | `app_name` in `backend/config.py`, `frontend/src` |

Start with `KEYWORD_FIRST=false` to skip the keyword filter, and add the lexicon later.

**4. Models** (set in `backend/.env` or `config.py`): the answer model (`CLAUDE_MODEL`), the embedding model
(`EMBEDDING_MODEL`, and `EMBEDDING_REVISION`, empty for the latest) and the cross-encoder (`RERANKER_MODEL`, any BERT sequence classifier with two labels where
index 1 means relevant). The default reranker is a private model: set your own.

## Repository layout

| Path | What |
|---|---|
| `backend/` | FastAPI app: retrieval (`retriever.py`, `citation_retriever.py`, `chunk_retriever.py`), `reranker.py`, `llm.py`, `prompt_builder.py`, `pipeline.py` |
| `frontend/` | Angular chat app |
| `utils/scripts/` | Corpus and embedding builders |
| `utils/tests/` | Test suite |
| `deploy/` | nginx, systemd and a deployment guide |
| `docs/` | Architecture, privacy and security notes |

## About the Sri Ramanasramam app

The original app has no accounts: a visit is an anonymous session that is erased when it ends
([docs/privacy.md](docs/privacy.md)). The corpus it uses (the books and records of Sri Ramanasramam and their
publishers) is **not included** and is not covered by the licence. Nothing from it is in this repository.

## Licence

Apache-2.0, see [LICENSE](LICENSE).
