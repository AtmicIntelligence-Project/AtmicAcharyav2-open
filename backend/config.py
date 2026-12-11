"""
Inference Configuration — Single Source of Truth
All inference-time parameters are defined here. No tunable constant appears elsewhere.
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode


class Settings(BaseSettings):
    # ── Application ──────────────────────────────────────────────
    app_name: str = "SriRamana RAG Chat"
    debug: bool = False
    # NoDecode: pydantic-settings normally requires list fields to be a
    # JSON array in .env; this lets CORS_ORIGINS be a plain comma-separated
    # string instead (e.g. CORS_ORIGINS=https://a.com,https://b.com)
    cors_origins: Annotated[list[str], NoDecode] = ["https://www.example.org"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_cors_origins(cls, v):
        if isinstance(v, str):
            if v.strip().startswith("["):
                return json.loads(v)
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    # ── Database ─────────────────────────────────────────────────
    db_path: str = "srm_app.db"

    # ── JWT Authentication ───────────────────────────────────────
    jwt_secret: str
    jwt_algorithm: str = "HS256"

    # ── Personal data (DPDP / GDPR) ──────────────────────────────
    # There are no accounts: no email, name, phone or age is asked for or stored, so there is
    # nothing here to key personal data by. What is kept and for how long: docs/privacy.md.
    privacy_notice_version: str = "2026-11-15"   # bump when the notice at /privacy changes
    contact_email: str = "yashasvi.alladi@gmail.com"   # privacy questions and publication takedowns
    # CERT-In: technical logs are kept 180 days, then deleted (db.purge_old_data, logrotate).
    log_retention_days: int = 180

    # ── Bot check (Cloudflare Turnstile) on entering the app ───────
    # Secret key from the Cloudflare dashboard (the site key goes in the frontend, login.component.ts).
    # Empty = check off (development, tests). An invalid token is refused; if Cloudflare cannot be reached
    # the request is let through and logged, so an outage there does not lock everyone out.
    turnstile_secret: str = ""
    turnstile_verify_url: str = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
    turnstile_timeout_s: float = 5.0
    jwt_expiry_minutes: int = 60


    # ── Session ──────────────────────────────────────────────────
    session_idle_timeout_minutes: int = 5
    max_turns_per_conversation: int = 5

    # ── Generation queue (HF handles ~1 request at a time per replica) ──
    gen_max_inflight: int = 4     # 2 per HF replica, max 2 replicas (16 s max latency => <=32 s inside HF)
    gen_max_waiting: int = 20
    gen_queue_timeout_s: int = 60

    # ── Conversation cache ───────────────────────────────────────
    cache_cosine_threshold: float = 0.95   # per-turn, strictly greater than

    # ── Embedding ────────────────────────────────────────────────
    embedding_model: str = "FrontiersMind/EmbeddingNandi-450M"
    embedding_revision: str = "e10b3f7c92a2e0257121487e65b7781751f4edb9"   # pins the model's remote code
    embedding_dim: int = 1024

    # ── LLM ──────────────────────────────────────────────────────
    llm_model: str = "SriRamanaAtmic/AtmicIntelv2"
    # Which model writes the answer: "claude" = Claude via the Anthropic API (llm.ClaudeLLM), prompted by
    # prompt_builder.build_claude_prompt; "hf" = AtmicIntelv2 (Phi-3 mini) run locally on CPU / Apple MPS, prompted by
    # prompt_builder.build_phi3_prompt. Retrieval and the cross-encoder are the same for both.
    llm_provider: Literal["hf", "claude"] = "claude"
    anthropic_api_key: str = ""        # ANTHROPIC_API_KEY in backend/.env (needed when llm_provider = claude)
    claude_model: str = "claude-haiku-5-5"
    claude_effort: Literal["low", "medium", "high"] = "low"   # thinking depth; low is enough for grounded answers
    claude_max_tokens: int = 8000      # thinking + answer; answers are ~200-400 tokens
    claude_timeout_s: float = 60.0
    claude_chunks_single: int = 4      # Layer-2 passages in the prompt on a first question (Phi-3: 3)
    claude_chunks_multi: int = 3       # on a follow-up, plus the conversation ledger (Phi-3: 2 + ledger)
    hf_api_token: str
    fallback_notice_text: str = (
        "The model is taking longer than usual to wake up. "
        "Please try again in a moment."
    )
    max_new_tokens: int = 400
    temperature: float = 0.3
    top_p: float = 0.9
    repetition_penalty: float = 1.01   # sent to both endpoints (the DPO-training value was 1.02)
    no_repeat_ngram_size: int = 0  # DISABLED — blocks valid domain phrases
    do_sample: bool = False

    # ── Retrieval ────────────────────────────────────────────────
    qdrant_local_path: str = "qdrant_storage"
    qdrant_host: str = "localhost"
    qdrant_port: int = 6335
    qdrant_collections: list[str] = [
        "ramana_life",
        "self_enquiry",
        "arunachala_teachings",
        "ramana_compositions",
        "ramana_teachings",
    ]
    retrieval_top_k: int = 3
    bm25_pool_factor: int = 4
    rrf_k: int = 60
    chunk_max_chars: int = 1200
    dense_vector_field: str = "dense"
    sparse_vector_field: str = "bm42"
    retrieval_top_n_collections: int = 2
    rerank_pool_k: int = 12

    # ── Citation Retrieval — Step 1 (data/citation/RAG_citation.json) ──
    citation_quoter_model: str = "SriRamanaAtmic/AtmicQuoterv3"   # offline scripts only (quoter_embedder.py); the app no longer loads it
    citation_embedding_model: str = "FrontiersMind/EmbeddingNandi-450M"
    citation_top_k: int = 10
    expanded_reserve: int = 3          # cross-encoder slots (per layer / pool group) reserved for the gazetteer-expanded query's own best candidates
    citation_final_k: int = 2          # after monoBERT rerank
    citation_overlap_boost: float = 0.05       # max bonus added to rerank score for glossary terms shared by query + quote (0 = off)
    citation_overlap_min_len: int = 4          # ignore 3-letter glossary terms ("ego", "sri") as overlap signal
    citation_display_threshold: float = 0.5    # min AtmicReRanker score to surface in CITATIONS:
    citation_cache_dir: str = "data_cache"   # relative to backend/
    citation_meta_file: str = "citation_meta.json"
    citation_v2_vecs_file: str = "citation_v2_vecs.npy"

    # ── Chunk Retrieval — Step 2 (data/*.jsonl flat pool) ───────────
    chunk_keyword_match_boost: float = 0.1   # anchor-biased score bonus x share of the query's named items (book, composition, person, practice) a chunk names
    chunk_keyword_rank_bonus: float = 0.2    # same share (rarity-weighted), added to the reranker score for ordering only (cutoff and reliability use the raw score)
    chunk_kw_guaranteed: int = 4             # anchor-biased chunks naming the query's items that always reach the reranker
    # Teaching questions only (postprocess.is_factual false): source authority and Osborne's topics (topic_map.json)
    authority_bonus: tuple = (0.0, 0.02, 0.05, 0.08)   # ordering bonus by tier: other book, Layer-1 book text, Muruganar, Bhagavan's words in a Layer-1 book
    topic_min_score: float = 0.5             # query -> topic: best-3 passage similarity + 0.15 x heading match + 0.3 x keyword density
    topic_margin: float = 0.1                # a second topic counts when within this of the best
    topic_passages: int = 3                  # best passages of the matched topics that always reach the reranker
    topic_bonus: float = 0.1                 # ordering bonus for a passage of a matched topic
    chunk_verse_boost: float = 0.2     # extra BM25 weight when the query names a verse number the chunk label carries (0 = off)
    # Keyword-first (keywords.py, data/keywords.json): Layer-1 / Layer-2 chunks sharing the question's specific
    # keywords (people, years, practices, compositions, Ashram buildings), else its general ones (Who am I, Self,
    # mind), are the only candidates each stage scores (no filling from the rest; a pool with none of them is
    # used whole). Questions with no keywords: unchanged.
    keyword_first: bool = True
    chunk_step2_top_k: int = 10        # anchor-biased (teachings, dialogues) candidates sent to the reranker
    chunk_blind_top_k: int = 10        # anchor-blind (facts, stories) candidates; 10 + 10 = 20 reranked
    # Layer 2 only: passages of these books get this bonus on their rerank score when ordering (the score itself,
    # logged and averaged for reliability, stays the cross-encoder's). Matched on the chunk header; which books
    # depends on the question (postprocess.is_factual): teaching -> Bhagavan's recorded words, factual -> his lives.
    chunk_book_boost: float = 0.03
    chunk_boost_books_teaching: str = (r"^(?:Talks with Sri Ramana Maharshi|Day by Day with Bhagavan|"
                                       r"The Teachings of Ramana Maharshi in His Own Words)")
    chunk_boost_books_factual: str = r"^(?:Self-Reali[sz]ation|Sri Ramana Leela)"
    chunk_book_slot_min: float = 0.5   # book slot: when no chosen passage is from those books, the best one scoring
                                       # at least this (rerank + bonus) takes the weakest place
    # Neo4j graph (backend/graph.py; not wired into retrieval): a Layer-2 chunk tied to the question's Layer-1 quotes
    # would get graph_boost * edge score added to its ordering score. 0 = off.
    graph_boost: float = 0.0
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    # Claude Haiku (query_plan.py) names the question's keywords and, for a question asking several things, up to
    # query_plan_max_requests requests to retrieve apart, before the keyword filter. Off / failing: the lexicon and the
    # rule-based chunk_sub_requests_max.
    query_plan: bool = True
    query_plan_timeout_s: float = 4.0
    query_plan_max_requests: int = 3
    chunk_sub_requests_max: int = 3   # a question asking several things: at most this many requests retrieved apart
    chunk_min_rerank: float = 0.5     # Layer-2 chunks below this AtmicReRanker score (header + text) never reach the model; the top one always does
    chunk_meta_file: str = "chunk_meta.json"
    chunk_v2_vecs_file: str = "chunk_v2_vecs.npy"

    # ── Step 3 — Qdrant hybrid supplementary pool ───────────────────
    qdrant_supplementary_top_k: int = 5

    # ── Combine + monoBERT rerank ────────────────────────────────────
    reranker_model: str = "SriRamanaAtmic/AtmicReRanker"
    reranker_max_length: int = 256      # token truncation for (query, passage) pairs
    final_chunks_multi_turn: int = 2    # + 1 ledger chunk = 3 total
    final_chunks_single_turn: int = 3   # no ledger, turn == 1

    # ── Bhagavan-life-incident priority ──────────────────────────────
    # Minimum monoBERT rerank_score (softmax "relevant" probability, [0,1])
    # a chunk must clear before a bhagavan_life_signal phrase match can
    # promote it to the front of retriever.retrieve_v2()'s final chunk
    # list. 0.5 is the reranker's own relevant/not-relevant decision
    # boundary — a phrase match on a chunk the reranker itself doesn't
    # consider relevant should not be able to jump the queue.
    bhagavan_life_min_rerank_score: float = 0.5

    # ── Prompt ────────────────────────────────────────────────────────
    prompt_backtick_names: bool = True  # `Name` around people other than Sri Ramana in the query + chunks (not in DPO training)

    # ── Multi-turn ledger ─────────────────────────────────────────────
    ledger_max_turns: int = 4           # cap how many prior Q/A pairs go into the ledger
    ledger_answer_max_chars: int = 200  # per-turn answer truncation inside the ledger

    # ── Coherence Gate ───────────────────────────────────────────
    coherence_min_unique_ratio: float = 0.35
    coherence_min_words: int = 10
    coherence_min_words_factual: int = 4   # "Who wrote X?" may be answered in one short sentence (postprocess.is_factual)

    # ── Fallback Response ────────────────────────────────────────
    fallback_response_text: str = (
        "The teachings point inward to the Self, which is ever-present and self-luminous.\n\n"
        "Please rephrase your question so I may offer what Bhagavan's words illuminate on this matter."
    )

    # ── Small talk (smalltalk.py) ─────────────────────────────────
    # A message that is only a greeting / thanks / goodbye / acknowledgement gets this reply: no retrieval, no model.
    smalltalk_replies: dict = {
        "greeting": "Namaste. Welcome. You may ask about Bhagavan Sri Ramana Maharshi's teachings, his life, "
                    "his devotees or Sri Ramanasramam.",
        "thanks": "You are most welcome. May Bhagavan's grace be with you. Please ask whenever you wish.",
        "goodbye": "Thank you for visiting. May Bhagavan's grace be with you always.",
        "ack": "Please ask whenever you are ready, about Bhagavan's teachings, his life or Sri Ramanasramam.",
    }

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


cfg = Settings()