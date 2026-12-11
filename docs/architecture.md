# Architecture diagrams

Mermaid diagrams (render on GitHub, VS Code, mermaid.live). Values are those in `backend/config.py` and the code.

## 1. Data, retrieval and query flow

Four diagrams: **1a** how the data files are built, **1b** how a question's passages are found, **1c** what
happens to a request end to end, **1d** how far retrieval works like an acharya.

### 1a. Data

```mermaid
flowchart LR
    subgraph SRC [Sources]
        FR[(FinalRetriever layer2<br/>RAG_*.jsonl source records<br/>book, chapter, locus, page)]
        L1SRC[(Layer-1 quotes<br/>source_reference)]
        XLS[/"original variation.xlsx<br/>names + variations"/]
        DOCX[/"factual_upgrade.docx, more_devotees.docx,<br/>SriRamanasramam docx files"/]
        REV[/"Reviewer comments<br/>batch_out_*.jsonl"/]
        DICT[/"/usr/share/dict/words<br/>English word list"/]
    end

    subgraph DATA [backend/data]
        L1[(layer1.jsonl<br/>7,630 quotes)]
        BIAS[(layer2_biased.jsonl · 11,581<br/>dialogues, core teachings,<br/>compositions)]
        BLIND[(layer2_blind.jsonl · 12,314<br/>bio, facts, factual_v2, devotees,<br/>Letters, Arunachala, Ashram, summaries)]
        GAZ[(gazetteer.json<br/>169 alias groups)]
        WHO[(whos_who.json<br/>138 people, saints, places, events)]
        FS[(factual_summaries.json<br/>176 summaries, each with sources)]
        KWJ[(keywords.json<br/>4,369 keywords in 4 tiers,<br/>38 works, 3 dated books)]
    end

    FR --> H1["add_layer2_headers.py / add_v2_headers.py<br/>header = book, chapter (narrator)"]
    H1 --> BIAS
    H1 --> BLIND
    XLS --> GI[import_gazetteer_xlsx.py] --> GAZ
    DOCX --> FS
    REV -. people, saints, summaries .-> WHO
    REV -.-> FS
    FS --> AFS[add_factual_summaries.py<br/>embeds with EmbeddingNandi-450M] --> BLIND
    L1SRC --> L1
    WHO --> BK
    GAZ --> BK
    DICT --> BK
    BK["build_keywords.py<br/>lexicon + every record's keywords field<br/>(re-run after any corpus change)"] --> KWJ
    BK --> L1
    BK --> BIAS
    BK --> BLIND
```
**Keyword tiers** (`build_keywords.py`, `keywords.py`): 1 specific (people, deities, events, years, rare terms);
2 works and places; 3 general teaching words; 4 other proper nouns and non-English words; plus references
(`Talk 169`, `Upadesa Undiyar v5`, full dates). Aliases share one keyword. Talks, Letters and Day by Day are
**books**: they scope a pinned reference but never filter the base.

### 1b. Retrieval

**Layer 1** finds quotes (shown to the user); **Layer 2** finds context passages (fed only to the model).
Both: gazetteer aliases, keyword filter, Nandi + BM25 hybrid (RRF), AtmicReRanker cross-encoder.
On a follow-up Claude Haiku rewrites the question to stand alone from the earlier turns.

```mermaid
flowchart TD
    Q[Question] --> ST{Small talk only?<br/>greeting / thanks / goodbye / ok}
    ST -- yes --> FIX[Fixed reply · no retrieval, no model, no turn]
    ST -- no --> HE[resolve_he: he / his / him = Bhagavan<br/>when nobody is named in the conversation]
    HE --> RQ[Ranking text<br/>turn 1: the question · follow-up: Haiku's stand-alone rewrite,<br/>else the last 4 questions + this one, 1000 chars]
    HE --> KQ[Keyword text<br/>the question, or on a follow-up naming nothing specific:<br/>the latest earlier question that did + this one]
    KQ --> QP["Claude Haiku query plan (query_plan.py)<br/>keywords the question is about, by the books' names, join the keyword text<br/>clearly different asks: up to 3 requests, each retrieved on its own<br/>no key / error / 4 s timeout: no plan"]
    QP --> GZ["Gazetteer step (expansion.aliases)<br/>every alias of every name / event the text mentions<br/>joins the keyword text"]
    GZ --> LV["Keyword levels, most specific first<br/>1 · references (Talk 169, Upadesa Undiyar v5, 1945-11-24)<br/>2 · specific (tiers 1, 2, 4)  — else —  general (tier 3)"]

    subgraph L1 [Layer 1 · his words only · 7,630 quotes]
        LB[Base = quotes carrying the first level<br/>this pool holds; none = all] --> S1[RRF of BM25 + EmbeddingNandi] --> T10[Top 10<br/>+ 3 reserved from the<br/>alias-expanded query]
        T10 --> RR1[AtmicReRanker + glossary bonus ≤ 0.05<br/>the 3 reserved scored against the expanded query] --> T2[Top 2]
        T2 --> PINQ{Question names a reference?}
        PINQ -- yes --> PQ[Quotes carrying it displayed, best first;<br/>the best is the anchor]
        PINQ -- no --> DISP[Anchor = best reranked<br/>display: rerank score &gt; 0.5]
    end

    subgraph L2 [Layer 2 · context · 23,895 chunks]
        BASE[Base per pool = chunks carrying the first level it holds; none = whole pool]
        BASE --> BIAS[Anchor-biased: RRF of BM25 + embedding<br/>+ verse boost · top 10]
        BASE --> BLIND[Anchor-blind: RRF of BM25 + embedding · top 10]
        BASE --> BH[Bhagavan-words chunk: closest<br/>bhagavan-flagged chunk in the base]
        BIAS --> RR2[AtmicReRanker on header + Names + Also called + text<br/>20 passages<br/>+ 3 reserved from the alias-expanded query,<br/>scored against it<br/>+ book bonus; book slot]
        BLIND --> RR2
        RR2 --> PIN{Reference named?}
        BH --> PIN
        PIN -- yes --> PP[Passages carrying it lead, best first, from the named book;<br/>then the Bhagavan slot, unless a pinned passage is his own words]
        PIN -- no --> BHK[Bhagavan slot first: his best-reranked words<br/>mandatory; on a factual question only if they<br/>rank as well as the passage they displace]
        PP --> MIX
        BHK --> MIX{Answer model, turn}
        MIX -- "Claude · first question" --> M4[4 passages, 1 of them his own words]
        MIX -- "Claude · follow-up" --> M3[3 passages, 1 of them his own words,<br/>+ the conversation ledger, to Claude only]
        MIX -- "AtmicIntelv2" --> MP[3 passages · or 2 + ledger · 1 his own words]
    end

    RQ --> S1
    RQ --> BIAS
    RQ --> BLIND
    RQ --> RR1
    RQ --> RR2
    LV --> LB
    LV --> BASE
    LV --> PINQ
    LV --> PIN
```

- **Base, not a boost.** When a question names something, each stage scores only the chunks carrying it; a pool
  with none is used whole. No keywords: the whole corpus is searched by meaning.
- **Gazetteer step.** `expansion.aliases` appends every alias of a gazetteer group the text mentions before the
  keyword filter. `expansion.alias_query` ("question (also called: ...)", 300 characters) is also searched; the best
  `expanded_reserve` = 3 new candidates per layer reach the cross-encoder, scored against it.
- **Cross-encoder.** Scores 10 anchor-biased + 10 anchor-blind candidates (Layer 2) or the Layer-1 pool, each as
  header, `Names:`, `Also called:`, then text.
- **His own words.** One of 4 context slots is the best-reranked Bhagavan passage. For a factual question
  (`postprocess.is_factual`) it is kept only if it ranks at least as well as the passage it displaces.
- **Key books.** They get a `chunk_book_boost` (0.03) on ordering (`rerank_score` is unchanged), and a **book slot**
  takes the weakest place if none is from them and one scores at least `chunk_book_slot_min` (0.5).
- **No repeats.** `select_final` skips a passage sharing 60% of its word triples with one already chosen.
- **Query plan** (`query_plan.py`, Claude Haiku, 4 s timeout). Returns up to 8 `keywords`, up to 3 `requests` when
  the question asks different things (each retrieved and reranked on its own; its best passage gets a place), and on
  a follow-up a stand-alone `query` built from the last `ledger_max_turns` turns. No plan: the lexicon match and the
  rule-based `sub_requests` split.
- **Follow-ups.** Retrieve like a first question on the stand-alone query, then take 3 passages plus the ledger
  (prompt only, not shown in the source panel).
- **Embeddings.** EmbeddingNandi-450M (1024-dim, pinned `embedding_revision`) in `layer2_*.jsonl` and
  `data_cache/citation_v3_vecs.npy`; written by `reembed_layer2.py` / `build_citation_v3_vecs.py`, checked by
  `check_embeddings.py`.
- **Factual tests** grade whether the expected fact reaches the model (`utils/tests/r4_r12_facts.jsonl`).

### 1c. Query flow

```mermaid
flowchart TD
    Q([User query]) --> FW{Token firewall}
    FW -- blocked --> R400[/HTTP 400/]
    FW -- clean --> SAN[Sanitise: whitespace, 500 chars]
    SAN --> ST{Small talk?}
    ST -- yes --> STR[smalltalk_replies · is_smalltalk = true]
    ST -- no --> RET[Retrieval · diagram 1b]
    RET --> CACHE{Cache hit?<br/>turn 1: book cache ≥ 0.95 cosine, when built<br/>approved conversations, every turn &gt; 0.95}
    CACHE -- yes --> ANS[Cached answer]
    CACHE -- no --> PROV{LLM_PROVIDER}
    PROV -- claude --> PBC["build_claude_prompt<br/>system: guide rules + passage separation,<br/>attribution of translated works, mistaken premises<br/>user: passages · earlier turns · key terms · question"]
    PROV -- hf --> FIT[chunk_fit: split to the trained budget] --> PBP["build_phi3_prompt<br/>Phi-3 template, byte-identical to DPO training"]
    PBC --> CL[Claude Haiku 5.5 · Anthropic API · effort low]
    PBP --> HFG[AtmicIntelv2 on Hugging Face · diagram 5]
    CL --> POST[Post-process: single Sri, Action Plan removed for factual questions,<br/>coherence gate]
    HFG --> POST
    POST --> REL[Reliability = mean rerank of L1 + L2 used]
    ANS --> OUT
    REL --> OUT([Response: quotes + explanation + reliability +<br/>source chips: book / chapter, or 'curated summary'])
```

### 1d. Retrieval compared with an acharya

How a trained teacher of Sri Ramana's works picks the passages for a seeker's question, and how far 1b does the
same. Green: 1b does it; amber: partly; red: not done.

```mermaid
flowchart TD
    classDef have fill:#bbf7d0,stroke:#15803d,color:#000
    classDef part fill:#fde68a,stroke:#b45309,color:#000
    classDef gap fill:#fecaca,stroke:#b91c1c,color:#000

    A1["1 · Who is asking and why<br/>doubt, grief, practice, curiosity, a fact<br/><i>1b: small talk is recognised; otherwise no intent step;<br/>the Action Plan rule tells a fact from guidance</i>"]:::part
    A2["2 · Identify the keywords<br/>person, work, verse, Talk, date; 'he' from the conversation<br/><i>1b: tiered keywords, references, dates, resolve_he</i>"]:::have
    A3["3 · Remember which books have related passages<br/>knows which book, talk, letter or verse covers it<br/><i>1b: every chunk's keywords; the question's keywords set the base;<br/>an exact reference is pulled directly</i>"]:::have
    A4["4 · Filter the passages by meaning<br/><i>1b: embeddings, BM25, AtmicReRanker within the base;<br/>whole corpus for a teaching question with no names</i>"]:::have
    A5["5 · Read each passage in its setting<br/>who speaks, to whom, why<br/><i>1b: narrator header, attribution and who's-who lines;<br/>the questioner's level is not matched</i>"]:::part
    A6["6 · Teaching, incident or legend?<br/><i>1b: only Arunachala Puranam verses are flagged as mythology</i>"]:::part
    A7["7 · Check against other witnesses<br/><i>1b: no cross-book check</i>"]:::gap
    A8["8 · Extract and summarise the teaching<br/><i>Claude: keeps passages apart, respects who wrote what,<br/>corrects a mistaken premise</i>"]:::have
    A9["9 · Say how sure the books are<br/><i>reliability badge from the reranker scores of the passages used</i>"]:::have

    A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7 --> A8 --> A9
```

**Chunk headers.** Layer-2 chunks carry a book / chapter / narrator line, composition chunks an attribution line,
and chunks naming relatives or early devotees a who's-who line.

**Corpus scripts** (re-run after rebuilding the corpus): `split_layer2_pools.py`, `add_layer2_headers.py`,
`add_v2_headers.py`, `add_layer1_facts.py`, `add_ashram_points.py` / `add_ashram_today.py`,
`add_factual_summaries.py`, `import_gazetteer_xlsx.py`, `add_layer1_questions.py`, `build_citation_v3_vecs.py`,
`clean_layer1.py`, then `build_keywords.py` last. Checks: `utils/tests/eval_retrieval_prod.py`, `eval_feedback.py`.

**Source authority.** Bhagavan's own words first, then Muruganar and Arthur Osborne, then other devotees,
biographers and editors; where accounts differ, his is the entry. Claude's prompt leads with the highest source among
the passages. Curated files (`glossary.py`, `gazetteer.json`, `whos_who.json`, `factual_summaries.json`) follow the
same order and name the source when it is not Bhagavan.

**Answer cache review.** `/understood` stores a conversation as `pending`; nothing is served from cache until a
reviewer approves it (`utils/scripts/review_cache.py`: `list`, `approve`, `reject`). Changed turns reset it to
`pending`.

## 3. Frontend flow

```mermaid
flowchart TD
    START([Open site]) --> ROUTE{Route}
    ROUTE -- "/login" --> ENTER[Entry page: one ENTER button<br/>no account, no personal field]
    ROUTE -- "/privacy" --> NOTICE[One-page privacy notice]
    ROUTE -- "/chat" --> GUARD{Has token?}
    GUARD -- no --> ENTER
    ENTER --> SESS[/auth/session: bot check → random anonymous session/] --> CHAT
    NOTICE --> ENTER

    subgraph CHAT [Chat page, /chat]
        direction TB
        NOTE["Chat-start notice: don't share personal details;<br/>nothing is kept for you; anonymised conversations<br/>may be published after expert review.<br/>'Don't use my conversation' switch + takedown contact"] --> TYPE
        TYPE[Type question] --> PD{"JS validator: email / phone /<br/>Aadhaar / SSN / PAN / card?"}
        PD -- yes --> WARN["Short note: 'Please don't share<br/>personal details.' (warn, not block)"] --> SEND
        PD -- no --> SEND
        SEND[POST /query<br/>with history for turns 2-5, allow_publish]
        SEND --> SMALL{Small talk?}
        SMALL -- yes --> SHORT[Short reply only:<br/>no Explanation header, no Understood,<br/>no turn used, not sent back as history] --> TYPE
        SMALL -- no --> WAIT[Spinner]
        WAIT --> SHOW["Show answer:<br/>Quotes From Bhagavan/Muruganar:<br/>Explanation:<br/>Reliability badge, e.g. High · 0.78<br/>Source chips (book + author header, tap to open)"]
        SHOW --> UND{Understood?}
        UND -- yes --> UPOST["POST /understood → cached conversation,<br/>pending expert sign-off<br/>(skipped when allow_publish is off)"]
        UND -- no --> TYPE
        SHOW --> MAX{Turn 5 reached?}
        MAX -- yes --> NEWC[Start new conversation]
        MAX -- no --> TYPE
        UPOST --> NEWC
        NEWC --> TYPE
        SHOW --> DL["This Session panel: download HTML<br/>(expandable source chips) or text —<br/>question, quotes, explanation,<br/>sources, confidence score"]
    end

    CHAT --> PUB["Side panel also lists the expert-reviewed<br/>conversations published every 3 months<br/>(published.json; items without a sign-off dropped)"]

    CHAT --> ACT["Any activity → debounced heartbeat 10 s"]
    CHAT --> POLL[Poll /session/status every 30 s]
    POLL --> IDLE{Idle time}
    IDLE -- "3 min: banner (120 s left)" --> STAY[Any activity cancels]
    IDLE -- "4 min: modal (60 s left)" --> STAY
    IDLE -- "5 min" --> AUTO[Auto-logout: sendBeacon logout token<br/>reason = client_idle] --> ENTER
    CHAT --> LOGOUT[Logout button] --> FB[Optional feedback:<br/>age band, rating, comment<br/>stored with no session id]
    FB --> LO["POST /auth/logout, explicit →<br/>session destroyed, conversations unlinked,<br/>in-memory chat list cleared"] --> ENTER
```

## 4. Frontend ↔ backend interaction

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser (Angular)
    participant N as nginx (TLS, limits, static files)
    participant A as FastAPI (127.0.0.1:8000)
    participant D as SQLite
    participant X as AtmicReRanker (in-process)
    participant C as Anthropic API (Claude)

    B->>N: GET / (static build)
    N-->>B: index.html, hashed JS/CSS
    B->>N: POST /auth/session (one click; Turnstile token)
    N->>A: forwarded (rate limited, 6/min per IP)
    A->>A: bot check (visitor IP NOT forwarded to Cloudflare)
    A->>D: insert users row (random id + created_at only), insert session row
    A-->>B: JWT (with session id), session_id, random user_id — no email, name or any personal field
    loop each question (turns 1-5)
        B->>N: POST /query {query, session_id, turn, history}
        N->>A: Authorization: Bearer JWT
        A->>A: token firewall, session + owner checks
        A->>X: retrieval (diagram 1b): rerank pairs
        A->>A: cache check (small talk returns before retrieval)
        A->>C: generate (Claude)
        C-->>A: answer
        A->>D: conversation, retrievals, timings
        A-->>B: quotes, explanation, reliability, chunks, notice
    end
    B->>N: POST /understood {session_id, turn}
    A->>D: owner check from conversations, feedback, cache conversation (status pending)
    par every 10 s of activity
        B->>A: POST /session/heartbeat
    and every 30 s
        B->>A: GET /session/status
    end
    B->>N: POST /auth/logout/feedback (optional, anonymous: rating + comment only)
    B->>N: POST /auth/logout {logout_token = JWT, reason}
    A->>D: store SHA-256 of token + logout timestamp
    A->>D: unlink_session: conversations.session_id / user_id → NULL
    Note over A,D: sessions with no logout are stamped server_idle and unlinked by a 60 s sweep;<br/>once a day, rows past 180 days are deleted (purge_old_data)
```


## 5. Model usage

**Claude (`LLM_PROVIDER=claude`, default).** `llm.ClaudeLLM` sends the system prompt and user message to
`CLAUDE_MODEL` (default `claude-haiku-5-5`, effort `low`, up to 8,000 tokens). The SDK retries connection errors,
429 and 5xx twice; then the pipeline returns its "please try again" message. About $0.0004 per answer.

**Local model (`LLM_PROVIDER=hf`).** AtmicIntelv2 (Phi-3 mini) on CPU or Apple MPS, for development. The
cross-encoder runs in the app process.

Only generation is queued (`GEN_MAX_INFLIGHT`, `GEN_MAX_WAITING`, `GEN_QUEUE_TIMEOUT_S`); cache hits and glossary
answers bypass it. See `capacity.md`.

## 6. Database

SQLite in WAL mode (`DB_PATH`), created by `init_db`. Nothing identifies a person: `users` holds a random
per-visit id, and the dashed links are cut by `unlink_session()` when the visit ends. Fields and retention:
[privacy.md](privacy.md).

```mermaid
erDiagram
    USERS ||--o{ USER_SESSIONS : opens
    USERS ||..o{ CONVERSATIONS : "asks (link cleared at session end)"
    USERS ||--o{ FEEDBACK : gives
    USER_SESSIONS ||..o{ CONVERSATIONS : "contains (link cleared at session end)"
    USER_SESSIONS ||--o| CACHED_CONVERSATIONS : "cached once understood"
    CONVERSATIONS ||--o{ RETRIEVALS : "session + turn"
    CONVERSATIONS ||--o{ PIPELINE_TIMINGS : "session + turn"
    CONVERSATIONS ||--o{ SYSTEM_EVENTS : "session + turn"

    USERS {
        text user_id PK "random per visit; no account, never reused"
        text created_at
    }
    USER_SESSIONS {
        text session_id PK
        text user_id FK
        text created_at
        text logout_token_hash UK "SHA-256 of JWT; null until logout"
        text logout_timestamp
        text logout_source "explicit, client_idle, server_idle"
    }
    CONVERSATIONS {
        text msg_id PK
        text session_id FK "NULL once the visit ends"
        text user_id FK "NULL once the visit ends"
        int turn
        text query
        text query_normalised
        text answer
        real confidence "reliability score"
        text emotion "always general"
        text topic "source-file label, async"
        int is_cached
        int understood
        int allow_publish "0 = 'Don't use my conversation'; never cached, never reviewed"
        text timestamp
    }
    RETRIEVALS {
        text id PK
        text session_id
        text user_id FK
        int turn
        int layer "1 or 2"
        int rank
        text chunk_id
        text collection
        text type
        text corpus "bhagavan, anchor_biased, anchor_blind, ledger"
        real rrf_score
        real step2_score
        real quoter_score "L1"
        real embedding_score "L1"
        real query_passage_score "L2"
        real passage_passage_score "L2 vs C1"
        real rerank_score
        int is_anchor "L1 C1"
        int display_flag "L1, max 2"
        int next_step_flag "L1, C1"
        int bhagavan_flag "L2"
        int multi_turn_flag "L2"
        text timestamp
    }
    PIPELINE_TIMINGS {
        text log_id PK
        text session_id
        text user_id FK
        int turn
        text stage
        text outcome
        int duration_ms
        text payload_json
        text timestamp
    }
    SYSTEM_EVENTS {
        text log_id PK
        text session_id
        text user_id FK
        int turn
        text event_type
        text severity "info, warn, error, critical"
        text component
        text message
        text metadata
        text timestamp
    }
    FEEDBACK {
        text id PK
        text session_id
        text user_id FK
        int turn
        text rating "up or down"
        real confidence
        text emotion
        int use_for_finetuning
        text timestamp
    }
    LOGOUT_FEEDBACK {
        text id PK "anonymous: no user or session link at all"
        text age_group "coarse band; nothing on the row to attach it to"
        int rating "1-5"
        text comment
        text timestamp
    }
    CACHED_CONVERSATIONS {
        text id PK
        text session_id UK "NULL once the visit ends"
        text user_id "NULL once the visit ends"
        int n_turns
        text turns_json "all turns + per-turn embeddings"
        text created_at
        text status "pending / approved / rejected; only approved is served"
        text reviewed_by "expert sign-off: accurate AND nothing identifying"
        text reviewed_at
        text published_at "stamped by publish_review.py"
    }
```
