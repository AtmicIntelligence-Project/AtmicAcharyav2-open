# Architecture diagrams


All diagrams are [Mermaid](https://mermaid.js.org/) and render on GitHub, GitLab, VS Code (Mermaid extension) and mermaid.live.
Numbers (weights, limits, timings, counts) are the values in `backend/config.py`, the data files and the code
as of November 2026.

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

**Keyword tiers** (`build_keywords.py`, `keywords.py`):

| Tier | What | Examples |
|---|---|---|
| 1 specific | who's-who people, family, saints, animals, deities, events; years; practices and concepts in under 3% of Layer-2 chunks | Suri Nagamma, Cow Lakshmi, 1949, Golden Jubilee, pranayama, OM |
| 2 works and places | Bhagavan's compositions and source books, Ashram buildings, caves, temples | Upadesa Undiyar (= Upadesa Saram), Guru Vachaka Kovai, Old Hall, Skandasramam |
| 3 general | core teaching words and concepts in 3% or more of chunks | who am i, self, mind, heart, guru, ego |
| 4 other | proper nouns and non-English words found in the chunks (4+ letters, not English, in 3 records to 1% of them), events, full dates | Brunton, sphurana, Ramana Jayanti, 1896-09-01 |
| references | Talk N, Letter N, a work's verse or question, a full date | Talk 169, Letter 154, Upadesa Undiyar v5, Nan Yar q10, 1945-11-24 |

Aliases share one keyword (Pathala Lingam = Patalalingam; "Who am I?" with a number = Nan Yar). Talks, Letters
and Day by Day are **books**: they scope a pinned reference but never filter the base.

### 1b. Retrieval

Two layers. **Layer 1** finds quotes: only the direct words of Bhagavan or Muruganar (shown to the user).
**Layer 2** finds context passages (fed only to the model). Turn 1 uses the question; on a follow-up Claude Haiku
reads the earlier questions and answers and rewrites the question to stand alone (below).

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

**His own words, always.** One context slot is reserved for Bhagavan's own words (1 of 4 on a first question,
on a follow-up with Claude, 1 of the 3 passages): the best-reranked bhagavan-flagged passage. For teaching and every other
non-factual question it is mandatory. For a factual question (`postprocess.is_factual`: who / when / where /
which), it is kept only when his words rank at least as well as the passage they would displace, since a birth
date or a school lives in a biography. A pinned reference keeps the lead; the slot follows it unless a pinned
passage is already his words.

**Key source books (Layer 2 only).** The cross-encoder scores 20 candidates (10 anchor-biased + 10 anchor-blind;
it runs in the app process), plus up to 3 reserved from the gazetteer-expanded query. Passages of the key books get a bonus of `chunk_book_boost` (0.03) on their rerank score when
ordering: for a teaching question Talks with Sri Ramana Maharshi, Day by Day with Bhagavan and The Teachings of
Ramana Maharshi in His Own Words; for a factual one Self-Realisation and Sri Ramana Leela (matched on the chunk
header). `rerank_score` stays the cross-encoder's (it is logged and averaged for reliability); the order uses
`score` = rerank + bonus. A bonus cannot lift a passage the cross-encoder scores far lower (Talk 22 on diet,
0.5, against editorials at 0.9), so there is also a **book slot**: when none of the chosen passages is from those
books, the best one scoring at least `chunk_book_slot_min` (0.5) takes the weakest place. Below the floor
nothing changes, so a passing mention ("Nagamma's brother" in Day by Day) never displaces a fact.

**Vedanta terms.** The keyword lexicon also takes the glossaries of The Collected Works of Ramana Maharshi and of
Ramana Maharshi and the Path of Self-Knowledge (`utils/scripts/glossary_terms.txt`; alternate spellings on one
line). Concept terms match their sh / s spellings and joined forms, so "manonasha", "mano-nasa" and "manonasa"
are one keyword; "seeker" = sadhaka / sadhak, and vegetarian / meat eating / sattvic food = diet.

**Life events, years and names.** Three more sources feed the keywords:
- `utils/scripts/life_event_phrases.txt`: events of Bhagavan's life, each with the names a question uses and the
  phrases the books describe it with ("farewell note" = "in search of my Father"; "leaving home" = "class on
  electricity"), from the Layer-2 chunks of Self-Realisation, Sri Ramana Leela, Osborne's Path of Self-Knowledge
  and Letters. `add_gazetteer_terms.py` writes them to the `events` list of `gazetteer.json`, so a question naming
  the event also gets the books' phrases in its BM25 query. Events are not names: the reranker's "Also called" line
  (`expansion.groups_in`) shows only the name `groups`, never an event's phrase list. Questions are matched after
  `resolve_he` ("his" -> "Bhagavan's"; after "his brother", "he" is the brother). His ancestors (the family curse)
  and his brothers are events too.
- Every year from 1879 to 1950 is a keyword of its own (also there), tied to no event: "What happened in 1924?"
  keeps every passage naming 1924. Full dates are keywords already (`keywords.dates`).
- `utils/scripts/named_entities.txt`: deities (with those of the Arunachala Puranam), sages and saints in the books
  and referred to by Bhagavan, devotees and visitors (Letters, Sri Ramana Leela, Self-Realisation, Talks, Day by
  Day), places of Tiruvannamalai (tirthams, Ashta Lingams, gopurams) and other kshetras, one line of spellings
  each, and the animals, birds and trees he cared for. Relatives are also named by relation ("Bhagavan's father"
  = Sundaram Iyer), and every "Bhagavan's ..." keyword also under his other names, as the biographies write them
  ("Sri Ramana's brothers", "the Maharshi's younger brother", "the brothers of Ramana Maharshi"; `HIS_NAMES`).
  `build_keywords.py` reads it directly: keywords only, never added to a BM25 query. A bare name
  shared by two entities is left out (Gautama, Ganapati, Lakshmi, Meru). Its `@ group: members` lines give a chunk
  whose text names a member the group's keyword too (not its header, which names the book's author on every chunk):
  Bhagavan's brothers, Bhagavan's family, animals, birds, trees; western devotees, Indian devotees (Tamil, Telugu,
  North Indian, others), women devotees, Bhagavan's attendants, authors and biographers, sages and saints; deities,
  kshetras, Tiruvannamalai temples and tirthams, Ashram buildings; Bhagavan's life events. A member can be in several
  groups (Arthur Osborne: western devotees, authors and biographers); groups nest (Indian devotees holds Tamil
  devotees). Arunachala is in none (named everywhere). The groups and their members are also written to
  `keywords.json` (`groups`) for `keywords.related`. Membership is drawn from the books and who's-who; for review.

**Questions asking several things.** `sub_requests` splits "When was he born, and who were his parents?" at "?",
";" and ", and <question word>" (parts of 3+ words; at most `chunk_sub_requests_max` = 3). Each part is retrieved
and reranked on its own, and its best passage gets a place among the final passages when it is not already
there, so the model sees an answer to every part.

**Query plan (Claude Haiku, `query_plan.py`).** Before the keyword filter, with Claude as the answer model, Haiku
reads the question (and the last two) and returns JSON: up to 8 `keywords` the question is about, by the names the
books use, and `requests`, empty unless the question asks clearly different things (then 2 or 3, each complete and
searchable on its own, never the question itself). `retrieve_v2` appends the keywords to the keyword text, so Layer 1
and Layer 2 are both filtered with them (the lexicon maps a name or alias to its canonical keyword; the filter keeps
passages carrying any of the keys, so extra keywords widen the match and never narrow it). The pinned references
still come from the question's own text. The requests replace the rule-based `sub_requests` split above: each is
retrieved on its own (no anchor, its own keywords) and reranked against itself, and its best passage gets a place
among the final passages. At most `query_plan_max_requests` = 3. No plan (`LLM_PROVIDER=hf`, no key, an error, a
`query_plan_timeout_s` = 4 s timeout, an unreadable reply, `QUERY_PLAN=false`): the lexicon match and `sub_requests`.
The call adds about a second before retrieval; the plan is logged (`query plan: {...}`).

**Embeddings.** EmbeddingNandi-450M (FrontiersMind, Apache-2.0, 1024-dim, mean pooling, L2-normalised) replaced
AtmicEmbeddingv3: queries use `encode_query` and passages `encode_document` (the model's own task prompts), texts
cut at 512 tokens. Its vectors are stored in `layer2_biased.jsonl` / `layer2_blind.jsonl` (`embedding`) and
`data_cache/citation_v3_vecs.npy`; `utils/scripts/reembed_layer2.py` and `build_citation_v3_vecs.py` write them,
`check_embeddings.py` verifies them against the model, and `reembed_cache.py` refreshes the cached conversations'
question vectors. The remote code is pinned (`embedding_revision`). The AtmicReRanker is unchanged; AtmicQuoterv3 (Layer 1's stored `embedding`, 384-dim) is no longer used at runtime. The Layer-2 vectors and `citation_v3_vecs.npy` always come from the same model and revision.

**Factual tests grade facts.** R4 / R12 (factual and life questions) are graded on whether the expected fact
reaches the model: `utils/tests/r4_r12_facts.jsonl` holds each question's expected answer and the patterns that
must all appear in the final passages' header + text (`eval_retrieval_prod.py`, gold type `facts`).

**Removed: all 4,066 `RAG_gold_v2` passages** (curated answers to single questions, not book text); the previous
file is `layer2_biased.jsonl.pre_gold_removal`. The 1,123 headerless `RAG_factual_v2` passages are headed "Fact
sheet extracted from approved books" (the name on the source chips); the previous file is
`layer2_blind.jsonl.pre_factual_rename`.

**Earlier removed: 124 curated answers headed "The Mountain Path (editorial)".** They were `RAG_gold_v2` answers written
for single questions (visitor and reviewer questions such as "Can I eat Beef?" or "…Is this information
correct?"), mislabelled with the journal's name by `add_v2_headers.py` (their source record's `source_pdf`) and
flagged as Bhagavan's words. Written for near-identical questions, they outranked the books (0.9 against 0.5 for
Talk 22) and took the Bhagavan slot. Their ids are in `data_cache/removed_mountain_path_ids.json`; the previous
file is `layer2_biased.jsonl.pre_mountain_path_removal`.

**Follow-ups with Claude.** On every follow-up Haiku (the query plan call) is given the last `ledger_max_turns`
questions and their answers (each clipped to 600 characters) and returns a stand-alone `query`: pronouns and "that"
resolved, the topic named. That query is what Layer 1 and Layer 2 rank against; with no plan the ranking text is the
earlier questions plus this one (above). The keyword text keeps the earlier topic when the follow-up names nothing
specific. There is no separate retrieval for the current question and none from the earlier answers (both removed):
a follow-up retrieves like a first question, then takes 3 passages and the ledger, which goes into Claude's prompt
but is not shown in the source panel.

**Gazetteer step and expanded-query comparisons.** Before the keyword filter, `expansion.aliases` appends every
name of every gazetteer group or event the text mentions (whole, in order), so the filter sees each alias ("Nan Yar"
brings "Who Am I", "Self-Enquiry"). Pinned references still use the question's own text. When the gazetteer knows
a name in the question, `expansion.alias_query` builds "question (also called: ...)", capped at 300 characters, and
it is searched too: in Layer 1 and in Layer 2 the best `expanded_reserve` = 3 candidates not already in the pool
reach the cross-encoder, scored against the expanded query, and compete with the rest. No gazetteer name: no
extra search and no extra cross-encoder call.

**No repeats.** Before the passages go to the model, `select_final` skips any that repeats one already chosen
(`near_duplicate`: 60% of the shorter text's word triples in the other: a chunk of another, the same story in two
books, the same quote in both pools) and takes the next best, so the model gets distinct passages.

**Base, not a boost.** When a question names something, each stage scores only the chunks carrying it (no
filling from the rest); a pool with none of them is used whole. A question with no keywords searches the whole
corpus by meaning. Gazetteer aliases also expand the BM25 query.

**The cross-encoder's view.** AtmicReRanker scores each chunk as its book / narrator header, the who's-who names
it mentions (`Names:`), the gazetteer variants of names in it (`Also called:`), then the text. The model sees the
text with its header, attribution and who's-who lines (`prompt_builder`).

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

**Chunk headers.** Each Layer-2 chunk carries its book / chapter / narrator line; composition chunks get an
attribution line ("by Sri Adi Sankaracharya; translated into Tamil verse by Sri Ramana Maharshi"), and chunks
naming Bhagavan's relatives or early devotees a who's-who line. The source chips show the plain header.

**Corpus scripts** (re-run after rebuilding the corpus; each replaces its own rows): `split_layer2_pools.py`,
`add_layer2_headers.py`, `add_v2_headers.py`, `add_layer1_facts.py`, `add_ashram_points.py` /
`add_ashram_today.py`, `add_factual_summaries.py`, `import_gazetteer_xlsx.py`, `add_layer1_questions.py`,
`build_citation_v3_vecs.py`, `clean_layer1.py`, then **`build_keywords.py` last** (it reads the final texts).
Retrieval checks against the real models: `utils/tests/eval_retrieval_prod.py` (production pipeline, model
stubbed) and `utils/tests/eval_feedback.py`.

**Source authority.** One order of authority governs the corpus, its curated files and the answers:

| Subject | Primary | Then | Then |
|---|---|---|---|
| Vedantic terms and the teaching | Bhagavan's own words (his compositions; his replies in Talks, Day by Day, Letters, Gospel and the like) | Muruganar, Arthur Osborne | other devotees, biographers, editors |
| Bhagavan's life, experiences, events, everything about him | what Bhagavan himself said | Muruganar, Arthur Osborne | other reminiscences and biographies |
| Arunachala, Hindu gods and goddesses | Bhagavan | others | |

- **Answers:** Claude's prompt (`CLAUDE_SYSTEM_PROMPT`) leads with the highest source among the passages and gives
  a lower one only as that writer's account, never over Bhagavan's own words.
- **Curated files** (`glossary.py` definitions, `gazetteer.json`, `whos_who.json`, `factual_summaries.json`,
  prompt attribution lines): write each entry from the highest source that covers it, and name the source
  when it is not Bhagavan (`sources` in a factual summary). Where Bhagavan's own account differs from a
  biographer's (a date, a place, how something happened), his account is the entry; the other is at most a note.
  A definition taken from a general dictionary or from memory, not from these sources, should be replaced.

**Answer cache review.** `/understood` stores the conversation as `pending`; nothing is served from cache until a reviewer approves it with `utils/scripts/review_cache.py` (`list`, `approve`, `reject` by session-id prefix). Rejected rows stay as training data but are never served. If the same session is understood again with changed turns it goes back to `pending`. `init_db` adds the `status` column to older databases, with every existing row `pending`.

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

**Claude (`LLM_PROVIDER=claude`, the default).** `llm.ClaudeLLM` sends `build_claude_prompt`'s system prompt and
user message to `CLAUDE_MODEL` (default `claude-haiku-5-5`, effort `low`, up to 8,000 tokens including
thinking). The SDK retries connection errors, 429 and 5xx twice; after that the pipeline returns its "please try
again" message (`ModelLoadingError`), and a refusal returns the fallback answer. About 1,500 input and 200-400
output tokens per answer: roughly $0.0004 on Haiku 5.5. Nothing to warm up.

**Local model (`LLM_PROVIDER=hf`).** AtmicIntelv2 (Phi-3 mini) runs in the app process on CPU or Apple MPS,
prompted by `build_phi3_prompt`. The cross-encoder (AtmicReRanker) is scored in the app process too.

Only generation is queued (`asyncio.Semaphore`, `GEN_MAX_INFLIGHT`, `GEN_MAX_WAITING`, `GEN_QUEUE_TIMEOUT_S`): cache
hits and glossary answers return before this step, and a full waiting room returns a friendly "busy, try again"
answer. Scaling notes are in `capacity.md`.

## 6. Database

SQLite in WAL mode (`DB_PATH`), created fresh by `init_db`, which also anonymises a database
from the account era in place (see `_migrate_anonymous`). Nothing here identifies a person:
`users` holds a random per-visit id and nothing else, and the dashed links below are cut by
`unlink_session()` when the visit ends. Every field and its retention: **[privacy.md](privacy.md)**.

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

Gone with the accounts: `LOGIN_FAILURES`, `PASSWORD_RESETS` and `SAVED_CHATS`. `init_db` drops
them from an existing database.

**What the November 2026 changes write** (no schema change; same tables and columns):

- `RETRIEVALS`: with Claude, up to 4 Layer-2 rows on a first question, or 4 + the ledger (rank 5) on a follow-up;
  there only the ledger has `multi_turn_flag = 1`, so the rank-3 CHECK still holds. A pinned reference leads
  at rank 1 with `bhagavan_flag = 0`.
- `PIPELINE_TIMINGS`: a `smalltalk` stage for greetings (which write no conversation, retrieval or usage row);
  the `build_prompt` payload carries `llm`.
- `CONVERSATIONS` / `CACHED_CONVERSATIONS`: unchanged. Small talk is not stored as a turn. The book cache
  (`data/book_cache.json`, a file) can answer a first question before the conversation cache is read.
