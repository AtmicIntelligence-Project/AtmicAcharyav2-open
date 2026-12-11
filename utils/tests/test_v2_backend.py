import asyncio
import sqlite3
import types

import httpx
import pytest

import db
import llm
from config import cfg


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body, ""

    def json(self):
        return self._body


def test_cache_requires_every_turn_above_threshold():
    a, b, c = [1, 0], [0.99, 0.05], [0, 1]
    assert db.conversation_matches([a, a], [a, b], 0.95)
    assert not db.conversation_matches([a, a], [c, a], 0.95)   # a previous turn differs
    assert not db.conversation_matches([a, a], [a, c], 0.95)   # current turn differs
    assert not db.conversation_matches([a], [a, a], 0.95)      # cached conversation too short
    assert not db.conversation_matches([a], [[0.9, 0.44]], 0.95)  # cosine 0.9 < 0.95


def test_retrievals_check_constraints(tmp_path):
    path = str(tmp_path / "r.db")
    asyncio.run(db.init_db(path))
    cols = ("id,session_id,turn,layer,rank,chunk_id,corpus,bhagavan_flag,multi_turn_flag,is_anchor")

    def ins(*v):
        with sqlite3.connect(path) as c:
            c.execute(f"INSERT INTO retrievals ({cols}) VALUES (?,?,?,?,?,?,?,?,?,?)", v)

    ins("1", "s", 1, 1, 1, "c", None, 0, 0, 1)                     # ok
    ins("2", "s", 1, 2, 1, "c", "bhagavan", 1, 0, 0)               # ok
    ins("3", "s", 1, 2, 3, "c", "ledger", 0, 1, 0)                 # ok
    for bad in [("4", "s", 1, 3, 1, "c", None, 0, 0, 0),           # layer
                ("5", "s", 1, 1, 1, "c", None, 2, 0, 0),           # flag not 0/1
                ("6", "s", 1, 2, 1, "c", "anchor_blind", 1, 0, 0), # rank1 bhagavan needs corpus
                ("7", "s", 1, 2, 3, "c", "anchor_blind", 0, 1, 0)]:  # rank3 multi-turn needs ledger
        with pytest.raises(sqlite3.IntegrityError):
            ins(*bad)


def test_logout_hash_idempotent_and_sweep_and_topic(monkeypatch, tmp_path):
    path = str(tmp_path / "s.db")
    asyncio.run(db.init_db(path))
    with sqlite3.connect(path) as c:
        c.execute("INSERT INTO users (user_id) VALUES ('u')")

    async def go():
        for s in ("s1", "s2", "s3"):
            await db.register_session(s, "u", path)
        assert await db.record_logout("s1", "u", "tok", "explicit", path)
        assert await db.record_logout("s1", "u", "tok", "explicit", path)   # idempotent
        assert not await db.record_logout("s2", "u", "tok", "explicit", path)  # hash UNIQUE
        db._sessions["s2"]["last_activity"] -= 10 * 60                        # idle > 5 min
        assert await db.sweep_idle_sessions(path) == 1                       # s2 only; s3 is active
    asyncio.run(go())
    with sqlite3.connect(path) as c:
        get = lambda s: c.execute("SELECT logout_token_hash, logout_timestamp, logout_source FROM user_sessions WHERE session_id=?", (s,)).fetchone()
        assert len(get("s1")[0]) == 64 and get("s1")[2] == "explicit" and "tok" not in str(get("s1"))
        assert get("s2")[1] and get("s2")[2] == "server_idle"
        assert get("s3") == (None, None, None)
        c.execute("INSERT INTO conversations (msg_id,session_id,user_id,turn,query,query_normalised,answer) VALUES ('m','s1','u',1,'q','q','a')")
    asyncio.run(db.set_conversation_topic(path, "s1", 1, "grace"))
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT topic FROM conversations").fetchone() == ("grace",)


def test_logout_endpoint_without_auth_header(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from auth import create_token
    import main
    path = str(tmp_path / "e.db")
    monkeypatch.setattr(cfg, "db_path", path)
    asyncio.run(db.init_db(path))
    with sqlite3.connect(path) as c:
        c.execute("INSERT INTO users (user_id) VALUES ('u')")
    asyncio.run(db.register_session("sx", "u", path))
    tok = create_token("u", session_id="sx")
    cl = TestClient(main.app)                        # no lifespan, no Authorization header
    assert cl.post("/auth/logout", json={"logout_token": tok}).status_code == 200
    assert cl.post("/auth/logout", json={"logout_token": tok}).status_code == 200
    assert cl.post("/auth/logout", json={"logout_token": tok + "x"}).status_code == 401
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT logout_source FROM user_sessions").fetchone() == ("explicit",)


def test_bhagavan_slot_is_mandatory_and_takes_his_best_words(monkeypatch):
    import retriever, chunk_retriever, citation_retriever, reranker
    from chunk_retriever import ChunkHit

    def hit(uid, text):
        return ChunkHit(uid=f"RAG_bio.jsonl::{uid}", text=text, source_file="RAG_bio.jsonl", collection_tag="bio",
                        corpus="anchor_biased", bhagavan=uid.startswith("bh"))

    def run(bh_score, own=()):
        biased = [hit("a", "A"), hit("b", "B"), hit("c", "C"), hit("bh2", "BH2")]
        monkeypatch.setattr(citation_retriever, "retrieve_citations", lambda q, *a: [])
        monkeypatch.setattr(chunk_retriever, "retrieve_chunks", lambda q, *a: (biased, [], hit("bh", "BH")))
        monkeypatch.setattr(chunk_retriever, "is_bhagavan", lambda uid: uid.split("::")[1] in own)
        scores = {"A": 0.95, "B": 0.93, "C": 0.91, "BH": bh_score, "BH2": 0.6}
        monkeypatch.setattr(reranker, "score_pairs", lambda q, texts: [scores[t] for t in texts])
        final, _ = retriever.retrieve_v2("q", [0.0], 1)
        return [c.chunk_id.split("::")[1] for c in final]

    assert run(0.20) == ["bh", "a", "b"]                 # always one slot of his words, however weak
    assert run(0.20, own=("bh2",)) == ["bh2", "a", "b"]  # his best-reranked words take it (a flagged candidate)
    assert run(0.90, own=("bh2",)) == ["bh", "a", "b"]


def test_reranker_sees_the_chunk_header(monkeypatch):
    import retriever, chunk_retriever, citation_retriever, reranker
    from chunk_retriever import ChunkHit

    def hit(uid, text):
        return ChunkHit(uid=f"RAG_dialogues.jsonl::{uid}", text=text, source_file="RAG_dialogues.jsonl",
                        collection_tag="dialogues", corpus="anchor_biased", bhagavan=False, header="Talks, Talk 20")

    seen = []
    monkeypatch.setattr(reranker, "score_pairs", lambda q, texts: seen.extend(texts) or [0.9] * len(texts))
    monkeypatch.setattr(citation_retriever, "retrieve_citations", lambda q, *a: [])
    monkeypatch.setattr(chunk_retriever, "retrieve_chunks", lambda q, *a: ([hit("a", "Abide as the Self."), hit("b", "B.")], [], None))
    retriever.retrieve_v2("q", [0.0], 1)
    assert seen == ["Talks, Talk 20\nAbide as the Self.", "Talks, Talk 20\nB."]


def test_referenced_passage_is_pinned_ahead_of_bhagavan_slot(monkeypatch):
    import retriever, chunk_retriever, citation_retriever, reranker, keywords
    from chunk_retriever import ChunkHit

    def hit(uid, text, kw, bh=False):
        return ChunkHit(uid=f"RAG_dialogues.jsonl::{uid}", text=text, source_file="RAG_dialogues.jsonl",
                        collection_tag="dialogues", corpus="anchor_biased", bhagavan=bh)
    kws = {"RAG_dialogues.jsonl::t169": ["Talk 169"], "RAG_dialogues.jsonl::a": [], "RAG_dialogues.jsonl::b": [],
           "RAG_dialogues.jsonl::bh": []}
    scores = {"Talk 169 text.": 0.3, "A.": 0.9, "B.": 0.8, "Bhagavan words.": 0.95}
    monkeypatch.setattr(reranker, "score_pairs", lambda q, texts: [scores[t] for t in texts])
    monkeypatch.setattr(citation_retriever, "retrieve_citations", lambda q, *a: [])
    monkeypatch.setattr(chunk_retriever, "keywords_of", lambda uid: kws.get(uid, []))
    monkeypatch.setattr(chunk_retriever, "retrieve_chunks", lambda q, *a: (
        [hit("a", "A.", []), hit("t169", "Talk 169 text.", ["Talk 169"]), hit("b", "B.", [])], [], hit("bh", "Bhagavan words.", [], True)))
    final, _ = retriever.retrieve_v2("What did Bhagavan say in Talk 169?", [0.0], 1)
    assert [c.chunk_id.split("::")[1] for c in final] == ["t169", "bh", "a"]  # pinned first, then the Bhagavan slot
    final, _ = retriever.retrieve_v2("What did Bhagavan say about peace?", [0.0], 1)
    assert [c.chunk_id.split("::")[1] for c in final] == ["bh", "a", "b"]     # no reference: unchanged
    kws.update({"RAG_dialogues.jsonl::a": ["1945-11-24", "Letters From Sri Ramanasramam"],
                "RAG_dialogues.jsonl::b": ["1945-11-24", "Day By Day With Bhagavan"]})
    monkeypatch.setattr(keywords, "reference_keys", lambda q: {"1945-11-24"})
    monkeypatch.setattr(keywords, "works_in", lambda q: {"Day By Day With Bhagavan"})
    final, _ = retriever.retrieve_v2("Day by Day with Bhagavan on 24 November 1945?", [0.0], 1)
    assert final[0].chunk_id.endswith("::b")                                   # the named book's entry, not the Letter


def test_referenced_quote_is_displayed_and_anchors():
    import citation_retriever, keywords
    from citation_retriever import CitationHit
    h = lambda cid, rr, qs: CitationHit(citation_id=cid, text=cid, source_reference="", label="", embed_score=0.0,
                                        embedding_score=0.0, rerank_score=rr)
    hits = [h("x", 0.9, 0.9), h("t", 0.4, 0.1), h("y", 0.8, 0.8)]
    hits[0].display_flag = hits[0].is_anchor = hits[2].display_flag = True
    keywords.load({}, [])
    try:
        citation_retriever.pin_quotes("What did Bhagavan say in Talk 169?", hits, {"x": [], "t": ["Talk 169"], "y": []})
        assert [(x.citation_id, x.display_flag, x.is_anchor) for x in hits] == [("x", False, False), ("t", True, True), ("y", False, False)]
        hits2 = [h("x", 0.9, 0.9)]
        hits2[0].display_flag = True
        citation_retriever.pin_quotes("What is peace?", hits2, {"x": []})
        assert hits2[0].display_flag                                         # no reference: unchanged
    finally:
        keywords.load()


def test_reranker_context_names_and_name_variants():
    import retriever
    from retriever import RetrievedChunkV2
    c = RetrievedChunkV2(chunk_id="x", text="Echammal served Shiva at the hill.", collection="c", source_file="f", header="Day by Day")
    assert retriever.rerank_text(c) == ("Day by Day\nNames: Echammal\nAlso called: Echammal = Echamma = Lakshmi Ammal; "
                                        "Siva = Shiva = Mahadeva\nEchammal served Shiva at the hill.")


def test_factual_vs_teaching_questions():
    from postprocess import is_factual
    for q in ("Who wrote Guru Ramana?", "When did his father die?", "What happened in November 1907?", "Which cow did he declare liberated?"):
        assert is_factual(q), q
    for q in ("Is Bhakti alone sufficient?", "Why do we suffer?", "Which is better, bhakti or jnana?",
              "What did Bhagavan say about japa?", "Where should I begin my practice?"):
        assert not is_factual(q), q


def test_reranker_scores_shortest_first_in_batches_but_returns_caller_order(monkeypatch):
    import torch
    import reranker

    batches = []

    class Enc(dict):
        def to(self, device):
            return self

    def tokenizer(pairs, **kwargs):
        batches.append([p for _q, p in pairs])
        return Enc(lens=torch.tensor([float(len(p)) for _q, p in pairs]))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, lens):   # P(relevant) rises with passage length: easy to check
            return types.SimpleNamespace(logits=torch.stack([torch.zeros_like(lens), lens / 10], 1))

    monkeypatch.setattr(reranker, "load_model", lambda: (Model(), tokenizer))
    texts = ["x" * n for n in (9, 2, 7, 1, 30, 4, 5)]
    scores = reranker.score_pairs("q", texts)
    expect = [torch.tensor([0.0, len(t) / 10]).softmax(-1)[1].item() for t in texts]
    assert scores == pytest.approx(expect)                       # caller's order, not sorted order
    assert all(len(b) <= reranker._BATCH for b in batches)
    assert [len(p) for b in batches for p in b] == sorted(len(t) for t in texts)   # shortest first
    assert reranker.score_pairs("q", []) == []


class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def test_keywords_tiers_and_keyword_first_order():
    import numpy as np
    import keywords
    keywords.load({"suri nagamma": ["Suri Nagamma", 1], "nagamma": ["Suri Nagamma", 1], "old hall": ["Old Hall", 2],
                   "upadesa saram": ["Upadesa Undiyar", 2], "upadesa undiyar": ["Upadesa Undiyar", 2],
                   "nan yar": ["Nan Yar", 2], "virupaksha cave": ["Virupaksha Cave", 2],
                   "who am i": ["who am i", 3], "mind": ["mind", 3]}, ["Upadesa Undiyar", "Nan Yar"])
    try:
        assert keywords.extract("Nagamma sat in the Old Hall in 1949; Suri Nagamma wrote.") == ["Suri Nagamma", "Old Hall", "1949"]
        assert keywords.query_keys("Who am I? What did Nagamma say in 1949?") == [{"Suri Nagamma", "1949"}]   # specific wins
        assert keywords.query_keys("Who am I? How to still the mind?") == [{"who am i", "mind"}]           # else general
        assert keywords.query_keys("He was lazy.") == []
        assert keywords.extract("The Essence of Instruction (Upadesa Saram) verses 6-7 say") == ["Upadesa Undiyar", "Upadesa Undiyar v6", "Upadesa Undiyar v7"]
        assert keywords.query_keys("What does verse 5 of Upadesa Saram say?") == [{"Upadesa Undiyar v5"}, {"Upadesa Undiyar"}]
        assert keywords.query_keys("Question 10 of Who am I?") == [{"Nan Yar q10"}, {"Nan Yar"}]
        assert "Virupaksha Cave v5" not in keywords.extract("At Virupaksha Cave he wrote verse 5.")   # a place, not a work
        assert "Upadesa Undiyar v32" not in keywords.extract("Upadesa Saram is short. Muruganar explains verse 32.")   # other clause
        assert "Upadesa Undiyar v1" in keywords.extract("Collected Works of Ramana Maharshi, Upadesa Saram: Verse 1: Action yields fruit")
        assert keywords.query_keys("What happened on 1 September 1896?") == [{"1896-09-01"}, {"1896"}]   # a date is exact
        assert keywords.query_keys("What did Nagamma write in Letter 154?") == [{"Letter 154"}, {"Suri Nagamma"}]
        assert keywords.pool_keys([{"Letter 154"}, {"Suri Nagamma"}], [["Suri Nagamma"], []]) == {"Suri Nagamma"}   # pool lacks the letter
        rows = [["mind"], [], ["Old Hall", "1949"], ["Suri Nagamma"]]
        assert keywords.matched_first(np.array([0, 1, 2, 3]), {"Suri Nagamma", "1949"}, rows).tolist() == [2, 3]   # no filling
        assert keywords.matched_first(np.array([0, 1]), {"Old Hall"}, rows).tolist() == [0, 1]   # none in this pool: all
        assert keywords.matched_first(np.array([1, 0]), set(), rows).tolist() == [1, 0]
        keywords.load({"talks with sri ramana maharshi": ["Talks With Sri Ramana Maharshi", 2]}, ["Talks With Sri Ramana Maharshi"],
                      ["Talks With Sri Ramana Maharshi"])
        assert keywords.query_keys("Who recorded Talks with Sri Ramana Maharshi?") == []   # a book: no filter
        assert keywords.works_in("Talk 5 of Talks with Sri Ramana Maharshi") == {"Talks With Sri Ramana Maharshi"}   # still scopes
    finally:
        keywords.load()


def test_follow_ups_keep_the_conversation():
    import retriever, keywords
    keywords.load({"kunju swami": ["Kunju Swami", 1], "who am i": ["who am i", 3], "mind": ["mind", 3]}, [])
    try:
        h = [{"question": "Who was Kunju Swami?", "answer": "An attendant."}]
        # nothing specific in the follow-up: the earlier topic sets the keyword base
        assert retriever.keyword_query("And his mother?", h, 2) == "Who was Kunju Swami? And his mother?"
        assert retriever.keyword_query("Who was Kunju Swami?", [], 1) == "Who was Kunju Swami?"            # turn 1: itself
        h2 = [{"question": "Who am I?", "answer": "Enquire."}]
        assert retriever.keyword_query("When I ask this I get a headache", h2, 2) == "When I ask this I get a headache"
        # ranked against the conversation's questions
        assert retriever.retrieval_query("When I ask this I get a headache", h2, 2) == "Who am I? When I ask this I get a headache"
        assert retriever.retrieval_query("Who am I?", None, 1) == "Who am I?"
        # he / his with nobody named is Bhagavan; a named person keeps the pronoun
        assert retriever.resolve_he("When did his father die?", []) == "When did Bhagavan's father die?"
        assert retriever.resolve_he("And his mother?", h) == "And his mother?"
    finally:
        keywords.load()


def test_small_talk_is_recognised_and_left_out_of_follow_up_retrieval():
    import smalltalk, retriever
    for m, k in [("Hi", "greeting"), ("Namaste 🙏", "greeting"), ("Thank you so much for the answer", "thanks"),
                 ("ok", "ack"), ("Bye", "goodbye"), ("Hi, who was Muruganar?", None),
                 ("What is a good morning practice?", None), ("Who am I?", None)]:
        assert smalltalk.kind(m) == k, m
    h = [{"question": "Hi", "answer": "Namaste."}, {"question": "Who am I?", "answer": "Enquire."}]
    assert retriever.retrieval_query("I get a headache", h, 3) == "Who am I? I get a headache"   # "Hi" carries no topic


def test_claude_layout_four_passages_or_three_and_the_ledger(monkeypatch):
    import retriever
    from retriever import RetrievedChunkV2 as C
    monkeypatch.setattr(retriever.cfg, "llm_provider", "claude")
    mk = lambda i: C(chunk_id=f"c{i}", text=f"T{i}", collection="c", source_file="f")
    bh = C(chunk_id="bh", text="B", collection="c", source_file="f")
    final = retriever.select_final([mk(i) for i in range(6)], bh, None, 1)
    assert [c.chunk_id for c in final] == ["bh", "c0", "c1", "c2"]                  # Bhagavan slot + 3
    led = C(chunk_id="ledger", text="Q: a\nA: b", collection="ledger", source_file="h", is_ledger=True)
    final = retriever.select_final([mk(i) for i in range(6)], None, led, 2)
    assert [c.chunk_id for c in final] == ["c0", "c1", "c2", "ledger"]
    assert [c.multi_turn_flag for c in final] == [False, False, False, True]      # Retrievals rank-3 rule holds
    monkeypatch.setattr(retriever.cfg, "llm_provider", "hf")
    assert [c.chunk_id for c in retriever.select_final([mk(i) for i in range(6)], bh, None, 1)] == ["bh", "c0", "c1"]


def test_claude_prompt_keeps_attribution_and_the_conversation():
    import prompt_builder
    chunks = [{"chunk": "Atma Bodha (Knowledge of the Self) verse 1 says -\nThis is the light.", "collection": "compositions"},
              {"chunk": "Q: Who was Muruganar?\nA: A poet devotee.", "collection": "ledger"}]
    p = prompt_builder.build_claude_prompt(chunks, [], "What else did he write?", turn=2)
    assert "by Sri Adi Sankaracharya; translated into Tamil verse by Sri Ramana Maharshi" in p["user"]
    assert "<earlier_in_this_conversation>\nQ: Who was Muruganar?" in p["user"]
    assert p["user"].count("<passage ") == 1                                        # the ledger is not a passage
    assert "<earlier_in_this_conversation>" not in prompt_builder.build_claude_prompt(chunks[:1], [], "q")["user"]


def test_claude_llm_returns_text_and_tokens_and_maps_errors(monkeypatch):
    import anthropic, llm
    from types import SimpleNamespace as NS
    sent = {}

    def create(**kw):
        sent.update(kw)
        if sent.get("fail"):
            raise anthropic.APIConnectionError.__new__(anthropic.APIConnectionError)
        return NS(stop_reason=sent.get("stop", "end_turn"), _request_id="req_1",
                  content=[NS(type="thinking", thinking=""), NS(type="text", text=" The Self alone is. ")],
                  usage=NS(input_tokens=1200, output_tokens=210))
    lm = object.__new__(llm.ClaudeLLM)
    lm._anthropic, lm.client = anthropic, NS(messages=NS(create=create))
    text, usage = lm.generate({"system": "S", "user": "U"})
    assert text == "The Self alone is." and (usage["tokens_in"], usage["tokens_out"]) == (1200, 210)
    assert sent["system"] == "S" and sent["messages"] == [{"role": "user", "content": "U"}]
    assert sent["model"] == llm.cfg.claude_model and sent["output_config"] == {"effort": llm.cfg.claude_effort}
    sent["stop"] = "refusal"
    assert lm.generate({"system": "S", "user": "U"})[0] == llm.cfg.fallback_response_text
    sent["fail"] = True
    with pytest.raises(llm.ModelLoadingError):
        lm.generate({"system": "S", "user": "U"})


def test_claude_takes_facts_and_quotes_only_from_the_passages():
    import prompt_builder
    sp = prompt_builder.CLAUDE_SYSTEM_PROMPT
    assert "only source of facts" in sp and "even when you are sure it is right" in sp
    assert "Quote only by copying" in sp and "Never quote from memory" in sp
    assert "Do not take dates, places, events or authorship from them" in sp      # key terms explain, don't inform
    assert "not a source of new facts" in sp                                       # earlier answers


def test_claude_follows_the_source_authority_order():
    import prompt_builder
    sp = prompt_builder.CLAUDE_SYSTEM_PROMPT
    assert "Bhagavan himself is the primary source" in sp
    assert sp.index("Bhagavan himself is the primary source") < sp.index("Next come Muruganar and Arthur Osborne")
    assert "never let it override Bhagavan's own words" in sp


def test_claude_layout_pins_then_bhagavan_slot(monkeypatch):
    import retriever
    from retriever import RetrievedChunkV2 as C
    monkeypatch.setattr(retriever.cfg, "llm_provider", "claude")
    mk = lambda i: C(chunk_id=i, text=i, collection="c", source_file="f")
    bh = mk("bh")
    final = retriever.select_final([mk("p1"), mk("a"), mk("b"), mk("c")], bh, None, 1, lead=1)
    assert [c.chunk_id for c in final] == ["p1", "bh", "a", "b"]           # 1 of 4 is always his words
    led = C(chunk_id="ledger", text="Q/A", collection="ledger", source_file="h", is_ledger=True)
    final = retriever.select_final([mk("a"), mk("b"), mk("c")], mk("bh"), led, 2)
    assert [c.chunk_id for c in final] == ["bh", "a", "b", "ledger"]       # 1 of 3 on a follow-up


def test_factual_questions_let_a_weak_bhagavan_slot_yield(monkeypatch):
    import retriever, chunk_retriever, citation_retriever, reranker
    from chunk_retriever import ChunkHit

    def hit(uid, text):
        return ChunkHit(uid=f"RAG_bio.jsonl::{uid}", text=text, source_file="RAG_bio.jsonl", collection_tag="bio",
                        corpus="anchor_biased", bhagavan=uid == "bh")

    def run(q, bh_score):
        monkeypatch.setattr(citation_retriever, "retrieve_citations", lambda q, *a: [])
        monkeypatch.setattr(chunk_retriever, "retrieve_chunks", lambda q, *a: ([hit("a", "A"), hit("b", "B"), hit("c", "C")], [], hit("bh", "BH")))
        monkeypatch.setattr(reranker, "score_pairs", lambda q, texts: [{"A": 0.95, "B": 0.93, "C": 0.91, "BH": bh_score}[t] for t in texts])
        final, _ = retriever.retrieve_v2(q, [0.0], 1)
        return [c.chunk_id.split("::")[1] for c in final]

    assert run("When was he born?", 0.40) == ["a", "b", "c"]               # factual: weaker than what it displaces
    assert run("When was he born?", 0.92) == ["bh", "a", "b"]              # factual: his words rank well enough
    assert run("How do I still the mind?", 0.40) == ["bh", "a", "b"]       # teaching: always one slot


def test_no_two_passages_repeat_each_other(monkeypatch):
    import retriever
    from retriever import RetrievedChunkV2 as C
    monkeypatch.setattr(retriever.cfg, "llm_provider", "claude")
    story = "When the mother lay dying Bhagavan sat by her side with one hand on her heart and the other on her head"
    a = C(chunk_id="bio::1", text=story + ".", collection="bio", source_file="f")
    b = C(chunk_id="leela::7", text="As told in Ramana Leela: " + story + ", for hours.", collection="bio", source_file="g")
    texts = {"c": "Self-enquiry turns the mind inward to its source.", "d": "Arunachala is Siva Himself, the Hill of fire.",
             "e": "Muruganar compiled Guru Vachaka Kovai from his sayings."}
    c, d, e = (C(chunk_id=x, text=texts[x], collection="c", source_file="f") for x in "cde")
    final = retriever.select_final([a, b, c, d, e], None, None, 1)
    assert [x.chunk_id for x in final] == ["bio::1", "c", "d", "e"]        # the retold story is skipped, the next fills in
    bh = C(chunk_id="bh", text=story + " (his words)", collection="bio", source_file="h")
    assert [x.chunk_id for x in retriever.select_final([c, a, d, e], bh, None, 1)] == ["bh", "c", "d", "e"]
    assert retriever.near_duplicate(story, story.upper()) and not retriever.near_duplicate(story, "Who am I? Enquire.")


def test_book_bonus_by_question_type():
    import retriever
    talk, leela = "Talks with Sri Ramana Maharshi, Talk 22 (recorded by ...)", "Sri Ramana Leela, Childhood (by Krishna Bhikshu)"
    assert retriever.book_bonus(talk, factual=False) > 0 and retriever.book_bonus(talk, factual=True) == 0
    assert retriever.book_bonus(leela, factual=True) > 0 and retriever.book_bonus(leela, factual=False) == 0
    assert retriever.book_bonus("The Mountain Path (editorial)", factual=False) == 0


def test_book_slot_brings_a_boosted_book_into_the_final_passages(monkeypatch):
    import retriever, chunk_retriever, citation_retriever, reranker
    from chunk_retriever import ChunkHit
    monkeypatch.setattr(retriever.cfg, "llm_provider", "claude")
    heads = {"e1": "The Mountain Path (editorial)", "e2": "The Mountain Path (editorial)", "e3": "Mountain Path",
             "e4": "Mountain Path", "t22": "Talks with Sri Ramana Maharshi, Talk 22", "dbd": "Day by Day with Bhagavan, 1-1-46"}
    hit = lambda u: ChunkHit(uid=f"RAG_gold.jsonl::{u}", text=f"text of {u} " * 5, source_file="RAG_gold.jsonl",
                             collection_tag="gold", corpus="anchor_biased", bhagavan=False, header=heads[u])
    monkeypatch.setattr(citation_retriever, "retrieve_citations", lambda q, *a: [])
    monkeypatch.setattr(chunk_retriever, "retrieve_chunks", lambda q, *a: ([hit(u) for u in heads], [], None))
    scores = {"e1": 0.9, "e2": 0.89, "e3": 0.88, "e4": 0.87, "t22": 0.52, "dbd": 0.3}
    monkeypatch.setattr(reranker, "score_pairs", lambda q, texts: [scores[t.split()[-1]] for t in texts])
    final, _ = retriever.retrieve_v2("Should a seeker be vegetarian?", [0.0], 1)
    ids = [c.chunk_id.split("::")[1] for c in final]
    assert ids == ["t22", "e1", "e2", "e3"] and final[0].rerank_score == 0.52   # score stays the cross-encoder's
    scores["t22"] = 0.4                                                          # below the floor: no slot
    final, _ = retriever.retrieve_v2("Should a seeker be vegetarian?", [0.0], 1)
    assert [c.chunk_id.split("::")[1] for c in final] == ["e1", "e2", "e3", "e4"]


def test_keyword_spelling_variants():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("bk", os.path.join(os.path.dirname(__file__), "..", "scripts", "build_keywords.py"))
    bk = importlib.util.module_from_spec(spec); spec.loader.exec_module(bk)
    assert "manonasha" in bk.variants("manonasa") and "atmavichara" in bk.variants("atma vichara")
    assert "vishnu" in {*bk.variants("visnu")} and "isvara" in bk.variants("ishvara")
    import keywords
    keywords.load()
    assert keywords.extract("What is manonasha?") == ["manonasa"] and keywords.extract("mano-nasa") == ["manonasa"]
    assert "diet" in keywords.extract("Should I be vegetarian?") and "sadhaka" in keywords.extract("a seeker")


def test_each_sub_request_gets_its_best_passage(monkeypatch):
    import retriever, chunk_retriever, citation_retriever, reranker
    from chunk_retriever import ChunkHit
    monkeypatch.setattr(retriever.cfg, "llm_provider", "claude")
    hit = lambda u: ChunkHit(uid=f"RAG_gold.jsonl::{u}", text=f"text of {u} " * 5, source_file="RAG_gold.jsonl",
                             collection_tag="gold", corpus="anchor_biased", bhagavan=False, header="")
    # the whole question finds four passages about who she was; only the second request finds what she wrote
    by_query = lambda q, *a: ([hit(u) for u in (["w1", "b1"] if "write" in q and "and" not in q else
                                                   ["b1", "b2", "b3", "b4", "b5", "w1"])], [], None)
    monkeypatch.setattr(citation_retriever, "retrieve_citations", lambda q, *a: [])
    monkeypatch.setattr(chunk_retriever, "retrieve_chunks", by_query)
    scores = {"b1": 0.95, "b2": 0.94, "b3": 0.93, "b4": 0.92, "b5": 0.91, "w1": 0.9}
    # against the whole question her writing ranks below four passages on who she was; against its own request, first
    writes = lambda q, u: 0.97 if u == "w1" and "write" in q and "and" not in q else scores[u]
    monkeypatch.setattr(reranker, "score_pairs", lambda q, texts: [writes(q, t.split()[-1]) for t in texts])
    ids = [c.chunk_id.split("::")[1] for c in retriever.retrieve_v2("Who was Kanakammal, and what did she write?", [0.0], 1)[0]]
    assert "w1" in ids and "b1" in ids and len(ids) == 4
    ids = [c.chunk_id.split("::")[1] for c in retriever.retrieve_v2("Who was Kanakammal?", [0.0], 1)[0]]
    assert ids == ["b1", "b2", "b3", "b4"]


def test_gazetteer_vedanta_spellings_and_life_events():
    import expansion, keywords
    keywords.load()
    assert "manonasa" in expansion.expand("What is manonasha?")
    assert "search" in expansion.expand("What did Bhagavan's farewell note say?").lower()
    assert "farewell note" in keywords.extract("What did Bhagavan's farewell note say?")
    assert "leaving home" in keywords.extract("pretending to attend a special class on electricity")
    assert "sheeker" not in expansion.expand("a sadhaka")   # no generated spellings of English words
