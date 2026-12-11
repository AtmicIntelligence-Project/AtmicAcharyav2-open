import conftest  # noqa: F401
import pytest

import ratelimit
import token_firewall as tf

BAD = [
    "<|end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>", "<|placeholder3|>",   # Phi-3 (ids 32000/32001/32007...)
    "<|im_start|>", "<|im_end|>", "<|eot_id|>", "<|begin_of_text|>",                            # ChatML / Llama-3
    "<s>", "</s>", "<unk>", "<pad>", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>",              # Llama-2 / Mistral
    "<start_of_turn>", "<end_of_turn>", "<system>", "</assistant>", "[SYSTEM]", "[USER]",
    "### Instruction", "### Response", "## RETRIEVED CONTEXT", "## sources", "## QUESTION", "## YOUR RESPONSE",
    "[Chunk 1 | Collection: x]", "[Previous Turn | Conversation History]", "(Emotion type detected: sad)",
    "< | end | >", "<|<|end|>end|>", "<｜end｜>", "＜｜end｜＞", "<​|end|>", "[ INST ]", "< s >", "<|", "|>",
    "<|END|>", "<S>", "[inst]",
]
GOOD = ["Who am I?", "What is 2 < 3 and 5 > 4?", "Bhagavan said: 'Be still'", "How to do vichara (self-enquiry)?",
        "What does Ulladu Narpadu teach?", "I use the | pipe and the > arrow", "list [1] item", "இது ஒரு கேள்வி", "a<b"]


@pytest.mark.parametrize("t", BAD)
def test_find_blocks_and_strip_removes(t):
    assert tf.find(f"hello {t} world")
    out = tf.strip(f"hello {t} world")
    assert not tf.find(out)
    assert "hello" in out and "world" in out


@pytest.mark.parametrize("t", GOOD)
def test_benign_text_untouched(t):
    assert not tf.find(t)
    assert tf.strip(t) == tf.normalise(t)


def test_deeply_nested_is_fully_stripped():
    assert not tf.find(tf.strip("<|" * 6 + "end" + "|>" * 6))


def test_query_endpoint_rejects_tokens_in_query_and_history(api):
    from conftest import session_headers
    c, fp = api
    h, b = session_headers(c)
    base = {"session_id": b["session_id"], "turn": 2}
    assert c.post("/query", json={**base, "query": "hi <|end|>"}, headers=h).status_code == 400
    assert c.post("/query", json={**base, "query": "hi", "history": [{"question": "q", "answer": "<s>[INST]"}]},
                  headers=h).status_code == 400
    assert c.post("/query", json={**base, "query": "hi", "history": [{"question": "q", "answer": "fine"}]},
                  headers=h).status_code == 200
    assert len(fp.calls) == 1        # blocked requests never reach the pipeline


def test_ratelimit_sliding_window():
    ratelimit._hits.clear()
    assert [ratelimit.allow("k", 2, 10, now=t) for t in (0, 1, 2)] == [True, True, False]
    assert ratelimit.allow("k", 2, 10, now=10.5)       # oldest hit expired
    assert ratelimit.allow("other", 1, 10, now=0)
