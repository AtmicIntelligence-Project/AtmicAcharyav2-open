"""
Firewall for LLM control tokens and prompt-structure markers in user-supplied text
(query and client-sent history). Covers Phi-3 (incl. the special-token ids:
<|endoftext|> 32000, <|assistant|> 32001, <|end|> 32007), ChatML, Llama-2/3, Gemma,
Mistral-style markers, and this app's own prompt headers.

Text is NFKC-normalised first (defeats full-width look-alikes such as <｜end｜>),
zero-width/format characters are removed, and matching tolerates inner spaces.
`find()` is used to REJECT a request; `strip()` is defence in depth inside the pipeline.
"""
from __future__ import annotations

import re
import unicodedata

_PATTERNS = [
    r"<\s*\|.{0,40}?\|\s*>",                                    # <|end|> <|im_start|> <|eot_id|> <|placeholderN|> ...
    r"<\s*\|", r"\|\s*>",                                       # any dangling <| or |>
    r"<\s*/?\s*(?:s|bos|eos|unk|pad|sep|cls|mask)\s*>",         # <s> </s> <unk> <pad> ...
    r"\[\s*/?\s*INST\s*\]", r"<<\s*/?\s*SYS\s*>>",              # Llama-2 / Mistral
    r"<\s*/?\s*(?:start_of_turn|end_of_turn)\s*>",              # Gemma
    r"<\s*/?\s*(?:system|user|assistant|human|bot)\s*>",        # tag-style roles
    r"\[\s*/?\s*(?:SYSTEM|USER|ASSISTANT)\s*\]",
    r"#{2,}\s*(?:Instruction|Response|System|Input|Human|Assistant)\b",
    r"#{2,}\s*(?:RETRIEVED\s+CONTEXT|SOURCES|QUESTION|YOUR\s+RESPONSE)\b",   # this app's prompt headers
    r"\[\s*(?:Chunk\s*\d|Previous\s+Turn)[^\]]*\]",
    r"\(\s*Emotion\s+type\s+detected\b",
]
_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.I | re.S)
_INVISIBLE = re.compile(r"[​-‏⁠-⁤﻿­‪-‮]")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    return "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc")


def find(text: str) -> bool:
    """True if the text contains any control token / prompt marker."""
    return bool(_RE.search(normalise(text)))


def strip(text: str) -> str:
    """Remove markers repeatedly (defeats nesting like <|<|end|>end|>)."""
    text = normalise(text)
    for _ in range(10):
        new = _RE.sub("", text)
        if new == text:
            break
        text = new
    return text
