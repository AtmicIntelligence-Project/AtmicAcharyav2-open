"""
Fit retrieved chunks into the prompt's context budget (n_chunks x chunk_max_chars).

DPO saw 3 chunks (single-turn) or 2 chunks + a separate history block
(multi-turn), each <= chunk_max_chars. Instead of chopping an over-long chunk,
when the real chunks together exceed the budget we keep the top-ranked ones and
split the long one into sentence-aligned parts, so the prompt keeps the same
piece count DPO saw (3 single-turn, 2 multi-turn; budget check is slots x limit; DPO's multi-turn chunk pairs max out at 2320 chars). Splits never cut a sentence mid-way (only a single
sentence longer than the limit is hard-cut).
"""
from __future__ import annotations

import dataclasses
import re

from config import cfg

_SENT = re.compile(r'(?<=[.!?])["”’\']?\s+|\n{2,}')


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def split_text(text: str, n: int, limit: int) -> list[str]:
    """Greedy-pack sentences into at most n parts of <= limit chars each.
    Text that does not fit in n parts is dropped from the end."""
    parts: list[str] = []
    cur = ""
    for s in _sentences(text):
        if len(s) > limit:                       # lone over-long sentence: hard cut
            s = s[:limit].rsplit(" ", 1)[0]
        if cur and len(cur) + 1 + len(s) > limit:
            parts.append(cur)
            cur = ""
        cur = f"{cur} {s}".strip()
        if len(parts) == n:
            return parts
    if cur:
        parts.append(cur)
    return parts[:n]


def _piece(chunk, text: str, i: int):
    return dataclasses.replace(chunk, text=text, chunk_id=f"{chunk.chunk_id}#p{i}")


def fit_chunks(chunks: list) -> list:
    """chunks: rank-ordered, ledger (if any) is passed through unchanged at the end.
    Returns the chunk list to render in the prompt."""
    limit = cfg.chunk_max_chars
    real = [c for c in chunks if not getattr(c, "is_ledger", False)]
    ledger = [c for c in chunks if getattr(c, "is_ledger", False)]
    slots = len(real)                             # 3 single-turn, 2 multi-turn
    if slots not in (2, 3) or sum(len(c.text) for c in real) <= slots * limit:   # 3600 single-turn, 2400 multi-turn
        out = [dataclasses.replace(c, text=split_text(c.text, 1, limit)[0] if len(c.text) > limit else c.text)
               for c in real]
        return out + ledger

    if slots == 3:
        top = real[:2]
        long_i = 0 if len(top[0].text) >= len(top[1].text) else 1
        if len(top[long_i].text) <= limit:        # nothing to split: plain per-chunk cut
            return [dataclasses.replace(c, text=split_text(c.text, 1, limit)[0] if len(c.text) > limit else c.text)
                    for c in real] + ledger
        out = []
        for i, c in enumerate(top):
            if i == long_i:
                out += [_piece(c, t, k + 1) for k, t in enumerate(split_text(c.text, 2, limit))]
            else:
                out.append(dataclasses.replace(c, text=split_text(c.text, 1, limit)[0] if len(c.text) > limit else c.text))
        return out + ledger

    c = real[0]                                   # slots == 2 (multi-turn): 2 parts, like DPO's 2 chunks
    if len(c.text) <= limit:
        return [dataclasses.replace(x, text=split_text(x.text, 1, limit)[0] if len(x.text) > limit else x.text)
                for x in real] + ledger
    return [_piece(c, t, k + 1) for k, t in enumerate(split_text(c.text, 2, limit))] + ledger
