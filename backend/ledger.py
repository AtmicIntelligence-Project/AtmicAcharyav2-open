"""
ledger.py — builds the single "ledger" pseudo-chunk that stands in for
conversation history on turns 2-5, per the new retrieval design.

Format mirrors the SFT-trained convention already used by
prompt_builder.py's history injection ([Previous Turn | Q: ...]), but
condensed into ONE chunk carrying all available prior turns instead of
up to two separate chunks — the new pipeline reserves exactly 1 of 3
context slots for history (2 real reranked chunks + 1 ledger).
"""

from __future__ import annotations

from typing import Optional

from config import cfg


def build_ledger_text(history: Optional[list[dict]], turn: int, ellipsis: bool = False) -> Optional[str]:
    """
    Returns the ledger chunk text, or None if there's no history to build
    one from (turn 1, or no answered prior turns).
    ellipsis=True marks clipped text with "..." — display only: the model
    prompt must stay byte-identical to DPO training (no "...").
    """
    if not history or turn < 2:
        return None

    recent = [h for h in history[-cfg.ledger_max_turns:] if h.get("answer", "").strip()]
    if not recent:
        return None

    def _clip(s: str, n: int) -> str:
        return s[:n] + ("..." if ellipsis and len(s) > n else "")

    lines = []
    for h in recent:
        q = _clip(h.get("question", "").strip(), 80)
        a = _clip(h.get("answer", "").strip(), cfg.ledger_answer_max_chars)
        lines.append(f"Q: {q}\nA: {a}")

    return "\n\n".join(lines)
