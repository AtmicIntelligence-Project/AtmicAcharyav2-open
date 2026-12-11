"""
bhagavan_life_signal.py — phrase-based detector for chunks describing
incidents from Bhagavan's life: his behaviour, reactions, or speech.

Phrase inventory sourced from docs/phrases_to_identify_bhagavan_chunks.docx,
which catalogues seven recurring narrative patterns across the source books
(temporal/situational openings, the silent gaze, humour, emotional overflow,
meticulous observation, impersonal self-reference, correction-to-certainty).

Used by retriever.retrieve_v2() to prioritise such chunks for the SLM when
they are also relevant to the query. Pure substring matching on text already
fetched during retrieval — no extra model or embedding calls — so this adds
negligible latency.
"""

from __future__ import annotations

BHAGAVAN_LIFE_PHRASES: frozenset[str] = frozenset({
    # 1. Contextual / chronological anchoring
    "after breakfast one fine morning",
    "early in the morning, immediately after parayana",
    "as i was entering the hall",
    "while bhagavan was still looking",
    "when i was doing pradakshina",

    # 2. The silent gaze / look of grace
    "look of his grace",
    "look of grace",
    "his look of grace",
    "silent gaze",
    "turned his silent gaze",
    "steady looking at the visitor",
    "sitting like a statue",
    "statue-like",
    "unswayed by the happenings around him",

    # 3. Spontaneous humour and childlike laughter
    "hearty laugh",
    "gave a hearty laugh",
    "twinkle in his eyes",
    "with a twinkle in",
    "said laughingly",
    "this monkey must now start dancing",
    "go and press that pillar",
    "massage it to your heart",

    # 4. Emotional overflow / "bone-melting" devotion
    "voice choked",
    "his voice choked",
    "tears gushed out",
    "hairs stood on end",
    "perspired profusely",
    "quietly close the book",
    "lay aside the book",
    "i can't go on any further",
    "i cannot go on any further",

    # 5. Meticulous observation / scrupulous action
    "power of observation is amazing",
    "fair-copying proofs",
    "fair copying proofs",
    "binding books",
    "correcting manuscripts",
    "will pass no slovenly work",
    "tearing off such bits of unwritten paper",
    "saving used pins",

    # 6. Impersonal self-reference / radical equality
    "this fellow",
    "peasants and gentlemen in motor cars",
    "same silence",
    "same hospitality",

    # 7. Correcting for certainty / absolute truth
    "it is certain",
    "grace is made to flow",
    "go the way you came",
    "find out to whom the doubt arises",
})


def is_bhagavan_life_chunk(text: str) -> bool:
    """
    True if the chunk text contains a phrase marking an incident from
    Bhagavan's life — his behaviour, reactions, or speech.
    """
    if not text:
        return False
    lowered = text.lower()
    return any(phrase in lowered for phrase in BHAGAVAN_LIFE_PHRASES)
