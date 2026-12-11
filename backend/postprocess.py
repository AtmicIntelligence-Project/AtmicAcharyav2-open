"""
postprocess.py — Lightweight Post-Generation Processing
========================================================

Three stages, nothing more:

  Stage 1 — Token sanitization    Strip model control tokens, prompt
                                   bleed-through, and bracket placeholders.

  Stage 2 — Markdown formatting   Enforce ChatGPT-style markdown: clean
                                   headers, bullets, bold, spacing.

  Stage 3 — Response shaping      Guarantee a clean sentence ending and
                                   a minimum length floor.

Public API (unchanged):
    process_response(raw_text) -> (text: str, coherent: bool)

Changes:
  N1:  _SENT_END regex: removed \b from inside lookbehind.
       (?<!\b[A-Z]) is a variable-length lookbehind — \b is zero-width,
       making it formally invalid in strict regex engines. Python's `re`
       silently accepted it but treated \b as zero-width (no effect),
       reducing it to (?<![A-Z]). Rewritten explicitly as (?<![A-Z]) so
       intent is unambiguous and behaviour is documented.
  N10: _MIN_WORDS now reads cfg.coherence_min_words (10). The old hard-coded
       25 discarded correct one-line answers to factual questions.
  N11: Dead `cfg` parameter removed from process_response(). It was
       accepted for backward-compatibility but immediately overwritten and
       never used. Callers passed nothing; signature now reflects reality.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import List

from config import cfg

logger = logging.getLogger("postprocess")


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

# ── Model control / stop tokens ───────────────────────────────────────────────
_STOP_TOKENS: List[str] = [
    # Phi-3
    "<|end|>", "<|endoftext|>", "<|assistant|>", "<|user|>", "<|system|>",
    # Llama-3 / Mistral / Gemma
    "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
    "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>",
    # Prompt bleed-through
    "### Human:", "### Assistant:", "### System:", "<s>", "</s>",
]

# ── Prompt artifact patterns ──────────────────────────────────────────────────
_BRACKET_PLACEHOLDERS = re.compile(
    r'\[(?:Source Chunks?|Retrieved Context|Context|Chunks?|Sources?|'
    r'RAG Context|Glossary|Retrieved|Passages?)\]',
    re.I,
)
_PROMPT_HEADER = re.compile(
    r'^\s*#{1,6}\s*(?:RETRIEVED\s+CONTEXT|SOURCES|QUESTION|YOUR\s+RESPONSE)\b'
    r'|\[\s*(?:Chunk\s*\d|Previous\s+Turn)[^\]]*\]|\(\s*Emotion\s+type\s+detected\b',
    re.I | re.M,
)
_PROMPT_ECHO_HEAD = re.compile(
    r'\A\s*(?:#{1,6}\s*YOUR\s+RESPONSE\b[^\n]*\n)?\s*(?:\(\s*Emotion\s+type\s+detected[^)\n]*\)\s*)?',
    re.I,
)
_PAREN_SLOT_ECHO =re.compile(r"\(\s*['\"`][\w\s]{1,40}['\"`]\s*\)")
# Whole filler sentences only: anchored at a sentence start, so "...a response based on the retrieved context
# as it ..." is never cut mid-sentence (it left "I cannot provide a response based on" as the answer).
_SENTENCE_START = r'(?:^|(?<=[.!?]\s))'
_FILLER_SENTENCE = re.compile(
    _SENTENCE_START +
    r'[ \t]*(?:Here lies wisdom distilled[^.!?\n]*[.!?]'
    r'|Here (?:is|are) (?:the )?(?:wisdom|teachings?|insights?)[^.!?\n]*[.!?]'
    r'|The (?:retrieved|above|following) (?:context|chunks?|passages?)[^.!?\n]*[.!?])[ \t]*',
    re.I | re.M,
)
# "As per the retrieved context, love for the Guru ..." -> "Love for the Guru ...": the lead-in goes, the sentence stays.
_FILLER_LEAD = re.compile(
    _SENTENCE_START + r'(?:As )?(?:per|according to) (?:the )?(?:retrieved|above|provided|given) '
    r'(?:context|chunks?|passages?|texts?)\s*,\s*(\w)',
    re.I | re.M,
)
# Any other mention is prompt jargon a seeker never saw: "no information in the provided context" -> "in the sources".
_CONTEXT_MENTION = re.compile(r'\b(?:the )?(?:retrieved|provided|above|given) (?:context|chunks?|passages?)\b', re.I)

# Garbled teacher-name corrections
_NAME_CORRECTIONS: List[tuple] = [
    # "Sri" is added only when no honorific precedes (else "Shri" / "**Sri**" became "Shri Sri ...")
    (re.compile(r'((?:\b(?:Sri|Shri|Śrī|Sree)\.?\**\s+)?)Ramana\s+Ma[a-z]{3,}(?:ji|raji|shiji)?\b', re.I),
     lambda m: f"{m.group(1) or 'Sri '}Ramana Maharshi"),
    (re.compile(r'\bLord\s+Shankaracharya\s*(?:Ji\b)?\s*', re.I),
     'Shankaracharya Ji '),
    (re.compile(r'\bShankara(?:charya|acharya)\s*(?:Ji\b)?\s*', re.I),
     'Shankaracharya Ji '),
]

# Repeated "Sri" the model wrote itself ("Sri Sri Ramana Maharshi"): collapse to one.
_MULTI_SRI = re.compile(r'\b(?:Sri\s+){2,}Ramana\s+Maharshi\b', re.I)

# ── Markdown ──────────────────────────────────────────────────────────────────
_EXCESS_STARS     = re.compile(r'\*{3,}')
_STRAY_STAR_PAREN = re.compile(r'\(\*([^)]+)\*\)')
_MULTI_BLANK      = re.compile(r'\n{3,}')

# ── Sentence boundary ─────────────────────────────────────────────────────────
# N1 fix: (?<!\b[A-Z]) rewritten as (?<![A-Z]).
# The \b inside a lookbehind is zero-width, making it a variable-length
# lookbehind (formally invalid). Python's re accepted it silently but
# \b had no effect — the behaviour was already (?<![A-Z]).
# This rewrite makes the intent explicit with no change in behaviour.
_SENT_END = re.compile(r'(?<![A-Z])(?<!\.\.)([.!?])(?=\s|$)')

# Dangling trailing punctuation after artifact removal
_DANGLING_TRAIL = re.compile(r'([.!?])\s*[.]\s*$')

# ── Sanskrit / domain terms (italicise on first use) ─────────────────────────
_SANSKRIT_TERMS = re.compile(
    r'\b((?:mok|vich|brah|atm|jnan|bhak|ahank|vasana|prarabdha|samskara'
    r'|satsang|ishvar|jivatm|paramatm|sphurana|hridayam|ajata|ajnana'
    r'|mahanirvana|mukt|jivatman|turiya|chidakasha|sat-chit-ananda'
    r'|satchidananda|chinmaya|chinmayam|ananda|chit|tatvam|tattvam)[a-z]*)\b',
    re.I,
)

# ── Word floor ────────────────────────────────────────────────────────────────
# N10 fix: raised from 15 → 25.
# 15 words is too low for this domain — a 15-word answer like
# "The Self is pure awareness. Turn inward." passes the floor but
# provides no meaningful teaching. 25 ensures a minimum explanation.
_MIN_WORDS = cfg.coherence_min_words
_MIN_WORDS_FACTUAL = cfg.coherence_min_words_factual   # "Who wrote Guru Ramana?" -> "S.S. Cohen wrote it." is complete
_FALLBACK  = (
    "I wasn't able to form a clear response to your question at this time. "
    "Please try rephrasing, or ask a related question."
)

# ── Orphaned list / bullet / header detection ─────────────────────────────────
_ORPHAN_LABEL        = re.compile(r'^\s*(?:\w+\s+)?(?:\d+|[A-Za-z])[.)]\s*$')
_ORPHAN_BARE_BULLET  = re.compile(r'^\s*[-•*]\s*$')
_ORPHAN_NUMBERED     = re.compile(r'^\s*(?:\w+\s+)?(?:\d+|[A-Za-z])[.)]\s+\S')
_ORPHAN_BULLET       = re.compile(r'^\s*[-•*]\s+\S')
_ORPHAN_BOLD         = re.compile(r'^\s*\*{1,2}\w')
_ORPHAN_HEADER       = re.compile(r'^\s*#{1,6}\s+\S')


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1 — Token & artifact sanitization
# ═══════════════════════════════════════════════════════════════════════════════

def _strip_stop_tokens(text: str) -> str:
    """
    Strip prompt artifacts: bracket placeholders, parenthesised slot echoes,
    filler sentences, and garbled teacher names.

    [BUG B2 FIX] Stop-token truncation (1a) removed. the model server decoded with
    skip_special_tokens=True, so all Phi-3 control tokens are already stripped
    before this function is reached.
    """
    # 1a. Run-on turn: the model sometimes keeps going past its answer and invents a new
    #     "## QUESTION / ## YOUR RESPONSE" exchange. Drop a leading echo, cut at the next header.
    text = _PROMPT_ECHO_HEAD.sub('', text)
    text = _PROMPT_HEADER.split(text, 1)[0]
    # 1b. Bracket placeholders
    text = _BRACKET_PLACEHOLDERS.sub('core texts', text)
    # 1c. Parenthesised slot echoes
    text = _PAREN_SLOT_ECHO.sub('', text)
    # 1d. Hallucinated filler sentences, lead-ins, and other prompt-context jargon
    text = _FILLER_SENTENCE.sub('', text)
    text = _FILLER_LEAD.sub(lambda m: m.group(1).upper(), text)
    text = _CONTEXT_MENTION.sub('the sources', text)
    # 1e. Name corrections
    for pattern, replacement in _NAME_CORRECTIONS:
        text = pattern.sub(replacement, text)
    # 1e2. Collapse any repeated "Sri" prefix left over from 1e
    text = _MULTI_SRI.sub('Sri Ramana Maharshi', text)
    # 1f. Cleanup
    text = re.sub(r'  +', ' ', text)
    text = _DANGLING_TRAIL.sub(r'\1', text)
    # 1g. BOM / zero-width chars + NFC normalisation
    text = text.lstrip('\ufeff\u200b\u200c\u200d\u2060')
    text = unicodedata.normalize("NFC", text)
    return text.strip()


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2 — ChatGPT-style markdown formatting
# ═══════════════════════════════════════════════════════════════════════════════

def _normalise_headers(text: str) -> str:
    """Demote H1 → H2 (chat responses never use H1). Ensure blank lines around headers."""
    lines  = text.split('\n')
    has_h1 = any(re.match(r'^#(?!#)\s', l) for l in lines)
    result = []
    for line in lines:
        m = re.match(r'^(#{1,6})\s+(.*)', line)
        if m:
            hashes, content = m.group(1), m.group(2)
            if has_h1:
                hashes = ('#' + hashes)[:6]
            if result and result[-1].strip():
                result.append('')
            result.append(f"{hashes} {content}")
            result.append('')
        else:
            result.append(line)
    return '\n'.join(result)


def _normalise_bullets(text: str) -> str:
    """Standardise bullet markers to '-'. Ensure blank line before first bullet in a run."""
    lines  = text.split('\n')
    result = []
    for line in lines:
        normed = re.sub(r'^(\s*)([*+])\s+', r'\1- ', line)
        if (re.match(r'^\s*-\s', normed)
                and result
                and result[-1].strip()
                and not re.match(r'^\s*[-*+]\s', result[-1])):
            result.append('')
        result.append(normed)
    return '\n'.join(result)


def _fix_inline_formatting(text: str) -> str:
    """Fix *** → **, (*text*) → (text), and unbalanced ** on a line."""
    text = _EXCESS_STARS.sub('**', text)
    text = _STRAY_STAR_PAREN.sub(r'(\1)', text)

    def _fix_bold_line(line: str) -> str:
        if line.count('**') % 2 != 0:
            line = line.replace('**', '', 1)
        return line

    return '\n'.join(_fix_bold_line(l) for l in text.split('\n'))


def _clean_whitespace(text: str) -> str:
    """Collapse 3+ blank lines → 2, strip trailing spaces, normalise line endings."""
    text = re.sub(r' +$', '', text, flags=re.M)
    text = _MULTI_BLANK.sub('\n\n', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text.strip()


def _format_markdown(text: str) -> str:
    """Run all markdown formatting passes in order."""
    text = _normalise_headers(text)
    text = _normalise_bullets(text)
    text = _fix_inline_formatting(text)
    # [BUG B FIX] _italicise_sanskrit() removed — it wrapped domain terms like
    # "Self", "vichara", "vasana" in *italics* which the model was never trained on.
    text = _clean_whitespace(text)
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 3 — Response shaping
# ═══════════════════════════════════════════════════════════════════════════════

def _truncate_to_sentence(text: str) -> str:
    """Return the longest prefix of `text` ending at a clean sentence boundary."""
    matches = list(_SENT_END.finditer(text))
    if not matches:
        return text.strip()
    for m in reversed(matches):
        pos  = m.start()
        char = text[pos]
        if char == '.' and pos >= 1:
            prev = text[pos - 1]
            if prev.isupper() and (pos < 2 or text[pos - 2] == ' '):
                continue   # abbreviation e.g. "U.S."
            if prev == '.':
                continue   # ellipsis
        return text[:pos + 1].strip()
    return text.strip()


def truncate_at_sentence(text: str, max_chars: int = 0) -> str:
    """
    Public utility re-exported for pipeline.py.
    Truncate `text` to `max_chars` at the last clean sentence boundary.
    """
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars]
    return _truncate_to_sentence(text)


def _strip_orphan_tail(text: str) -> str:
    """
    Remove an orphaned list item, bullet, or markdown header from the end
    of the text — i.e. something the model started but did not complete.
    """
    lines = text.rstrip().split('\n')
    while lines:
        last = lines[-1].rstrip()
        if not last:
            lines.pop()
            continue

        is_orphan = False

        if _ORPHAN_LABEL.match(last) or _ORPHAN_BARE_BULLET.match(last):
            is_orphan = True
        elif _ORPHAN_NUMBERED.match(last) or _ORPHAN_BULLET.match(last):
            is_orphan = last[-1] not in '.!?'
        elif _ORPHAN_BOLD.match(last) or _ORPHAN_HEADER.match(last):
            is_orphan = last[-1] not in '.!?'

        if is_orphan:
            logger.debug("Stripping orphan tail line: %r", last)
            lines.pop()
        else:
            break

    return '\n'.join(lines).strip()


def _shape_response(text: str, min_words: int = _MIN_WORDS) -> str:
    """
    Guarantee a clean sentence ending. Apply word-count floor with graceful fallback.

    Order: strip orphan tail → truncate to sentence boundary → word floor.
    """
    text = text.strip()
    text = _strip_orphan_tail(text)

    if text and text[-1] not in '.!?':
        text = _truncate_to_sentence(text)

    if len(text.split()) < min_words:
        logger.warning("Response below word floor (%d words); using fallback.", len(text.split()))
        return _FALLBACK
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# Public entry point
# ═══════════════════════════════════════════════════════════════════════════════

# "Who wrote X?" / "When did ...?" asks for a fact, yet the model still appends an Action Plan (reviewers:
# Vichara Sangraham, Cow Lakshmi); cut it unless the seeker asks about themselves ("what should I ...").
_FACTUAL_Q = re.compile(r"\s*(who|whose|whom|when|where|which|how (many|old|long)|what (year|date|time|day|month|name|happened|was published))\b", re.I)
_PERSONAL = re.compile(r"\b(i|me|my|we|us|our)\b", re.I)
_TEACHING = re.compile(r"\b(teach|teaches|taught|say|said|advise|advice|attitude|view|better|best|should)\b", re.I)


def is_factual(question: str) -> bool:
    """A question after a fact (who wrote X, when did Y happen), not teaching or guidance for the seeker.
    Factual answers skip the Action Plan; retrieval skips source authority and teaching topics."""
    return bool(_FACTUAL_Q.match(question)) and not _PERSONAL.search(question) and not _TEACHING.search(question)
_ACTION_PLAN = re.compile(r"\n+[#*\s]*action plan[*:\s]*\n.*?(?=\n#|\Z)", re.I | re.S)


def _drop_action_plan(text: str, question: str) -> str:
    if is_factual(question):
        return _ACTION_PLAN.sub("", text).rstrip()
    return text


def process_response(raw_text: str, question: str = "") -> tuple[str, bool]:
    """
    Run three post-generation stages on `raw_text`.

    N11 fix: `cfg` parameter removed. It was accepted for backward-
    compatibility but immediately overwritten with the module default and
    never used. Callers passed nothing; signature now reflects reality.

    Parameters
    ----------
    raw_text : str
        Raw LLM output, may contain stop tokens or prompt artifacts.
    question : str
        The seeker's question; a factual one loses its Action Plan.

    Returns
    -------
    text : str
        Cleaned, formatted response ending at a sentence boundary.
    coherent : bool
        True unless the response fell back to the fallback string.
    """
    # Stage 1 — token & artifact sanitization
    text = _strip_stop_tokens(raw_text).replace("`", "")   # names are `marked` in the prompt; never show code spans
    text = _drop_action_plan(text, question)

    # Stage 2 — ChatGPT-style markdown formatting
    text = _format_markdown(text)

    # Stage 3 — clean ending + word floor (lower for a factual question: one short sentence can answer it)
    text = _shape_response(text, _MIN_WORDS_FACTUAL if is_factual(question) else _MIN_WORDS)

    coherent = text != _FALLBACK
    logger.info("Postprocess done | words=%d | coherent=%s", len(text.split()), coherent)

    return text, coherent


# ═══════════════════════════════════════════════════════════════════════════════
# Final response shaping — quotes, explanation header, reliability
# ═══════════════════════════════════════════════════════════════════════════════
# Citations are Layer-1 hits (citation_retriever.CitationHit), duck-typed via
# getattr so postprocess.py stays decoupled from the retrieval layer.

QUOTE_LABEL = "Quotes From Bhagavan/Muruganar:"
EXPLANATION_HEADER = "Explanation:"

def reliability_band(score: float) -> str:
    """Mean AtmicReRanker score -> label: >0.85 Very High; 0.68-0.85 High; 0.50-0.68 Medium; <0.50 Low.

    Odds-calibrated against expert review (batch/Statistical_testing_25thOct_2026 plus
    batch_out_dr_anand.jsonl: 261 answers whose retrieved context a reviewer judged
    correct or wrong). The score predicts retrieval quality and nothing else — against
    "did the model answer well" it has no trend at all, so the badge must not be read
    as an answer-quality rating.

    Fitting logit P(context wrong) = 2.64 - 8.31 x score (odds halve every 0.083 of
    score) puts round risk levels at:

        1 in  5  -> 0.511     Medium floor, rounded to 0.50 so that the lowest score a
                              reviewer explicitly called "medium confidence" (0.5013) lands there
        1 in 20  -> 0.678     High floor
        1 in 80  -> 0.845     Very High floor

    Observed odds of wrong context per band, worst to best: Low 1 in 2 (6 of 16),
    Medium 1 in 10 (7 of 79), High 1 in 69 (1 of 70), Very High 1 in 95 (1 of 96) —
    monotonic, each band roughly 3-5x safer than the one below.

    Two known limits. Low is the imprecise band: its 1-in-2 rests on 6 cases
    (bootstrap 90% CI 1 in 0.8 to 1 in 4.3), so the direction is sound and the
    figure is not; never show a numeric risk to a visitor. And only 2 wrong-context
    cases exist above 0.68 in total, so High vs Very High is a presentational
    gradation, not a measured difference. Re-fit when more reviewed batches land.

    The previous cut-offs (0.55 / 0.70 / 0.85) put 31 of 33 "Low" answers on
    retrieval the reviewers judged correct: the label was telling people to distrust
    well-grounded answers.
    """
    if score > 0.85:
        return "Very High"
    if score >= 0.68:
        return "High"
    if score >= 0.50:
        return "Medium"
    return "Low"


def compute_reliability(citations: list, chunks: list) -> tuple[float, str]:
    """
    Mean AtmicReRanker score over every scored chunk actually used: displayed
    Layer-1 quotes plus the non-ledger Layer-2 chunks fed to generation.
    Returns (score rounded to 4 dp, band label); (0.0, "Low") if nothing scored.
    """
    scores = [c.rerank_score for c in citations if getattr(c, "display_flag", False)]
    scores += [c.rerank_score for c in chunks if not getattr(c, "is_ledger", False)]
    score = round(sum(scores) / len(scores), 4) if scores else 0.0
    return score, reliability_band(score)


def _format_citation_source(citation) -> str:
    """Source line for a Layer-1 quote: source_reference, else the bm25_index label."""
    return (
        (getattr(citation, "source_reference", "") or "").strip()
        or (getattr(citation, "label", "") or "").strip()
        or "Unknown Source"
    )


def format_citations(citations: list) -> List[dict]:
    """Displayed Layer-1 quotes (display_flag set by citation_retriever; max 2)."""
    return [
        {"text": getattr(c, "text", ""), "source": _format_citation_source(c)}
        for c in citations if getattr(c, "display_flag", False)
    ]


def build_final_response(
    answer: str, citations: list, reliability: float = 0.0, reliability_label: str = "Low",
) -> dict:
    """
    Structured response parts for the frontend:
      quote_label, quotes [{text, source}], explanation_header, explanation,
      reliability (label), reliability_score (numeric), and `text` — the same
      content as one markdown string (quotes, then header + explanation).
    Quotes are separate paragraphs because the frontend renders via marked().
    """
    quotes = format_citations(citations)
    quote_block = "\n\n".join(f'"{q["text"]}" ({q["source"]})' for q in quotes)
    text = (
        f"{QUOTE_LABEL}\n{quote_block}\n\n"
        f"{EXPLANATION_HEADER} \n{answer}\n\n"
        f"Reliability: {reliability_label} ({reliability:.2f})"
    )
    return {
        "quote_label": QUOTE_LABEL,
        "quotes": quotes,
        "explanation_header": EXPLANATION_HEADER,
        "explanation": answer,
        "reliability": reliability_label,
        "reliability_score": reliability,
        "text": text,
    }
