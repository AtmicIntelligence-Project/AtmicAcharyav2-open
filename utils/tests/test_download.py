"""The in-session download (requirement 4).

With no chat history kept for the visitor, the downloaded file IS the record, so it has to
carry all four parts the screen shows — question, quotes, explanation, confidence score —
plus the source chips, expandable in the HTML. The builders live in
frontend/src/app/services/archive.service.ts; this runs that exact code in node, so a
change that drops a part fails the suite.
"""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

SERVICE = (pathlib.Path(__file__).resolve().parents[2]
           / "frontend/src/app/services/archive.service.ts")
START = "// download: node-checkable span (start)"
END = "// download: node-checkable span (end)"

TURN = {
    "question": "Who am I? <script>alert(1)</script>",
    "answer": "Line one.\nLine two.",
    "quotes": ['"The Self alone is." (Talks, 146)'],
    "confidence": 0.81,
    "reliability": "High",
    "reliabilityScore": 0.78,
    "explanationHeader": "Explanation",
    "quoteLabel": "Quotes from Bhagavan",
    "chunks": [{"text": "A long source passage.", "collection": "layer1",
                "source_file": "talks.jsonl",
                "source_label": "Talks with Sri Ramana Maharshi, Talk 146"}],
}


def _build(tmp_path):
    src = SERVICE.read_text()
    span = src[src.index("\n", src.index(START)) + 1:src.index(END)]
    span = re.sub(r"\(c: Chunk\): string", "(c)", span)
    span = re.sub(r"\(t: Turn\): string", "(t)", span)
    span = re.sub(r"\(turns: Turn\[\], date: Date\): string", "(turns, date)", span)
    span = span.replace("this.", "")
    span = re.sub(r"^  private (\w+)\(", r"function \1(", span, flags=re.M)
    assert ": string" not in span and "private " not in span, "a TS annotation survived the strip"

    script = tmp_path / "dl.cjs"
    script.write_text("""
function escapeHtml(t){ return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;')
  .replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
""" + span + f"""
const turn = {json.dumps(TURN)};
const d = new Date('2026-10-28T10:00:00Z');
console.log(JSON.stringify({{ html: buildHTML([turn], d), txt: buildTXT([turn], d) }}));
""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_html_download_keeps_every_part_and_expands_the_sources(tmp_path):
    html = _build(tmp_path)["html"]
    for part in ("Quotes from Bhagavan", "The Self alone is",      # quotes
                 "Explanation", "Line one.", "Line two.",          # explanation
                 "High (0.78)",                                    # confidence score
                 "Talks with Sri Ramana Maharshi, Talk 146",       # source chip label
                 "A long source passage."):                        # the passage itself
        assert part in html, part
    assert "<details" in html, "source chips must expand without JavaScript"
    assert "Who am I?" in html and "<script>alert" not in html, "the question must be escaped"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_text_download_keeps_every_part(tmp_path):
    txt = _build(tmp_path)["txt"]
    for part in ("Question: Who am I?", "Quotes from Bhagavan", "The Self alone is",
                 "Explanation:", "Line one.", "Confidence: High (0.78)",
                 "Sources:", "Talks with Sri Ramana Maharshi, Talk 146",
                 "A long source passage."):
        assert part in txt, part


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_confidence_falls_back_when_the_backend_sent_no_label(tmp_path):
    """Older/fallback answers carry a bare confidence and no reliability label."""
    global TURN
    saved = TURN
    TURN = {**saved, "reliability": None, "reliabilityScore": None, "confidence": 0.42}
    try:
        assert "Confidence: 0.42" in _build(tmp_path)["txt"]
    finally:
        TURN = saved
