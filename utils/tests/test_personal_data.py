"""The browser-side personal-data notice (requirement 3).

The detector has to run in the browser, before anything is sent, so it lives in
frontend/src/app/services/validation.service.ts. This test runs that exact code in
node — no copy of the patterns or the checksums lives here — so a change that breaks
the Aadhaar/Luhn check or widens a pattern fails the suite.
"""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

SERVICE = (pathlib.Path(__file__).resolve().parents[2]
           / "frontend/src/app/services/validation.service.ts")
START = "// personal-data: node-checkable span (start)"
END = "// personal-data: node-checkable span (end)"

# Message -> the kind of detail expected, or None for "must not fire".
CASES = {
    "Who am I?": None,
    "What did Bhagavan say in 1947 about verse 1120?": None,                 # years / verse numbers
    "Talks 601, 602 and 603 — how do they fit together?": None,
    "My phone is 98765 43210, please call": "a phone number",
    "write to me at seeker@example.com": "an email address",
    "my aadhaar is 9999 4105 7058": "an Aadhaar number",
    "aadhaar 2810 2026 1130": None,                                          # 12 digits, bad checksum
    "SSN 123-45-6789": "a Social Security number",
    "SSN 000-45-6789": None,                                                 # never a real SSN
    "my PAN is ABCDE1234F": "a PAN number",
    "card 4111 1111 1111 1111": "a card number",
    "card 4111 1111 1111 1112": None,                                        # fails Luhn
}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_detector_flags_identifiers_and_leaves_scripture_alone(tmp_path):
    src = SERVICE.read_text()
    # from the line AFTER the start marker (its own line ends in prose) to the end marker
    span = src[src.index("\n", src.index(START)) + 1:src.index(END)]
    # The only TS in the span: two annotated parameters, two return types, one const type.
    span = span.replace(": { label: string; re: RegExp }[]", "")
    span = re.sub(r"\(digits: string\): boolean", "(digits)", span)
    span = span.replace("export function detectPersonalData(query: string): string | null",
                        "function detectPersonalData(query)")
    assert ": string" not in span and ": boolean" not in span, "a TS annotation survived the strip"

    script = tmp_path / "check.mjs"
    script.write_text(span + f"""
const cases = {json.dumps(CASES)};
const out = {{}};
for (const [text, _] of Object.entries(cases)) out[text] = detectPersonalData(text);
console.log(JSON.stringify(out));
""")
    got = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True,
                                    check=True).stdout)
    assert got == CASES
