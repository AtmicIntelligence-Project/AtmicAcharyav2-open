"""The two ERDs must match the live schema.

docs/architecture.md section 6 and docs/atmicacharya_final_db_erd.html both draw the
database. A diagram that has quietly drifted is worse than no diagram, so this compares
every entity and column against the schema init_db actually creates.

If this fails, either the diagram or the schema is behind — update the one that is wrong,
and docs/privacy.md's field tables with it.
"""
import asyncio
import pathlib
import re
import sqlite3

import pytest

import db

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ["docs/architecture.md", "docs/atmicacharya_final_db_erd.html"]


def _diagram(doc: str) -> str:
    text = (ROOT / doc).read_text()
    if doc.endswith(".html"):
        return re.search(r"mermaid\.render\('erd-svg', `(.*?)`\)", text, re.S).group(1)
    return text[text.index("## 6. Database"):]


def _entities(text: str) -> dict[str, set[str]]:
    """{entity: {column, ...}} from the mermaid `NAME { type col "note" }` blocks."""
    out = {}
    for m in re.finditer(r"^\s*([A-Z_]+) \{\n(.*?)^\s*\}", text, re.S | re.M):
        cols = {p[1] for p in (line.split() for line in m.group(2).splitlines()) if len(p) >= 2}
        out[m.group(1).lower()] = cols
    return out


@pytest.fixture(scope="module")
def schema(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("erd") / "s.db")
    asyncio.run(db.init_db(path))
    with sqlite3.connect(path) as con:
        return {t.lower(): {c[1] for c in con.execute(f"PRAGMA table_info({t})")}
                for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                        "AND name NOT LIKE 'sqlite_%'")}


@pytest.mark.parametrize("doc", DOCS)
def test_erd_matches_the_live_schema(doc, schema):
    ents = _entities(_diagram(doc))
    assert ents, f"{doc}: no entities parsed — did the diagram's shape change?"
    wrong = []
    for name, cols in ents.items():
        if name not in schema:
            wrong.append(f"{name}: drawn but not in the schema")
            continue
        wrong += [f"{name}.{c}: drawn but not in the schema" for c in sorted(cols - schema[name])]
        wrong += [f"{name}.{c}: in the schema but not drawn" for c in sorted(schema[name] - cols)]
    wrong += [f"{n}: in the schema but not drawn at all" for n in sorted(set(schema) - set(ents))]
    assert not wrong, f"{doc} has drifted:\n  " + "\n  ".join(wrong)


@pytest.mark.parametrize("doc", DOCS)
def test_erd_shows_no_account_era_field(doc):
    """The fields that identified a person must be gone from the drawings too."""
    diagram = _diagram(doc)
    # age_group is deliberately NOT here: a coarse band on a row with nothing to attach
    # it to is kept, to see which age groups the app is working for.
    for gone in ("email", "pw_hash", "is_active", "last_login",
                 "consent_version", "login_failures", "password_resets", "saved_chats"):
        assert gone not in diagram, f"{doc} still shows {gone}"


# ── the diagrams must also be valid mermaid ─────────────────────────────
# Mermaid ER: <left><line><right>, left in |o || }o }|, right in o| || o{ |{,
# line in -- (identifying) or .. (non-identifying, used here for a link that is
# cleared when the visit ends). A label with a space or a paren must be quoted.
_LEFT = r"(?:\|o|\|\||\}o|\}\|)"
_RIGHT = r"(?:o\||\|\||o\{|\|\{)"
_REL = re.compile(rf"^\s*[A-Z_]+\s+({_LEFT})(--|\.\.)({_RIGHT})\s+[A-Z_]+\s*:\s*(.+?)\s*$")
_CANDIDATE = re.compile(r"^\s*[A-Z_]+\s+\S+\s+[A-Z_]+\s*:")


@pytest.mark.parametrize("doc", DOCS)
def test_erd_relationships_are_valid_mermaid(doc):
    text = _diagram(doc)
    if doc.endswith(".md"):
        text = text[:text.index("```", text.index("erDiagram"))]
    seen = 0
    for line in text.splitlines():
        if not _CANDIDATE.match(line):
            continue
        m = _REL.match(line)
        assert m, f"{doc}: mermaid cannot parse this relationship:\n  {line.strip()}"
        label = m.group(4)
        if " " in label or "(" in label:
            assert label.startswith('"') and label.endswith('"'), \
                f"{doc}: a label with a space or a paren must be quoted: {label}"
        seen += 1
    assert seen >= 7, f"{doc}: only {seen} relationships parsed — did the diagram shrink?"


def test_readme_architecture_flowchart_labels_are_safely_formed():
    """A paren or apostrophe inside an unquoted mermaid node label breaks the render."""
    readme = (ROOT / "README.md").read_text()
    i = readme.index("flowchart LR")
    flow = readme[i:readme.index("```", i)]
    for m in re.finditer(r"""(?:\[\(|\(\[|\[|\()(?!")([^\[\]()"]*)(?:\)\]|\]\)|\]|\))""", flow):
        assert not re.search(r"""['"()]""", m.group(1)), \
            f"README flowchart label needs quoting: {m.group(1)}"
    for need in ("no accounts", "published.json", "one-click entry"):
        assert need in flow, f"README architecture diagram no longer shows: {need}"
