import os
import sys

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, B)
sys.path.insert(0, os.path.join(B, "scripts"))
import glossary  # noqa: E402
from build_domain_dictionary import build  # noqa: E402


def test_new_glossary_terms():
    assert any(m["term"] == "japa" for m in glossary.lookup("what is japa?"))
    assert "kali yuga" in glossary._GLOSSARY


def test_domain_dictionary_heuristic():
    texts = ["Then Bhagavan said. Ask Bhagavan about vichara, vichara and vichara. The mind is quiet."] * 3
    got = dict(build(texts, ["mantra"], english={"about", "quiet", "then", "said"}))
    assert "bhagavan" in got and "vichara" in got and "mantra" in got
    assert "quiet" not in got


def test_docx_definitions_override_and_unsafe_terms_skipped():
    assert glossary._GLOSSARY["japa"].startswith("Repetition or incantation")
    assert "ishwara" in glossary._GLOSSARY and "aham-vritti" in glossary._GLOSSARY
    assert "sat" not in glossary._GLOSSARY and "the thought" not in glossary._GLOSSARY
    assert glossary.lookup("he sat quietly") == []
