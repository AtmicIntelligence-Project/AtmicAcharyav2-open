"""
build_keywords.py — the keyword lexicon (backend/data/keywords.json) and every chunk's `keywords` field.

Tiers (keywords.py reads them):
  1 specific     people (devotees, family, saints, animals), deities, events, years (18xx/19xx), and practices /
                 concepts that appear in < RARE of Layer-2 chunks (pranayama, japa, OM, surrender)
  2 works/places Bhagavan's compositions, Ashram buildings, caves and places, temples
  3 general      the core teaching words (GENERAL) and any concept in >= RARE of chunks (self, mind, heart, guru)
  4 other        what the lists above miss, found in the chunks themselves: proper nouns and non-English words
                 (a word of 4+ letters that is not English by /usr/share/dict/words, inflections included, in
                 MIN_CHUNKS .. MAX_SHARE of records: Brunton, sphurana), events (a capitalised phrase ending in an EVENT word:
                 Golden Jubilee), and dates ("1 September 1896" = "16-2-46" style, matched by keywords.dates)
Sources: who's who (data/whos_who.json, by category), compositions (glossary._COMPOSITIONS), gazetteer name groups
(data/gazetteer.json: one keyword per group, so "Marital Garland of Letters" = "Akshara Mana Malai"), names
(utils/scripts/named_entities.txt: deities, sages, devotees, places; one keyword per line), glossary terms
retriever.DOMAIN_KEYWORDS and the Vedanta glossaries in utils/scripts/glossary_terms.txt (Collected Works, Path of
Self-Knowledge). Concept terms also match their sh / s spellings and, for two-word terms, the joined form
("manonasha", "mano-nasa" -> manonasa; "atmavichara" -> atma vichara). A keyword is stored once per chunk under its canonical name.

Each record of backend/data/layer1.jsonl, layer2_biased.jsonl and layer2_blind.jsonl gets "keywords": the distinct
keywords of its text, header and bm25_index label. The originals are kept as <file>.pre_keywords (first run only).

Usage (repo root): python utils/scripts/build_keywords.py
"""
from __future__ import annotations

import collections
import json
import re
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B = os.path.join(ROOT, "backend")
DATA = os.path.join(B, "data")
FILES = ("layer1.jsonl", "layer2_biased.jsonl", "layer2_blind.jsonl")
RARE = 0.03
GENERAL = {"who am i", "self", "mind", "heart", "guru", "ego", "thought", "thoughts"}
EXTRA = {"om", "thought", "thoughts", "satsang", "sat sang", "mouna", "asana", "asanas"}   # not in the glossary
# Everywhere (Bhagavan's names) or ambiguous English ("he sat", "a human being")
SKIP = {"sri ramana maharshi", "ramana maharshi", "ramana", "maharshi", "bhagavan", "sri bhagavan", "sri",
        "sat", "being", "master"}
# English synonyms listed in glossary_terms.txt for the keyword table ("seeker" = sadhaka, the diet line): no generated
# spellings ("seeker" is not "sheeker"), and add_gazetteer_terms.py does not put them in the gazetteer
GLOSSARY_ENGLISH = {"seeker", "seekers", "diet", "vegetarian", "vegetarians", "vegetarianism", "non vegetarian", "meat",
                    "meat eating", "beef", "eggs", "onion", "onions"}
MIN_CHUNKS = 3   # fewer: OCR noise, a hyphenation break ("illumi- nation"), a typo
MAX_SHARE = 0.01   # more: a language, a nationality, a translator's credit ("english", "tamil", "trans") - not specific
# Dated / numbered source books: they scope a pinned reference ("Day by Day ... 24 November 1945" is not the Letter of
# that date) but do not filter the base: every chunk of the book names it in its header, and "Who recorded Talks?"
# wants passages about the book
BOOKS = (("day by day with bhagavan", "day by day"), ("letters from sri ramanasramam", "letters from ramanasramam"),
         ("talks with sri ramana maharshi", "talks with ramana maharshi"))
MONTHS = {"january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december"}
# Source books the composition list lacks (their title words would otherwise each be a keyword): tier 2
WORKS = (("guru vachaka kovai", "garland of guru's sayings"), ("anuvada noonmalai", "anuvada nunmalai"),
         ("sri ramana leela", "ramana leela"), ("hastamalaka stotra",), ("nine stray verses",),
         ("atma vidya kirtanam", "atma vidya", "atma-vidya"), ("for the mother's recovery",),
         ("verses on the celebration of bhagavan's birthday",),
         ("ulladu narpadu anubandham", "reality in forty verses supplement", "forty verses supplement",
          "supplement to forty verses", "supplement to reality in forty verses", "forty verses on reality supplement"))
EVENT = r"(?:Jubilee|Jayanthi|Jayanti|Deepam|Mahapuja|Kumbhabhishekam|Aradhana|Festival|Brahmotsavam|Mahasamadhi|Mahanirvana)"
TIER = {"devotee": 1, "family": 1, "saint": 1, "animal": 1, "deity": 1, "event": 1,
        "building": 2, "place": 2, "temple": 2}


HIS_NAMES = ("sri ramana", "ramana", "maharshi", "ramana maharshi", "sri bhagavan", "sri maharshi")   # folded


def lexicon() -> dict:
    """folded surface form -> [canonical keyword, tier] (concept tiers settled later from chunk frequency: tier 0)."""
    for k, v in (("JWT_SECRET", "unused"), ("HF_API_URL", "http://unused.invalid"), ("HF_API_TOKEN", "unused")):
        os.environ.setdefault(k, v)
    sys.path.insert(0, B)
    import glossary
    import retriever
    from keywords import fold
    lex: dict = {}

    def add(forms, canon, tier, force=False):
        for f in map(fold, forms):
            if f and len(f) > 1 and f not in SKIP and (force or f not in lex):
                lex[f] = [canon, tier]

    for e in json.load(open(os.path.join(DATA, "whos_who.json"), encoding="utf-8"))["entities"]:
        if e["category"] in TIER:
            add([e["name"], *e.get("match", [])], e["name"], TIER[e["category"]], force=True)
    for e in json.load(open(os.path.join(DATA, "whos_who.json"), encoding="utf-8"))["entities"]:   # "Lalita (daughter
        if e["category"] in TIER and "(" in e["name"]:   # of G.V. Subbaramayya)": the books just say "Lalita"
            add([re.sub(r"\s*\([^)]*\)", "", e["name"])], e["name"], TIER[e["category"]])
    for names in (*glossary._COMPOSITIONS, *WORKS, *BOOKS):
        add(names, " ".join(w[:1].upper() + w[1:] for w in names[0].split()), 2, force=True)   # not .title(): "Mother'S"
    works = {lex[fold(n[0])][0] for n in (*glossary._COMPOSITIONS, *WORKS, *BOOKS) if fold(n[0]) in lex}
    books = sorted(lex[fold(n[0])][0] for n in BOOKS)
    gaz = json.load(open(os.path.join(DATA, "gazetteer.json"), encoding="utf-8"))
    for g in gaz["groups"] + gaz.get("events", []):   # an event naming a place / person joins its keyword
        known = next((lex[f] for f in map(fold, g) if f in lex), None)   # a who's who / composition group: its name
        add(g, known[0] if known else g[0], known[1] if known else 0)
    for line in open(os.path.join(ROOT, "utils", "scripts", "named_entities.txt"), encoding="utf-8"):
        g = [f.strip() for f in line.split("|") if f.strip()] if not line.startswith(("#", "@")) else []
        if g:   # deities, sages, devotees, places: keywords only (not gazetteer groups, which also expand BM25 queries)
            known = next((lex[f] for f in map(fold, g) if f in lex), None)
            add(g, known[0] if known else g[0], known[1] if known else 0)
    concepts =set(glossary._GLOSSARY) | set(retriever.DOMAIN_KEYWORDS) | EXTRA
    sanskrit = set()   # the Vedanta glossary's terms: spelled differently even when the dictionary has them ("akasa")
    for line in open(os.path.join(ROOT, "utils", "scripts", "glossary_terms.txt"), encoding="utf-8"):
        forms = [f.strip() for f in line.split("|") if f.strip()] if not line.startswith("#") else []
        if forms:
            add(forms, fold(forms[0]), 0)
            concepts.update(forms)
            sanskrit.update(fold(f) for f in forms if f not in GLOSSARY_ENGLISH)
    add(concepts, None, 0)
    for f, v in lex.items():
        if v[0] is None:
            v[0] = f
    eng = english()
    for f in {fold(c) for c in concepts}:   # spelling variants of a concept term: same keyword, same tier
        # English concept words get none ("absolute" is not "absholute"); the dictionary has "akasa", "karma", "yoga"
        if f in lex and lex[f][1] == 0 and (f in sanskrit or not all(eng(w) for w in f.split())):
            for var in variants(f):
                if var not in lex and var not in SKIP and not all(eng(w) for w in var.split()):
                    lex[var] = lex[f]
    # The books name him differently: Self-Realisation "Bhagavan" / "Ramana", Path of Self-Knowledge "the Maharshi".
    # Every "Bhagavan's ..." keyword ("Bhagavan's brothers", "Bhagavan's younger brother") also matches his other
    # names, before ("Sri Ramana's brothers", "the Maharshi's brother") and after ("the brothers of Ramana Maharshi"),
    # in questions and passages alike. Not "Venkataraman's": his nephew T. N. Venkataraman shares the name.
    for f, v in list(lex.items()):
        if f.startswith("bhagavan s "):
            rest = f[len("bhagavan s "):]
            for name in HIS_NAMES:
                for var in (f"{name} s {rest}", f"{rest} of {name}", f"{rest} of the {name}"):
                    lex.setdefault(var, v)
            lex.setdefault(f"{rest} of bhagavan", v)
    for f in GENERAL:   # their own keyword, never folded into a group ("who am i" is not the composition Nan Yar)
        lex[f] = [f, 3]
    works |= {v[0] for g in json.load(open(os.path.join(DATA, "gazetteer.json"), encoding="utf-8"))["groups"]
              for v in [lex.get(fold(g[0]))] if v and v[0] in works}
    return lex, sorted(works), books


def variants(f: str) -> set:
    """Other spellings of a folded concept term: sh <-> s ("manonasa" / "manonasha"), and a two-word term joined
    ("atma vichara" / "atmavichara"). Forms of 4+ letters only; spellings no text uses simply never match."""
    out = {f.replace("sh", "s"), re.sub(r"s(?!h)", "sh", f)}
    if f.count(" ") == 1:
        out |= {v.replace(" ", "") for v in (f, *out)}
    return {v for v in out if v != f and len(v.replace(" ", "")) >= 4}


def english() -> callable:
    """word -> True if English: in the dictionary's lowercase words (capitalised entries are names), allowing for
    British spellings, inflections and irregular forms ("realised", "worshipped", "favours", "selves", "women")."""
    words = {w.strip() for w in open("/usr/share/dict/words", encoding="utf-8") if w[:1].islower()}
    words |= {"women", "men", "feet", "teeth", "children", "began", "became", "held", "doth", "hath", "thee", "thou",
              "thy", "thine", "replied", "said", "taught", "sought", "brought", "thought", "fought", "caught", "paid",
              "hast", "canst", "wilt", "shalt", "dost", "art", "didn", "doesn", "isn", "wasn", "couldn", "wouldn",
              "shouldn", "aren", "weren", "hasn", "haven", "hadn"}   # "didn" = "didn't" split at the apostrophe
    british = (("isation", "ization"), ("ise", "ize"), ("ised", "ized"), ("ises", "izes"), ("ising", "izing"),
               ("yse", "yze"), ("ising", "icing"), ("our", "or"), ("ours", "ors"), ("tre", "ter"), ("ise", "ice"), ("ised", "iced"))
    endings = (("", ""), ("s", ""), ("es", ""), ("ies", "y"), ("ied", "y"), ("ier", "y"), ("iest", "y"), ("ves", "f"),
               ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("ily", "y"), ("ness", ""),
               ("ment", ""), ("er", ""), ("est", ""), ("ity", ""), ("ism", ""), ("ist", ""), ("ally", "al"),
               ("ful", ""), ("less", ""))

    def base(w: str) -> bool:
        for a, b in endings:
            if w.endswith(a) and len(w) > len(a) + 1:
                stem = w[: len(w) - len(a)] + b
                if stem in words or (a in ("ed", "ing", "er", "est") and stem[-1:] == stem[-2:-1] and stem[:-1] in words):
                    return True   # "worshipped" -> "worship"
        return False

    def eng(w: str) -> bool:
        return base(w) or any(w.endswith(a) and base(w[: len(w) - len(a)] + b) for a, b in british) or \
            any(w.endswith(a + "s") and base(w[: len(w) - len(a) - 1] + b + "s") for a, b in british)
    return eng


def tier4(lex: dict, texts: list[str]) -> dict:
    """Proper nouns, non-English words and events the curated lists miss: folded form -> [canonical, 4]."""
    import re
    from keywords import fold
    eng = english()
    known = {w for f in lex for w in f.split()} | {w for f in SKIP for w in f.split()} | MONTHS
    df_word, df_event, show = collections.Counter(), collections.Counter(), {}
    ev = re.compile(rf"\b((?:[A-Z][a-z]+[ -]){{0,3}}{EVENT})\b")
    for t in texts:
        ws = {fold(w) for w in re.findall(r"[^\W\d_]+", t)}
        df_word.update(w for w in ws if len(w) >= 4 and w.isalpha() and w not in known and not eng(w)
                       and not re.fullmatch(r"[ivxlc]+", w))   # Roman numerals
        for e in {fold(e).removeprefix("the ") for e in ev.findall(t)}:
            if " " not in e:   # a bare "Festival" / "Jubilee" names no event
                continue
            df_event[e] += 1
            show.setdefault(e, e.title())
    out = {w: [w, 4] for w, n in df_word.items() if MIN_CHUNKS <= n <= MAX_SHARE * len(texts)}
    out.update({e: [show[e], 4] for e, n in df_event.items() if n >= 2 and e not in lex})
    return out


def groups(lex: dict) -> dict:
    """member keyword -> its group keywords, from the "@ group: member, member" lines of named_entities.txt: a chunk
    naming a member also carries the group, so "Who were his brothers?" keeps the passages that just say Nagaswami.
    A member can be in several groups (Arthur Osborne: western devotees, authors and biographers)."""
    from keywords import fold
    out = {}
    for line in open(os.path.join(ROOT, "utils", "scripts", "named_entities.txt"), encoding="utf-8"):
        if line.startswith("@"):
            group, members = line[1:].split(":", 1)
            g = lex[fold(group.strip())][0]
            for m in members.split(","):
                gs = out.setdefault(lex[fold(m.strip())][0], [])   # a missing name is a typo: KeyError
                if g not in gs:
                    gs.append(g)
    return out


def main() -> None:
    lex, works, books = lexicon()
    sys.path.insert(0, B)
    import keywords
    keywords.load(lex, works, books)
    recs = {f: [json.loads(l) for l in open(os.path.join(DATA, f), encoding="utf-8")] for f in FILES}
    text = lambda r: " ".join(filter(None, (r.get("header", ""), r.get("bm25_index", ""), r["text"])))
    found = {f: [keywords.extract(text(r)) for r in rs] for f, rs in recs.items()}

    # concept tiers: rare in Layer-2 text -> specific (1), common -> general (3). Text only: a blind-pool header
    # names its narrator on every chunk of the book
    l2 = [keywords.extract(r["text"]) for f in FILES[1:] for r in recs[f]]
    df = collections.Counter(k for ks in l2 for k in set(ks))
    for f, v in lex.items():
        if v[1] == 0:
            # "Bhagavan's ..." topics (his marriage, food, schooling: life_event_phrases.txt) are always specific, so a
            # question naming one keeps it beside a name ("Was his brother married?")
            v[1] = 1 if v[0].startswith("Bhagavan's") else 3 if v[0] in GENERAL or df[v[0]] >= RARE * len(l2) else 1

    lex.update(tier4(lex, [text(r) for rs in recs.values() for r in rs]))
    keywords.load(lex, works, books)
    found = {f: [keywords.extract(text(r)) for r in rs] for f, rs in recs.items()}
    implied = groups(lex)
    # a chunk naming Nagaswami also carries "Bhagavan's brothers", and so "Bhagavan's family". Named in the text
    # only: a header names the book's author or recorder on every chunk ("recorded by Munagala S. Venkataramiah"),
    # which would put all of Talks in "Telugu devotees".
    for f, ks_list in found.items():
        for r, ks in zip(recs[f], ks_list):
            named = [k for k in dict.fromkeys(keywords.extract(r["text"])) if k in ks]
            for k in named:   # appended groups are visited too (nested groups)
                for g in implied.get(k, ()):
                    if g not in named:
                        named.append(g)
            ks.extend(g for g in named if g not in ks)

    note = ("Keyword lexicon: folded surface form -> [canonical keyword, tier]. Tier 1 specific (people, deities, "
            "events, rare practices; years are matched by pattern), 2 compositions and Ashram buildings / places / "
            "temples, 3 general teaching words, 4 other proper nouns, non-English words and events found in the "
            "chunks (dates are matched by pattern, as tier 4). Built by utils/scripts/build_keywords.py; chunks carry the canonical "
            "keywords in their `keywords` field; keywords.py takes the chunks sharing a question's keywords as the retrieval base.")
    members: dict = {}   # group -> its members (retriever: a question naming the group asks for them)
    for m, gs in implied.items():
        for g in gs:
            members.setdefault(g, []).append(m)
    json.dump({"_doc": note, "works": works, "books": books, "groups": members, "terms": dict(sorted(lex.items()))},
              open(os.path.join(DATA, "keywords.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)

    for f, rs in recs.items():
        path = os.path.join(DATA, f)
        if not os.path.exists(path + ".pre_keywords"):
            shutil.copy2(path, path + ".pre_keywords")
        with open(path + ".tmp", "w", encoding="utf-8") as out:
            for r, ks in zip(rs, found[f]):
                r["keywords"] = ks
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        n = sum(1 for ks in found[f] if ks)
        print(f"{f}: {n}/{len(rs)} records with keywords")

    tiers = collections.Counter(v[1] for v in {v[0]: v for v in lex.values()}.values())
    print(f"{len({v[0] for v in lex.values()})} keywords ({len(lex)} surface forms): tier 1 {tiers[1]}, 2 {tiers[2]}, 3 {tiers[3]}, 4 {tiers[4]}")


if __name__ == "__main__":
    main()
