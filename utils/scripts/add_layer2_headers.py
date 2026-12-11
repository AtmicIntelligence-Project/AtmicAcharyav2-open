"""
One-off: add a `header` field (book, chapter, narrator / author) to Layer-2 chunks in
data/layer2_blind.jsonl and data/layer2_biased.jsonl. prompt_builder puts it above the chunk
text; `text` and `embedding` are untouched, so nothing is re-embedded.

Skipped: RAG_gold_v2 / RAG_factual_v2 (curated spans), and composition chunks whose text already
opens with "<Title> verse N says -" (prompt_builder rewrites that line with the attribution).
Chapters come from the FinalRetriever layer2 source records (split chunks use their parent;
chunks re-chunked at build time get the book from their BM25 label, without a chapter).
Re-runnable.

Usage: python utils/scripts/add_layer2_headers.py [FinalRetriever/layer2 dir]
"""
import json
import os
import re
import sys

B = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "backend")  # scripts live in utils/scripts
sys.path.insert(0, B)
from prompt_builder import _ATTRIBUTION, _RAMANA  # noqa: E402  composition attributions

SRC = sys.argv[1] if len(sys.argv) > 1 else "/Users/yashasvialladi/Documents/SriRamana/FinalRetriever/layer2"
CORPORA = {
    "layer2_blind.jsonl": ("RAG_dialogues.jsonl", "RAG_devotees.jsonl", "RAG_misc.jsonl"),
    "layer2_biased.jsonl": ("RAG_compositions.jsonl", "RAG_bio.jsonl", "RAG_core_teachings.jsonl",
                            "RAG_arunachala.jsonl", "RAG_animals_and_birds.jsonl"),
}

_WORKS = {  # Words of Grace / Collected Works chapters -> attribution (Ashram works table)
    **_ATTRIBUTION,
    "Who Am I?": _ATTRIBUTION["Who Am I? (Nan Yar?)"],
    "Self-Enquiry": _ATTRIBUTION["Self-enquiry (Vichara Sangraham)"],
    "Spiritual Instruction": _ATTRIBUTION["Spiritual Instruction (Upadesa Manjari)"],
    "Vivekachudamani": f"by Sri Adi Sankaracharya; translated into Tamil prose by {_RAMANA}",
    "Vichara Mani Mala": f"from Mahatma Nischaldas's Vichara Sagara; summarised in Tamil prose by {_RAMANA}",
    "Drik Drisya Viveka": f"attributed to Sri Adi Sankaracharya / Bharati Tirtha; translated into Tamil prose by {_RAMANA}",
    "Dakshinamurti Stotra": f"by Sri Adi Sankaracharya; translated into Tamil verse by {_RAMANA}",
    "Five Hymns to Arunachala": f"composed by {_RAMANA}",
    "Occasional Verses: The Cow Lakshmi": f"composed by {_RAMANA} on her liberation",
}


def _work(chapter: str) -> str | None:
    """Attribution of the work a chapter belongs to ("Spiritual Instruction: Practice" -> Spiritual Instruction)."""
    return next((a for w, a in sorted(_WORKS.items(), key=lambda x: -len(x[0])) if chapter.lower().startswith(w.lower())), None)


# canonical_book -> (title shown in the header, narrator / author; None = per chapter or unknown)
BOOKS = {
    # blind pool
    "Talks with Sri Ramana Maharshi": ("Talks with Sri Ramana Maharshi", 'recorded by Munagala S. Venkataramiah; "M." is Sri Ramana Maharshi, "D." is the questioner'),
    "Day by Day with Bhagavan": ("Day by Day with Bhagavan", 'diary of A. Devaraja Mudaliar; "I" is A. Devaraja Mudaliar'),
    "Guru Ramana: Memories and Notes": ("Guru Ramana: Memories and Notes", 'narrated by S.S. Cohen; "I" is S.S. Cohen'),
    "Maharshi's Gospel": ("Maharshi's Gospel", "Sri Ramana Maharshi's answers to devotees' questions; \"M\" is Sri Ramana Maharshi, \"D\" is the questioner"),
    "Ramana Smriti (Birth Centenary Offering)": ("Ramana Smriti (Birth Centenary Offering)", None),  # per-article author
    "Sri Ramana Reminiscences (G.V. Subbaramayya)": ("Sri Ramana Reminiscences", 'narrated by G.V. Subbaramayya; "I" is G.V. Subbaramayya'),
    "Cherished Memories (T.R. Kanakammal)": ("Cherished Memories", 'narrated by T.R. Kanakammal; "I" is T.R. Kanakammal'),
    "Living with the Master (Kunjuswami's Reminiscences)": ("Living with the Master", 'narrated by Kunjuswami; "I" is Kunjuswami'),
    "At the Feet of Bhagavan (T.K. Sundaresa Iyer)": ("At the Feet of Bhagavan", 'narrated by T.K. Sundaresa Iyer; "I" is T.K. Sundaresa Iyer'),
    "Letters from Sri Ramanasramam": ("Letters from Sri Ramanasramam", 'narrated by Suri Nagamma, "I" in the letter; English translation by D.S. Sastri'),
    # biased pool
    "Sri Ramana Leela": ("Sri Ramana Leela", "by Krishna Bhikshu"),
    "Ramana Maharshi and the Path of Self-Knowledge": ("Ramana Maharshi and the Path of Self-Knowledge", "by Arthur Osborne"),
    "Self-Realisation: Life and Teachings of Sri Ramana Maharshi": ("Self-Realisation: Life and Teachings of Sri Ramana Maharshi", "by B.V. Narasimha Swami"),
    "Maha Yoga, or The Upanishadic Lore in the Light of the Teachings of Bhagavan Sri Ramana": ("Maha Yoga", "by K. Lakshmana Sarma ('WHO')"),
    "The Teachings of Ramana Maharshi in His Own Words": ("The Teachings of Ramana Maharshi in His Own Words", "edited by Arthur Osborne"),
    "Words of Grace": ("Words of Grace", None),  # per work
    "Gems from Bhagavan": ("Gems from Bhagavan", f"{_RAMANA}'s teachings, compiled by A. Devaraja Mudaliar"),
    "Arunachala Puranam (trans. Robert Butler)": ("Arunachala Puranam", "by Saiva Ellappa Navalar; English translation by Robert Butler"),
    "The Glory of Arunachala": ("The Glory of Arunachala", f"Arunachala Mahatmyam, compiled by {_RAMANA} from the Skanda and Siva Puranas; English translation by M.C. Subramanian"),
    "Bhagavan Ramana, The Friend of All Creation": ("Bhagavan Ramana, The Friend of All Creation", "compiled by Sri Ramanasramam from devotees' accounts"),
    "Nondi and the Monkeys of Arunachala": ("Nondi and the Monkeys of Arunachala", "adapted from S. Hari Hara Subramanian's Prani Mitra Bhagavan Ramanar; edited and narrated by Michael Highburger"),
    "The Life of Cow Lakshmi": ("The Life of Cow Lakshmi", "adapted from S. Hari Hara Subramanian's Prani Mitra Bhagavan Ramanar; edited and narrated by Michael Highburger"),
    "The Collected Works of Ramana Maharshi": ("The Collected Works of Ramana Maharshi", None),  # per work
}


def header(book: str, chapter: str) -> str:
    """e.g. "Talks with Sri Ramana Maharshi, Talk 5 (recorded by Munagala S. Venkataramiah)"."""
    title, attr = BOOKS[book]
    chapter = re.sub(r"\b(\w\w)\1{2,}\b", r"\1", re.sub(r"\s+", " ", chapter).strip())  # OCR "ISISISIS" -> "IS"
    if m := re.match(r"\((\d+)\).*?—\s*(.+)$", chapter):  # Letters: "(151) ON BEIN — 22nd October, 1947", title cut short at source
        chapter = f"Letter {m[1]}, {m[2]}"
    if book == "Bhagavan Ramana, The Friend of All Creation":  # "Chapter SIX: JACKIE’S LAST D" -> titles cut short at source
        chapter = chapter.split(":")[0]
    if book == "Ramana Smriti (Birth Centenary Offering)":  # "<ARTICLE> — by <author>"
        chapter, _, author = chapter.partition(" — by ")
        attr = f'article narrated by {author.strip()}; "I" is {author.strip()}' if author else "article"
    elif attr is None and title in ("Words of Grace", "The Collected Works of Ramana Maharshi"):
        attr = _work(chapter)
    attr = f" ({attr})" if attr else ""
    if not chapter or chapter == title:
        return f"{title}{attr}"
    return f"{title}, {chapter}{attr}"


def main() -> None:
    for corpus, files in CORPORA.items():
        src = {}
        for f in files:
            with open(os.path.join(SRC, f), encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    src[f"{f}::{r['chunk_id']}"] = r

        def source(uid: str):
            while uid not in src and "__" in uid:  # split chunks: "<parent>__a", "<parent>__a__m0", ...
                uid = uid.rsplit("__", 1)[0]
            return src.get(uid)

        path = os.path.join(B, "data", corpus)
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        n = 0
        for r in rows:
            if r["id"].startswith(("RAG_gold_v2", "RAG_factual_v2")):   # headed by add_v2_headers.py
                continue
            s = source(r["id"])
            if s is None:  # re-chunked at build time (e.g. Arunachala Puranam "ap_0_1"): book from the BM25 label
                book = next((k for k in BOOKS if r["id"].split("::")[0] in files and r.get("bm25_index", "").startswith(k)), None)
                s = {"canonical_book": book, "chapter": ""} if book else None
            labelled = r["id"].startswith("RAG_compositions") and r["text"].split("\n", 1)[0].endswith(" -")
            if s is None or s["canonical_book"] not in BOOKS or labelled:
                r.pop("header", None)
                continue
            r["header"] = header(s["canonical_book"], s["chapter"])
            n += 1

        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        print(f"wrote {path}: header on {n} of {len(rows)} chunks")


if __name__ == "__main__":
    main()
