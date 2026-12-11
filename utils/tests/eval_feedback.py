"""
Retrieval checks from devotee feedback (Oct 2026). Needs the real models (HF cache) and backend/data,
so it is not part of the offline pytest suite. Run from the repo root:

    HF_HUB_OFFLINE=1 python3 utils/tests/eval_feedback.py [case-id ...]

Each case passes when every `want` group has a phrase that reaches the model (prompt context) and no
`forbid` phrase does. `quote` groups must be among the displayed Layer-1 quotes. Answer wording is
not checked here: that needs the LLM endpoint.
"""
import os
import sys

os.environ.setdefault("JWT_SECRET", "t"); os.environ.setdefault("HF_API_URL", "http://x"); os.environ.setdefault("HF_API_TOKEN", "t")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend"))

import logging  # noqa: E402
logging.disable(logging.WARNING)
import retriever  # noqa: E402
from prompt_builder import build_phi3_prompt  # noqa: E402


def H(*qs):   # prior turns; answers only need to be non-empty for the ledger
    return [{"question": q, "answer": "(earlier answer)"} for q in qs]


PROGRESS = ("How do we measure progress on Bhagavan's path?", "What are the signs that self-enquiry is working?",
            "Is it a sign of progress if I feel peaceful in meditation?", "Should I expect visions or experiences?")
SHANKARA = ("Are Bhagavan's teachings the same as Shankara's?",)
WOMEN = ("What was Bhagavan's attitude towards women on the spiritual path?",)
RAJ = WOMEN + ("What was the harshness with Rajambal?",)
MARRIED = ("Was Ramana Maharshi married?",)
ROUTINE = ("What is the routine at Ramanasramam?",)

CASES = [
    # id, question, history, want (any-of groups that must reach the model), forbid, quote (any-of groups shown as quotes)
    ("1-pranayama", "Does being adept at pranayama show progress?", H(*PROGRESS),
     [["pulling a horse by the reins", "Pranayama is an aid for the control of mind"]], [], []),
    ("1-measure", PROGRESS[0], [], [["degree of freedom from unwanted thoughts"]], [], []),
    ("1-measure-followup", "What would Bhagavan say?", H(PROGRESS[0]), [["degree of freedom from unwanted thoughts"]], [], []),
    ("2-shankara", SHANKARA[0], [], [["tallies with Sri Sankara", "tallies with Sri Shankara"]], [],
     [["tallies with Sri Sankara", "tallies with Sri Shankara"]]),
    ("2-shankara-quote", "Give me a direct quote from Bhagavan.", H(*SHANKARA),
     [["tallies with Sri Sankara", "tallies with Sri Shankara"]], [], []),
    ("2-shankara-osborne", "What does Arthur Osborne's book say about it?", H(*SHANKARA, "Give me a direct quote from Bhagavan."),
     [["tallies with Sri Sankara", "tallies with Sri Shankara"]], [], []),
    ("3-respect-shankara", "Did Bhagavan respect Shankara?", [], [["Sankara", "Shankara"]], ["felt \"unnatural\""], []),
    ("4-women", WOMEN[0], [], [], [], []),   # printed for review: does an Appalam chunk say it was for his mother?
    ("4a-rajambal", "What was the harshness with Rajambal?", H(*WOMEN), [["Rajambal"]], [], []),
    ("4b-rajambal-said", "Did he say this to her?", H(*RAJ), [["Rajambal"]], [], []),
    ("4c-stay", "Did he discourage women from staying at the Ashram?", H(*RAJ), [], [], []),
    ("5a-routine-now", "What is the routine now?", H(*ROUTINE),
     [["5:30 Ashram opens", "05.30 AM - Ashram Main Gate Opens", "Morning and evening there is parayanam"]], [], []),
    ("5c-dress", "What should I wear when visiting the Ashram?", [], [["Sri Ramanasramam today - Dress Code", "Sri Ramanasramam today - Proper Clothing"]], [], []),
    ("5d-stay", "How do I book a room to stay at Sri Ramanasramam?", [], [["stay.gururamana.org", "Sri Ramanasramam today - Accommodation Booking"]], [], []),
    ("5e-timings", "What time does the Ashram open and close?", [], [["Ashram opens", "Ashram Main Gate Opens"]], [], []),
    ("6-married", MARRIED[0], [], [["was not married"]], [], []),   # the fact is Layer-2 context; quotes are his words only
    ("6a-factsheet", "But the factsheet says he was not married?", H(*MARRIED), [["was not married"]], [], []),
    ("6-married-short", "Bhagavan married", [], [["was not married"]], [], []),
    ("7-women-list", "List women devotees of Bhagavan Sri Ramana Maharshi", [], [["Women devotees"]],
     ["Goddess Parvati"], []),
    ("9-ai-anxiety", "I feel very anxious in this world of Artificial Intelligence. What can I do as a student?", [], [], [], []),
]


def run(case):
    cid, q, hist, want, forbid, quote = case
    turn = len(hist) + 1
    final, cits = retriever.retrieve_v2(q, [0.0], turn, hist)
    prompt = build_phi3_prompt(final, [], q, hist, turn=turn)
    ctx = prompt.split("## RETRIEVED CONTEXT\n")[1].split("## SOURCES")[0]
    shown = " ".join(c.text for c in cits if c.display_flag)
    misses = ([("context", g) for g in want if not any(p in ctx for p in g)]
              + [("quote", g) for g in quote if not any(p in shown for p in g)])
    leaks = [p for p in forbid if p in ctx]
    ok = not misses and not leaks
    print(f"\n{'PASS' if ok else 'FAIL'}  {cid}: {q}")
    for c in cits:
        if c.display_flag:
            print(f"   quote {c.quoter_score:.2f}  {c.text[:110]!r}")
    for c in final:
        tag = ("B" if c.bhagavan_words else "-") + ("T" if c.keyword_match > 0 else "-")   # Bhagavan's words / on topic
        print(f"   chunk {c.rerank_score:.2f} {tag} {c.source_file[4:-6]:16} {(c.header or '')[:40]!r} {c.text[:80]!r}")
    for where, g in misses:
        print(f"   missing from {where}: {g}")
    for p in leaks:
        print(f"   leaked: {p!r}")
    return ok


if __name__ == "__main__":
    pick = set(sys.argv[1:])
    results = [run(c) for c in CASES if not pick or c[0] in pick]
    print(f"\n{sum(results)}/{len(results)} passed")
