"""
smalltalk.py — greetings, thanks, acknowledgements and goodbyes get a short fixed reply, not an answer.

"Hi", "Good morning", "Namaste", "Thank you", "ok", "Bye" carry no question: run through retrieval they match
passages that merely share a word ("Good morning" -> "This morning a Gujarati lady arrived...", "Pranams" ->
"Pranava means real japa") and the model builds an odd answer from them. A message made only of such phrases
(plus an address like "Bhagavan" or "Sir" and a few filler words) is answered from cfg.smalltalk_replies instead:
no retrieval, no model call, no quotes. Anything with more in it ("Hi, who was Muruganar?") is a question as before.
"""
from __future__ import annotations

import re
from typing import Optional

from config import cfg

_PHRASES = {
    "greeting": ["hi", "hii", "hiii", "hello", "hey", "hai", "namaste", "namaskar", "namaskaram", "namaskarams",
                 "pranam", "pranams", "pranaam", "pranaams", "vanakkam", "hari om", "om namo bhagavate sri ramanaya",
                 "jai sri ramana", "good morning", "good afternoon", "good evening", "good day", "greetings"],
    "thanks": ["thank you", "thank u", "thanks", "thanx", "thx", "ty", "many thanks", "dhanyavad", "dhanyavaad",
               "dhanyavadagalu", "nandri", "thank you so much", "thanks a lot", "much obliged", "grateful"],
    "goodbye": ["bye", "goodbye", "good bye", "bye bye", "see you", "good night", "take care"],
    "ack": ["ok", "okay", "okk", "k", "fine", "got it", "i see", "understood", "noted", "great", "nice", "cool",
            "wonderful", "beautiful", "yes", "no", "hmm", "hm", "alright", "all right", "sure", "wow"],
}
# words that may surround the phrases without making it a question
_FILLER = {"bhagavan", "sri", "ramana", "maharshi", "swami", "swamiji", "guruji", "sir", "madam", "acharya",
           "there", "everyone", "all", "dear", "very", "so", "much", "a", "lot", "for", "the", "this", "that",
           "your", "answer", "answers", "explanation", "reply", "help", "helped", "helpful", "it", "was", "is",
           "again", "once", "more", "and", "to", "you", "too", "really", "indeed", "oh"}
_ORDER = ("thanks", "goodbye", "greeting", "ack")   # "Thank you, bye" is thanks; "Hi, ok" is a greeting
_PATTERNS = {kind: re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, ps), key=len, reverse=True)) + r")\b")
             for kind, ps in _PHRASES.items()}


def kind(message: str) -> Optional[str]:
    """"greeting" / "thanks" / "goodbye" / "ack" when the message is only small talk, else None."""
    text = " ".join(re.findall(r"[a-z]+", message.lower()))
    if not text or len(text.split()) > 10:
        return None
    found, rest = [], text
    for k in _ORDER:
        if _PATTERNS[k].search(rest):
            found.append(k)
            rest = _PATTERNS[k].sub(" ", rest)
    if not found or any(w not in _FILLER for w in rest.split()):
        return None
    return found[0]


def reply(message: str) -> Optional[str]:
    """The fixed reply for a small-talk message, or None for anything that is a question."""
    k = kind(message)
    return cfg.smalltalk_replies.get(k) if k else None


if __name__ == "__main__":
    for m, want in [("Hi", "greeting"), ("Good morning Bhagavan!", "greeting"), ("Namaste 🙏", "greeting"),
                    ("Thank you so much for the answer", "thanks"), ("Thanks, that helped", "thanks"),
                    ("ok", "ack"), ("Bye", "goodbye"), ("Pranams", "greeting"),
                    ("Hi, who was Muruganar?", None), ("What is a good morning practice?", None),
                    ("Thank you Bhagavan for your grace in my life", None), ("Who am I?", None)]:
        assert kind(m) == want, (m, kind(m), want)
    print("ok")
