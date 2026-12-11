import json
import os
import re

import pytest

from prompt_builder import build_phi3_prompt

_FIX = os.path.join(os.path.dirname(__file__), "fixtures", "dpo_first_prompt.json")

# Guidelines added after DPO training (the model never saw them). Everything else must stay byte-identical
# to the training prompt: a new prompt line fails this test until it is added here on purpose.
ADDED_SINCE_TRAINING = [
    "- Attribute words to Bhagavan Sri Ramana Maharshi only if the retrieved context shows he said them. "
    "If a devotee, questioner, or editor said something, do not present it as Bhagavan's teaching.",
    "- Do not add, infer, assume, or fill gaps about Bhagavan Sri Ramana Maharshi's life, words or experiences; "
    "state only what the retrieved context explicitly says about him.",
    "- Describe feelings and events no more strongly than the retrieved context does.",
]


@pytest.mark.skipif(not os.path.exists(_FIX), reason="fixture holds retrieved passages: git-ignored, kept out of the public repo")
def test_first_train_dpo_prompt_reproduced_byte_for_byte():
    p = json.load(open(_FIX, encoding="utf-8"))["prompt"]
    body = p.split("## RETRIEVED CONTEXT\n")[1].split("\n\n## SOURCES")[0]
    chunks = [
        {"chunk": m[3], "collection": m[1], "metadata": {"source_file": m[2]}}
        for m in re.findall(r"\[Chunk (\d+) \| Collection: (.*?) \| Source: (.*?)\]\n(.*?)(?=\n\n\[Chunk |\Z)", body, re.S)
    ]
    query = p.split("## QUESTION\n")[1].split("\n\n## YOUR RESPONSE")[0]
    lines = build_phi3_prompt(chunks, [], query, turn=1).split("\n")
    assert all(lines.count(a) == 1 for a in ADDED_SINCE_TRAINING)
    assert "\n".join(l for l in lines if l not in ADDED_SINCE_TRAINING) == p
