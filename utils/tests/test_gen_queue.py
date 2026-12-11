import asyncio
import time

import pytest

import pipeline
from config import cfg


def _run(n, monkeypatch, boom=False, **cfgs):
    for k, v in cfgs.items():
        monkeypatch.setattr(cfg, k, v)
    state = {"now": 0, "max": 0}

    def fake_generate(prompt):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        time.sleep(0.05)
        state["now"] -= 1
        if prompt == "boom":
            raise RuntimeError
        return prompt, {}

    monkeypatch.setattr(pipeline.llm, "generate", fake_generate, raising=False)

    async def go():
        monkeypatch.setattr(pipeline, "_gen_sem", asyncio.Semaphore(cfg.gen_max_inflight))
        monkeypatch.setattr(pipeline, "_gen_waiting", 0)
        return await asyncio.gather(*[pipeline._generate_queued("boom" if i == 0 and boom else "q") for i in range(n)], return_exceptions=True)

    return asyncio.run(go()), state


def test_inflight_capped_and_overflow_rejected(monkeypatch):
    res, st = _run(6, monkeypatch, gen_max_inflight=2, gen_max_waiting=2, gen_queue_timeout_s=5)
    assert st["max"] == 2
    assert sum(isinstance(r, pipeline.QueueBusy) for r in res) == 2   # 2 running + 2 waiting, 2 rejected


def test_release_after_error(monkeypatch):
    res, st = _run(3, monkeypatch, gen_max_inflight=1, gen_max_waiting=5, gen_queue_timeout_s=5, boom=True)
    assert isinstance(res[0], RuntimeError) and res[1][0] == "q" and res[2][0] == "q"
