"""Tiny in-process sliding-window limiter. ponytail: per-process (we run one worker); move to Redis if workers > 1."""
from __future__ import annotations

import time
from collections import defaultdict, deque

_hits: dict[str, deque] = defaultdict(deque)


def allow(key: str, limit: int, window_s: float, now: float | None = None) -> bool:
    now = time.monotonic() if now is None else now
    q = _hits[key]
    while q and now - q[0] >= window_s:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    if len(_hits) > 10000:   # bound memory: drop idle keys
        for k in [k for k, v in _hits.items() if not v or now - v[-1] >= window_s]:
            _hits.pop(k, None)
    return True
