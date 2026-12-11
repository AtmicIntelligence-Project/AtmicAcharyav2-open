"""
Cloudflare Turnstile check on entering the app: a session (and with it /query,
which run paid queries) needs a token the browser widget hands out to people, not scripts.
cfg.turnstile_secret empty = check off.
"""
from __future__ import annotations

import logging

import httpx

from config import cfg

logger = logging.getLogger(__name__)


async def human(token: str) -> bool:
    """True when the Turnstile token is valid (or the check is off). A missing or rejected token is False;
    Cloudflare unreachable or answering with an error is True (logged): an outage there must not lock
    everyone out."""
    if not cfg.turnstile_secret:
        return True
    if not token:
        return False
    # remoteip deliberately not sent: the visitor's IP stays on this server.
    data = {"secret": cfg.turnstile_secret, "response": token}
    try:
        async with httpx.AsyncClient(timeout=cfg.turnstile_timeout_s) as client:
            r = await client.post(cfg.turnstile_verify_url, data=data)
        if r.status_code != 200:
            logger.warning("Turnstile verify HTTP %s; letting the request through", r.status_code)
            return True
        body = r.json()
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("Turnstile verify failed (%s); letting the request through", type(e).__name__)
        return True
    if not body.get("success"):
        logger.info("Turnstile rejected a token: %s", body.get("error-codes"))
    return bool(body.get("success"))
