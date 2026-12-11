"""
JWT Authentication — issue, validate, and decode tokens for anonymous sessions.
Tokens stored in sessionStorage on the frontend, so they die with the tab.

Changes:
  N4:  create_token() now includes a `jti` (JWT ID) claim — a UUID unique
       to each token. Without jti, every token for a user looks identical
       except for iat/exp, making it impossible to denylist individual
       tokens. With jti in place, a Redis-backed denylist (stubbed in
       db.py) can be activated by storing the jti on logout and rejecting
       any token whose jti is in the denylist.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import cfg

logger = logging.getLogger(__name__)

_bearer_scheme = HTTPBearer()


def create_token(user_id: str, session_id: str | None = None) -> str:
    """Create a JWT for one anonymous session. `sub` is a random per-visit id; the
    token carries no email, name or any other personal field, because none is collected."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub":   user_id,
        "sid":   session_id,   # session this token (= logout token) belongs to
        # N4: jti makes every token uniquely identifiable.
        # Required for a future token denylist on logout.
        "jti":   str(uuid.uuid4()),
        "iat":   now,
        "exp":   now + timedelta(minutes=cfg.jwt_expiry_minutes),
    }
    return jwt.encode(payload, cfg.jwt_secret, algorithm=cfg.jwt_algorithm)


def decode_token(token: str, verify_exp: bool = True) -> dict:
    """Decode and validate a JWT token. Raises on failure. verify_exp=False is
    only for logout (the signature is still verified)."""
    try:
        return jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm],
                          options={"verify_exp": verify_exp})
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
) -> dict:
    """FastAPI dependency — extract and validate the JWT from the Authorization header."""
    return decode_token(credentials.credentials)