"""
FastAPI Application — All REST endpoints for the SriRamana Chat system.

No accounts. POST /auth/session hands out an anonymous, random session token and
POST /auth/logout destroys it; nothing asks for or stores a name, email, phone or
age, and two visits by the same person are indistinguishable. Everything the visitor
typed is unlinked from the session when the session ends (db.unlink_session).

  - S2: session ownership verified in /query, /session/status, /session/heartbeat
        and /understood before any action.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import Body, Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from auth import create_token, decode_token, get_current_user
from config import cfg

try:
    import llm
except Exception:
    llm = None  # type: ignore

try:
    import reranker
    import citation_retriever
    import chunk_retriever
except Exception:
    reranker = None            # type: ignore
    citation_retriever = None  # type: ignore
    chunk_retriever = None     # type: ignore

import botcheck
import ratelimit
import token_firewall
from db import (
    cache_conversation,
    create_anon_user,
    set_conversation_publish,
    get_session_status,
    invalidate_session,
    mark_understood,
    purge_old_data,
    record_feedback,
    record_logout,
    sweep_idle_sessions,
    record_logout_feedback,
    register_session,
    startup_tasks,
    get_conversation_owner,
    touch_session,
)
from pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_pipeline: RAGPipeline | None = None


# ── Lifespan ─────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    logger.info("Starting up — initialising DB and loading models...")
    await startup_tasks(cfg.db_path)
    # Warm the monoBERT reranker and the citation/chunk vector caches now so
    # the (heavy) model load and .npy reads land on server boot, not on the
    # first user's /query call.
    if reranker is not None and not await asyncio.to_thread(reranker.warmup):
        logger.warning("Reranker model failed to load — retrieval reranking degraded.")
    if citation_retriever is not None:
        await asyncio.to_thread(citation_retriever._load_cache)
    if chunk_retriever is not None:
        await asyncio.to_thread(chunk_retriever._load_cache)

    _pipeline = RAGPipeline(cfg.db_path)
    async def _sweep():
        ticks = 0
        while True:  # stamp + unlink abandoned sessions (server_idle logout)
            await asyncio.sleep(60)
            try:
                await sweep_idle_sessions(cfg.db_path)
            except Exception:
                logger.warning("idle-session sweep failed", exc_info=True)
            ticks += 1
            if ticks % 1440 == 1:   # once a day: delete anything past the retention period
                try:
                    await purge_old_data(cfg.db_path)
                except Exception:
                    logger.warning("retention purge failed", exc_info=True)
    sweep_task = asyncio.create_task(_sweep())
    logger.info("Startup complete")
    yield
    sweep_task.cancel()
    logger.info("Shutting down")


app = FastAPI(
    title=cfg.app_name,
    version="1.0.0",
    lifespan=lifespan,
    # No public API docs/schema in production (keeps the API surface unlisted).
    docs_url=None, redoc_url=None, openapi_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# ── Request / Response Models ────────────────────────────────────
class SessionRequest(BaseModel):
    turnstile_token: str = Field("", max_length=4096)


_NOT_HUMAN = "Please complete the 'Verify you are human' check and try again."   # 400: 403 would log out


async def _require_human(token: str) -> None:
    if not await botcheck.human(token):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, _NOT_HUMAN)


class SessionResponse(BaseModel):
    token: str
    user_id: str       # random, per visit; not an account and never reused
    session_id: str


class LogoutRequest(BaseModel):
    # The logout token is the session's JWT. Body only (never the URL); only
    # its SHA-256 is stored and it is never logged. No Authorization header
    # needed, so navigator.sendBeacon works.
    logout_token: str = Field(..., max_length=2048)
    reason: Literal["explicit", "client_idle"] = "explicit"


class LogoutFeedbackRequest(BaseModel):
    # Nothing here is mandatory — the frontend form allows a fully empty submission of
    # any subset of these. The age band is a coarse bucket and the stored row carries no
    # session_id/user_id, so it tells us which age groups the app is working for without
    # being attachable to anyone (see the logout_feedback table in db.py).
    age_group: Optional[Literal["kid", "teenager", "youth", "middle_age", "old_age"]] = None
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    comment: Optional[str] = Field(default=None, max_length=2000)


class TurnHistory(BaseModel):
    question: str
    answer: str


class QueryRequest(BaseModel):
    query: str = Field(..., max_length=500)
    session_id: str
    turn: int = Field(..., ge=1, le=5)
    history: Optional[list[TurnHistory]] = None
    # False = the visitor switched off "my conversation may be published" for this
    # visit; the turn is then never cached and never reaches the quarterly review.
    allow_publish: bool = True


class ChunkResponse(BaseModel):
    text: str
    collection: str
    source_file: str
    source_label: str = ""
    rrf_score: float
    themes: list = []
    chunk_id: str


class QueryResponse(BaseModel):
    answer: str
    chunks: list[ChunkResponse]
    confidence: float
    retrieval_conf: float = 0.0
    generation_conf: float = 0.0
    latency_ms: int
    topic: str = ""
    emotion: str = "general"
    is_cached: bool = False
    notice: Optional[str] = None      # always None now; kept so the response shape the frontend reads is unchanged
    is_smalltalk: bool = False         # a greeting / thanks / goodbye: fixed reply, no explanation header, no turn
    reliability: str = ""             # Very High / High / Medium / Low
    reliability_score: float = 0.0    # mean AtmicReRanker score
    explanation_header: str = ""
    quote_label: str = ""
    quotes: list = []
    explanation: str = ""


class UnderstoodRequest(BaseModel):
    session_id: str
    turn: int
    timestamp: str
    query: str
    answer_snippet: str
    confidence: float
    emotion: str
    allow_publish: bool = True


class SessionStatusResponse(BaseModel):
    active: bool
    idle_seconds: int
    remaining_seconds: int


# ── Session Endpoints (no accounts) ──────────────────────────────
@app.post("/auth/session", response_model=SessionResponse)
async def start_session(request: Request, req: SessionRequest = Body(default_factory=SessionRequest)):
    """One click in, one click out. Creates a fresh anonymous session: a random id,
    a random session id and a short-lived JWT, and nothing else — no email, name,
    phone or age is asked for or stored, so there is no account to find again and no
    way to tell that two visits came from the same person. The bot check is the only
    boundary, because a session can /query."""
    await _require_human(req.turnstile_token)
    user_id = await create_anon_user(cfg.db_path)
    session_id = str(uuid.uuid4())
    token = create_token(user_id, session_id)
    await register_session(session_id, user_id)
    return SessionResponse(token=token, user_id=user_id, session_id=session_id)


@app.post("/auth/logout")
async def logout(req: LogoutRequest):
    """
    Verifies the JWT signature server-side (expiry ignored: a session that ran
    past the JWT lifetime must still be able to log out), resolves the session
    from its `sid` claim, stores SHA-256(token) + logout timestamp/source, and
    invalidates the in-memory session. The visit is over, so db.record_logout
    also unlinks its conversations from the session. Idempotent.
    """
    claims = decode_token(req.logout_token, verify_exp=False)
    session_id, user_id = claims.get("sid"), claims.get("sub")
    if not session_id or not user_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Token has no session")
    if not await record_logout(session_id, user_id, req.logout_token, req.reason):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    invalidate_session(session_id)
    return {"message": "Logged out successfully"}


@app.post("/auth/logout/feedback")
async def logout_feedback(req: LogoutFeedbackRequest, user: dict = Depends(get_current_user)):
    """
    Optional, anonymous feedback collected when the user logs out. Nothing
    on the form is mandatory, so a row is only written if the user actually
    gave some input — an all-empty submission is a no-op, not an empty row.
    Authenticated (like every other endpoint here) so it must be called
    before the client clears its JWT (see AuthService.logout()), but the
    stored row itself carries no user_id/session_id, so the age band in it
    cannot be attached to a person — see logout_feedback table in db.py.
    """
    if req.age_group is None and req.rating is None and not (req.comment and req.comment.strip()):
        return {"status": "skipped"}

    await record_logout_feedback(
        cfg.db_path, req.age_group, req.rating,
        req.comment.strip() if req.comment else None,
    )
    return {"status": "ok"}


@app.get("/notice")
async def notice():
    """Version of the live privacy notice and where to write about it. The notice
    itself is a page in the frontend (/privacy)."""
    return {"version": cfg.privacy_notice_version, "contact": cfg.contact_email}


# ── Query Endpoint ───────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, user: dict = Depends(get_current_user)):
    if not _pipeline:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Pipeline not initialised",
        )

    # Validate session exists and is active
    session_data = get_session_status(req.session_id)
    if not session_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    # S2: verify the session belongs to the authenticated user
    if session_data.get("user_id") != user["sub"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to the current user",
        )

    if not session_data["active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session expired due to inactivity",
        )

    touch_session(req.session_id)

    if req.turn > cfg.max_turns_per_conversation:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Maximum {cfg.max_turns_per_conversation} turns allowed",
        )

    # Token firewall: reject any LLM control token / prompt marker in the query or history.
    texts = [req.query] + [t for h in (req.history or []) for t in (h.question, h.answer)]
    if any(token_firewall.find(t) for t in texts):
        logger.warning("Token firewall blocked request: user=%s session=%s", user["sub"], req.session_id)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Your message contains characters that are not supported. Please rephrase it.")

    history_dicts = None
    if req.history:
        history_dicts = [{"question": h.question, "answer": h.answer} for h in req.history]

    result = await _pipeline.run(
        query=req.query,
        session_id=req.session_id,
        user_id=user["sub"],
        turn=req.turn,
        history=history_dicts,
        allow_publish=req.allow_publish,
    )

    # The switch covers the conversation, not just the turn it was clicked on, so
    # every turn so far takes the value it has now — including turns asked before
    # the visitor changed their mind, in either direction.
    await set_conversation_publish(cfg.db_path, req.session_id, req.allow_publish)

    return QueryResponse(**result)


# ── Session Endpoints ────────────────────────────────────────────
@app.get("/session/status", response_model=SessionStatusResponse)
async def session_status(
    session_id: str,
    user: dict = Depends(get_current_user),
):
    status_data = get_session_status(session_id)
    if not status_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    # S2: ownership check
    if status_data.get("user_id") != user["sub"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to the current user",
        )
    return SessionStatusResponse(
        active=status_data["active"],
        idle_seconds=status_data["idle_seconds"],
        remaining_seconds=status_data["remaining_seconds"],
    )


@app.post("/session/heartbeat")
async def heartbeat(
    session_id: str,
    user: dict = Depends(get_current_user),
):
    status_data = get_session_status(session_id)
    # S2: ownership check before touching
    if not status_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    if status_data.get("user_id") != user["sub"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to the current user",
        )
    touch_session(session_id)
    return {"status": "ok"}


# ── Understood Endpoint ──────────────────────────────────────────
@app.post("/understood")
async def understood(req: UnderstoodRequest, user: dict = Depends(get_current_user)):
    # S2: ownership comes from the conversations table (survives restarts/logout),
    # not the in-memory session registry.
    owner = await get_conversation_owner(cfg.db_path, req.session_id, req.turn)
    if owner is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    if owner != user["sub"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Session does not belong to the current user",
        )
    await mark_understood(cfg.db_path, req.session_id, req.turn)
    # R7: the "Understood" click is the app's only feedback signal — record
    # it as positive feedback alongside the existing conversations.understood flag.
    await record_feedback(
        cfg.db_path, req.session_id, user["sub"], req.turn,
        rating="up", confidence=req.confidence, emotion=req.emotion,
    )
    # Last word on the publication switch before anything is cached from it.
    await set_conversation_publish(cfg.db_path, req.session_id, req.allow_publish)

    # Cache the whole conversation (turns 1..req.turn) as one record. This is also
    # what the quarterly publication is reviewed from, so it is skipped when the
    # visitor turned publication off (cache_conversation checks allow_publish too).
    if req.allow_publish:
        try:
            await cache_conversation(cfg.db_path, req.session_id, user["sub"], req.turn)
        except Exception:
            logger.warning("Could not cache conversation", exc_info=True)
    return {"status": "ok"}


# ── Health Check ─────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "app": cfg.app_name}


# ── Serve Frontend Static Files (optional) ───────────────────────
frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.isdir(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")