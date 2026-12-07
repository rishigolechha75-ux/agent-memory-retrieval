"""HTTP API: one memory store per user.

    uvicorn memret.api:app --port 8000

Environment:
    MEMRET_ENCODER   "bge" (default, downloads BAAI/bge-small-en-v1.5) or
                     "hashing" (no model; bag-of-words, for tests/offline)
    MEMRET_RERANK    set to "1" to load the cross-encoder reranker

Stores live in process memory: restart = empty. That is a deliberate scope
limit; see the README for what persistence would need.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import Session, Turn
from .dense import HashingEncoder
from .store import MemoryStore, SearchConfig

app = FastAPI(title="memret", version="0.1.0", description="Long-term memory retrieval for chat agents")

_stores: dict[str, MemoryStore] = {}
_lock = threading.Lock()
_encoder = None
_reranker = None


def get_encoder():
    global _encoder
    if _encoder is None:
        if os.environ.get("MEMRET_ENCODER", "bge") == "hashing":
            _encoder = HashingEncoder(512)
        else:
            from .dense import SentenceEncoder

            _encoder = SentenceEncoder()
    return _encoder


def get_reranker():
    global _reranker
    if _reranker is None and os.environ.get("MEMRET_RERANK") == "1":
        from .rerank import CrossEncoderReranker

        _reranker = CrossEncoderReranker()
    return _reranker


def get_store(user_id: str, create: bool = False) -> MemoryStore:
    with _lock:
        if user_id not in _stores:
            if not create:
                raise HTTPException(404, f"no memories for user {user_id!r}")
            _stores[user_id] = MemoryStore(get_encoder(), "round", get_reranker())
        return _stores[user_id]


class TurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class SessionIn(BaseModel):
    session_id: str = Field(min_length=1)
    timestamp: datetime
    turns: list[TurnIn] = Field(min_length=1)


class AddSessionsIn(BaseModel):
    sessions: list[SessionIn] = Field(min_length=1)


class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(5, ge=1, le=100)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    # off by default: on LongMemEval the time boost did not improve held-out
    # recall (reports/temporal_sweep.json); kept as an opt-in
    temporal: bool = False
    rerank_top: int = Field(0, ge=0, le=100)
    now: datetime | None = None


@app.get("/health")
def health():
    return {"status": "ok", "users": len(_stores)}


@app.post("/users/{user_id}/sessions", status_code=201)
def add_sessions(user_id: str, body: AddSessionsIn):
    store = get_store(user_id, create=True)
    existing = {u.session_id for u in store.units}
    dupes = [s.session_id for s in body.sessions if s.session_id in existing]
    if dupes:
        raise HTTPException(409, f"sessions already stored: {dupes}")
    sessions = [
        Session(s.session_id, s.timestamp.replace(tzinfo=None), tuple(Turn(t.role, t.content) for t in s.turns))
        for s in body.sessions
    ]
    with _lock:
        added = store.add_sessions(sessions)
    return {"units_added": added, "units_total": len(store)}


@app.post("/users/{user_id}/search")
def search(user_id: str, body: SearchIn):
    store = get_store(user_id)
    cfg = SearchConfig(mode=body.mode, temporal=body.temporal, rerank_top=body.rerank_top)
    now = body.now.replace(tzinfo=None) if body.now else datetime.now()
    t0 = time.perf_counter()
    with _lock:
        res = store.search(body.query, k=body.k, cfg=cfg, now=now)
    return {
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "time_hint": {
            "rule": res.hint.rule,
            "window": [d.isoformat() for d in res.hint.window] if res.hint.window else None,
            "recency": res.hint.recency,
        },
        "hits": [
            {
                "unit_id": h.unit.unit_id,
                "session_id": h.unit.session_id,
                "timestamp": h.unit.timestamp.isoformat(),
                "score": round(h.score, 6),
                "text": h.unit.text,
            }
            for h in res.hits
        ],
        "sessions": [{"session_id": s, "score": round(v, 6)} for s, v in res.sessions[: body.k]],
    }


@app.get("/users/{user_id}/stats")
def stats(user_id: str):
    store = get_store(user_id)
    sessions = {u.session_id for u in store.units}
    return {"units": len(store), "sessions": len(sessions), "granularity": store.granularity}


@app.delete("/users/{user_id}", status_code=204)
def forget(user_id: str):
    with _lock:
        if _stores.pop(user_id, None) is None:
            raise HTTPException(404, f"no memories for user {user_id!r}")
