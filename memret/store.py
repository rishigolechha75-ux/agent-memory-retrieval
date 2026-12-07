"""The memory store: index sessions, retrieve memory units, rank sessions.

Pipeline for one query::

    query --> BM25 over unit texts ----------\
          --> dense: max cosine over parts ---+--> fusion (RRF or convex)
                                              |
                     temporal hint ----------> soft boost / recency prior
                                              |
                     optional cross-encoder --> rerank top-N units
                                              |
                     aggregate units --> sessions (max)

A *unit* is a round/turn/session (see :func:`memret.data.split_units`).
Dense scores are computed per *part* (one message) and max-pooled to the
unit, so a long unit is never truncated into a single 256-token embedding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .bm25 import BM25Index
from .data import MemoryUnit, Session, split_units
from .dense import Encoder
from .temporal import TimeHint, in_window, parse_time_hint

MODES = ("bm25", "dense", "hybrid")


@dataclass
class SearchConfig:
    mode: str = "hybrid"
    fusion: str = "rrf"            # "rrf" or "convex"
    rrf_k: int = 60
    alpha: float = 0.5             # convex weight on dense (after min-max normalisation)
    temporal: bool = False         # apply time-window boost and recency prior
    window_boost: float = 0.5      # additive bonus (on [0,1] scores) for units inside the time window
    recency_weight: float = 0.15   # max additive bonus for the newest unit under recency intent
    rerank_top: int = 0            # 0 disables the cross-encoder
    index_roles: tuple[str, ...] = ("user", "assistant")

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.fusion not in ("rrf", "convex"):
            raise ValueError("fusion must be 'rrf' or 'convex'")


@dataclass
class Hit:
    unit: MemoryUnit
    score: float


@dataclass
class SearchResult:
    hits: list[Hit]
    sessions: list[tuple[str, float]]
    hint: TimeHint = field(default_factory=TimeHint)


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of score vectors (higher score = better).

    Each score vector is turned into ranks; fused = sum 1 / (k + rank).
    Ties share the better rank. Rank-based fusion ignores score scales,
    which is why it is a robust default for BM25 + cosine.
    """
    n = len(rankings[0])
    fused = np.zeros(n, dtype=np.float64)
    for scores in rankings:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1)
        # equal scores get the same (best) rank
        sorted_scores = scores[order]
        for i in range(1, n):
            if sorted_scores[i] == sorted_scores[i - 1]:
                ranks[order[i]] = ranks[order[i - 1]]
        fused += 1.0 / (k + ranks)
    return fused


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo)


class MemoryStore:
    """An in-memory index over the sessions of one user.

    Not thread-safe; one store per user/haystack. Adding sessions rebuilds
    the BM25 matrix (cheap at this scale: ~500 units per user) and appends
    embeddings.
    """

    def __init__(
        self,
        encoder: Encoder | None = None,
        granularity: str = "round",
        reranker=None,
    ):
        self.encoder = encoder
        self.granularity = granularity
        self.reranker = reranker
        self.units: list[MemoryUnit] = []
        self._bm25 = BM25Index()
        self._bm25_dirty = True
        self._part_emb = np.zeros((0, 0), dtype=np.float32)
        self._part_unit: np.ndarray = np.zeros(0, dtype=np.int64)
        self._part_role: list[str] = []
        self._session_ids: list[str] = []

    # ---------------------------------------------------------------- ingest
    def add_sessions(self, sessions: list[Session]) -> int:
        """Split sessions into units and index them. Returns units added."""
        new_units: list[MemoryUnit] = []
        for s in sessions:
            new_units.extend(split_units(s, self.granularity))
        if not new_units:
            return 0
        base = len(self.units)
        self.units.extend(new_units)
        self._session_ids = sorted({u.session_id for u in self.units})
        self._bm25_dirty = True
        if self.encoder is not None:
            texts, owner, roles = [], [], []
            for i, u in enumerate(new_units):
                for p, r in zip(u.parts, u.part_roles):
                    texts.append(p)
                    owner.append(base + i)
                    roles.append(r)
            emb = self.encoder.encode(texts)
            self._part_emb = emb if self._part_emb.size == 0 else np.vstack([self._part_emb, emb])
            self._part_unit = np.concatenate([self._part_unit, np.asarray(owner, dtype=np.int64)])
            self._part_role.extend(roles)
        return len(new_units)

    def __len__(self) -> int:
        return len(self.units)

    def prepare(self, roles: tuple[str, ...] = ("user", "assistant")) -> None:
        """Build the BM25 matrix now instead of lazily on the first query."""
        if self.units:
            self._bm25_scores("", roles)

    # ---------------------------------------------------------------- scoring
    def _bm25_scores(self, query: str, roles: tuple[str, ...]) -> np.ndarray:
        if self._bm25_dirty or getattr(self, "_bm25_roles", None) != roles:
            docs = [
                "\n".join(p for p, r in zip(u.parts, u.part_roles) if r in roles) for u in self.units
            ]
            self._bm25.fit(docs)
            self._bm25_roles = roles
            self._bm25_dirty = False
        return self._bm25.score(query)

    def _dense_scores(self, query: str, roles: tuple[str, ...]) -> np.ndarray:
        if self.encoder is None:
            raise RuntimeError("dense retrieval needs an encoder")
        q = self.encoder.encode([query], is_query=True)[0]
        # numpy 2.x on Apple Accelerate raises spurious FP warnings in float32
        # matmul although the result is correct (checked against float64)
        with np.errstate(all="ignore"):
            sims = self._part_emb @ q
        mask = np.array([r in roles for r in self._part_role], dtype=bool)
        out = np.full(len(self.units), -1.0, dtype=np.float64)
        np.maximum.at(out, self._part_unit[mask], sims[mask].astype(np.float64))
        return out

    def _temporal_adjust(self, scores: np.ndarray, hint: TimeHint, cfg: SearchConfig) -> np.ndarray:
        """Additive soft boosts on min-max normalised scores.

        Scores are first mapped to [0, 1]; units inside the time window get
        ``+window_boost`` and, under recency intent, up to ``+recency_weight``
        for the newest unit. Additive (not multiplicative) so that a unit with
        zero lexical/semantic score can still be lifted by time alone.
        """
        if hint.window is None and not hint.recency:
            return scores
        adj = minmax(scores)
        if hint.window is not None:
            inside = np.array([in_window(u.timestamp, hint.window) for u in self.units])
            # a window covering every unit (or none) carries no information
            if 0 < inside.sum() < len(inside):
                adj = adj + cfg.window_boost * inside
        if hint.recency:
            ts = np.array([u.timestamp.timestamp() for u in self.units])
            adj = adj + cfg.recency_weight * minmax(ts)
        return adj

    def scores(self, query: str, cfg: SearchConfig, now: datetime | None = None) -> tuple[np.ndarray, TimeHint]:
        """Fused (and temporally adjusted) score for every unit."""
        if not self.units:
            return np.zeros(0), TimeHint()
        roles = cfg.index_roles
        if cfg.mode == "bm25":
            fused = minmax(self._bm25_scores(query, roles))
        elif cfg.mode == "dense":
            fused = minmax(self._dense_scores(query, roles))
        else:
            b = self._bm25_scores(query, roles)
            d = self._dense_scores(query, roles)
            if cfg.fusion == "rrf":
                fused = rrf([b, d], k=cfg.rrf_k)
            else:
                fused = cfg.alpha * minmax(d) + (1 - cfg.alpha) * minmax(b)
        hint = TimeHint()
        if cfg.temporal:
            hint = parse_time_hint(query, now or datetime.now())
            fused = self._temporal_adjust(fused, hint, cfg)
        return fused, hint

    # ---------------------------------------------------------------- search
    def search(
        self, query: str, k: int = 10, cfg: SearchConfig | None = None, now: datetime | None = None
    ) -> SearchResult:
        """Return the top-``k`` units and the full session ranking."""
        cfg = cfg or SearchConfig(mode="hybrid" if self.encoder else "bm25")
        scores, hint = self.scores(query, cfg, now)
        if scores.size == 0:
            return SearchResult([], [], hint)
        order = np.argsort(-scores, kind="stable")
        if cfg.rerank_top and self.reranker is not None:
            top = order[: cfg.rerank_top]
            ce = np.asarray(self.reranker.score(query, [self.units[i].text for i in top]), dtype=np.float64)
            # the top block is reordered by cross-encoder score; the rest of
            # the list keeps its first-stage order below it
            new_top = top[np.argsort(-ce, kind="stable")]
            order = np.concatenate([new_top, order[cfg.rerank_top:]])
            # synthesise monotone scores so session aggregation follows the new order
            scores = np.empty_like(scores)
            scores[order] = np.linspace(1.0, 0.0, len(order))
        hits = [Hit(self.units[i], float(scores[i])) for i in order[:k]]
        best: dict[str, float] = {}
        for i in order:
            sid = self.units[i].session_id
            if sid not in best:
                best[sid] = float(scores[i])
        sessions = sorted(best.items(), key=lambda kv: -kv[1])
        return SearchResult(hits, sessions, hint)
