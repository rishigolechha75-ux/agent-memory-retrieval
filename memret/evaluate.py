"""LongMemEval retrieval evaluation harness.

For every non-abstention question the harness builds a fresh
:class:`MemoryStore` from that question's haystack (~48 sessions, ~250
rounds), runs each retrieval configuration, and scores the ranking against
the gold evidence:

* session level: ``answer_session_ids`` (recall_any/all@k, NDCG@10, MRR)
* round level: rounds containing a ``has_answer`` turn (recall_all@k)

Abstention questions (``*_abs``) have no evidence by design and are
skipped, following the LongMemEval paper's retrieval evaluation.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from . import metrics
from .data import Question
from .store import MemoryStore, SearchConfig

KS = (1, 3, 5, 10)


@dataclass
class RunSpec:
    name: str
    granularity: str
    cfg: SearchConfig


def default_specs(
    with_rerank: bool = False, rerank_top: int = 20, window_boost: float = 0.5, recency_weight: float = 0.15
) -> list[RunSpec]:
    specs = [
        RunSpec("bm25-session", "session", SearchConfig(mode="bm25")),
        RunSpec("bm25-round", "round", SearchConfig(mode="bm25")),
        RunSpec("dense-round", "round", SearchConfig(mode="dense")),
        RunSpec("dense-round-user-only", "round", SearchConfig(mode="dense", index_roles=("user",))),
        RunSpec("hybrid-convex", "round", SearchConfig(mode="hybrid", fusion="convex", alpha=0.5)),
        RunSpec("hybrid-rrf", "round", SearchConfig(mode="hybrid", fusion="rrf")),
        RunSpec("hybrid-rrf+time", "round", SearchConfig(
            mode="hybrid", fusion="rrf", temporal=True, window_boost=window_boost, recency_weight=recency_weight)),
    ]
    if with_rerank:
        specs.append(
            RunSpec(
                f"hybrid-rrf+rerank{rerank_top}",
                "round",
                SearchConfig(mode="hybrid", fusion="rrf", rerank_top=rerank_top),
            )
        )
    return specs


class QueryCache:
    """Wrap an encoder so repeated query encodings across configs are free."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self._q: dict[str, np.ndarray] = {}

    def encode(self, texts, is_query=False):
        if not is_query:
            return self.inner.encode(texts)
        missing = [t for t in texts if t not in self._q]
        if missing:
            for t, v in zip(missing, self.inner.encode(missing, is_query=True)):
                self._q[t] = v
        return np.stack([self._q[t] for t in texts])


def evaluate_question(q: Question, specs: list[RunSpec], encoder, reranker=None) -> dict:
    """Run every spec on one question; returns {spec_name: metrics dict}."""
    gold_sessions = set(q.answer_session_ids)
    stores: dict[str, MemoryStore] = {}
    out: dict[str, dict] = {}
    # Encode the query once up front and time it separately, so per-config
    # latency is index search only and configs are compared fairly.
    encode_ms = 0.0
    if encoder is not None:
        t0 = time.perf_counter()
        encoder.encode([q.question], is_query=True)
        encode_ms = (time.perf_counter() - t0) * 1000
    for spec in specs:
        if spec.granularity not in stores:
            stores[spec.granularity] = MemoryStore(encoder, spec.granularity, reranker)
            stores[spec.granularity].add_sessions(q.sessions)
        store = stores[spec.granularity]
        store.prepare(spec.cfg.index_roles)  # index build is not query latency
        t0 = time.perf_counter()
        res = store.search(q.question, k=len(store), cfg=spec.cfg, now=q.question_date)
        latency_ms = (time.perf_counter() - t0) * 1000
        ranked_sessions = [sid for sid, _ in res.sessions]
        m = {"latency_ms": latency_ms, "time_rule": res.hint.rule}
        if spec.cfg.mode != "bm25":
            m["encode_ms"] = encode_ms
        for k in KS:
            m[f"s_recall_any@{k}"] = metrics.recall_any(ranked_sessions, gold_sessions, k)
            m[f"s_recall_all@{k}"] = metrics.recall_all(ranked_sessions, gold_sessions, k)
        m["s_ndcg@10"] = metrics.ndcg(ranked_sessions, gold_sessions, 10)
        m["s_mrr"] = metrics.mrr(ranked_sessions, gold_sessions)
        if spec.granularity != "session":
            gold_units = {u.unit_id for u in store.units if u.has_answer}
            if gold_units:
                ranked_units = [h.unit.unit_id for h in res.hits]
                for k in (5, 10, 20):
                    m[f"u_recall_all@{k}"] = metrics.recall_all(ranked_units, gold_units, k)
                m["u_ndcg@10"] = metrics.ndcg(ranked_units, gold_units, 10)
        out[spec.name] = m
    return out


def split_of(question_id: str) -> str:
    """Deterministic 50/50 dev/test split by hashing the question id."""
    import hashlib

    return "dev" if int(hashlib.md5(question_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def aggregate(per_question: list[dict], specs: list[RunSpec]) -> dict:
    """Mean metrics overall and per question type, plus latency percentiles."""
    result: dict = {}
    for spec in specs:
        rows = [(pq["question_type"], pq["runs"][spec.name]) for pq in per_question]
        overall = _mean_rows([r for _, r in rows])
        lat = np.array([r["latency_ms"] for _, r in rows])
        overall["latency_p50_ms"] = float(np.percentile(lat, 50))
        overall["latency_p95_ms"] = float(np.percentile(lat, 95))
        enc = [r["encode_ms"] for _, r in rows if "encode_ms" in r]
        if enc:
            overall["query_encode_p50_ms"] = float(np.percentile(enc, 50))
        by_type = defaultdict(list)
        for t, r in rows:
            by_type[t].append(r)
        result[spec.name] = {
            "granularity": spec.granularity,
            "config": asdict(spec.cfg),
            "overall": overall,
            "by_type": {t: _mean_rows(rs) for t, rs in sorted(by_type.items())},
        }
    return result


def _mean_rows(rows: list[dict]) -> dict:
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, float) and k not in ("latency_ms", "encode_ms")})
    out = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        out[k] = round(float(np.mean(vals)), 4)
        if k.startswith("u_"):
            out[f"n_{k}"] = len(vals)
    return out
