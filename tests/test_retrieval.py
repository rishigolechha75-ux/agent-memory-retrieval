from datetime import datetime

import numpy as np
import pytest

from memret import metrics
from memret.dense import CachedEncoder, HashingEncoder
from memret.store import MemoryStore, SearchConfig, minmax, rrf
from memret.temporal import parse_time_hint

NOW = datetime(2023, 4, 10, 12, 0)  # a Monday


# ------------------------------------------------------------------ dense
def test_hashing_encoder_normalised_and_deterministic():
    enc = HashingEncoder(64)
    a = enc.encode(["dog named max", "dog named max", ""])
    assert a.shape == (3, 64)
    assert np.allclose(np.linalg.norm(a[:2], axis=1), 1.0)
    assert np.allclose(a[0], a[1])
    assert np.allclose(a[2], 0.0)


def test_cached_encoder_roundtrip(tmp_path):
    inner = HashingEncoder(32)
    enc = CachedEncoder(inner, tmp_path)
    first = enc.encode(["alpha", "beta", "alpha"])
    assert enc.misses == 2
    enc.save()
    again = CachedEncoder(inner, tmp_path)
    second = again.encode(["beta", "alpha"])
    assert again.misses == 0
    assert np.allclose(second, first[[1, 0]])
    assert again.encode([]).shape == (0, 32)


# ------------------------------------------------------------------ temporal
@pytest.mark.parametrize(
    "query,lo,hi",
    [
        ("What did I buy two weeks ago?", datetime(2023, 3, 23), datetime(2023, 3, 31)),
        ("what did I cook 3 days ago", datetime(2023, 4, 5), datetime(2023, 4, 10)),
        ("Where did I go last Saturday?", datetime(2023, 4, 7), datetime(2023, 4, 11)),
        ("What happened in February?", datetime(2023, 1, 28), datetime(2023, 3, 12)),
        ("Which concert did I attend in May?", datetime(2022, 4, 28), datetime(2022, 6, 12)),
    ],
)
def test_time_windows(query, lo, hi):
    h = parse_time_hint(query, NOW)
    assert h.window is not None
    assert h.window[0] <= h.window[1]
    # the window must lie inside the expected span and be non-trivial
    assert lo <= h.window[0] and h.window[1] <= hi


def test_last_saturday_points_at_saturday():
    h = parse_time_hint("Where did I go last Saturday?", NOW)
    assert h.window[0] <= datetime(2023, 4, 8, 12) <= h.window[1]


def test_recency_and_no_hint():
    assert parse_time_hint("What is my current job title?", NOW).recency
    h = parse_time_hint("What is the name of my dog?", NOW)
    assert h.window is None and not h.recency and h.rule is None
    # "may" as a modal verb must not trigger a month window
    assert parse_time_hint("May I ask what my dog's name is?", NOW).window is None


# ------------------------------------------------------------------ fusion
def test_rrf_prefers_items_ranked_well_by_both():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    fused = rrf([a, b], k=60)
    assert np.argmax(fused) == 1


def test_rrf_ties_share_rank():
    fused = rrf([np.array([1.0, 1.0, 0.0])], k=0)
    assert fused[0] == fused[1] == 1.0


def test_minmax_constant():
    assert np.all(minmax(np.array([2.0, 2.0])) == 0)


def test_config_validation():
    with pytest.raises(ValueError):
        SearchConfig(mode="magic")
    with pytest.raises(ValueError):
        SearchConfig(fusion="sum")


# ------------------------------------------------------------------ store
@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
@pytest.mark.parametrize("gran", ["session", "round", "turn"])
def test_store_finds_evidence(haystack, mode, gran):
    store = MemoryStore(HashingEncoder(256), granularity=gran)
    store.add_sessions(haystack)
    res = store.search("my dog Max", k=5, cfg=SearchConfig(mode=mode), now=NOW)
    top2 = {sid for sid, _ in res.sessions[:2]}
    assert top2 == {"s2", "s4"}
    assert len(res.sessions) == 4
    assert res.hits[0].unit.session_id in {"s2", "s4"}


def test_store_empty_and_no_encoder(haystack):
    store = MemoryStore(None)
    assert store.search("anything").sessions == []
    store.add_sessions(haystack)
    assert store.search("banana bread").sessions[0][0] == "s1"
    with pytest.raises(RuntimeError):
        store.search("banana", cfg=SearchConfig(mode="dense"))


def test_incremental_add_matches_bulk(haystack):
    enc = HashingEncoder(128)
    bulk = MemoryStore(enc)
    bulk.add_sessions(haystack)
    inc = MemoryStore(enc)
    for s in haystack:
        inc.add_sessions([s])
    cfg = SearchConfig(mode="hybrid")
    a = bulk.search("Kyoto trip in April", cfg=cfg, now=NOW).sessions
    b = inc.search("Kyoto trip in April", cfg=cfg, now=NOW).sessions
    assert [s for s, _ in a] == [s for s, _ in b]


def test_user_only_indexing_ignores_assistant_text(haystack):
    store = MemoryStore(HashingEncoder(128))
    store.add_sessions(haystack)
    cfg = SearchConfig(mode="bm25", index_roles=("user",))
    scores, _ = store.scores("parvovirus distemper", cfg)
    assert np.all(scores == 0)  # those words only appear in an assistant reply


def test_temporal_boost_reorders_ties(haystack):
    store = MemoryStore(HashingEncoder(128))
    store.add_sessions(haystack)
    q = "What did I talk about with you in February?"
    plain = store.search(q, cfg=SearchConfig(mode="bm25"), now=NOW)
    timed = store.search(q, cfg=SearchConfig(mode="bm25", temporal=True), now=NOW)
    assert timed.hint.rule == "month"
    assert timed.sessions[0][0] == "s2"  # the only February session
    assert plain.hint.window is None


def test_recency_prior_prefers_newer(haystack):
    store = MemoryStore(HashingEncoder(128))
    store.add_sessions(haystack)
    q = "what is my dog Max doing currently"
    res = store.search(q, cfg=SearchConfig(mode="bm25", temporal=True, recency_weight=5.0), now=NOW)
    assert res.hint.recency
    assert res.sessions[0][0] == "s4"


class _ReverseReranker:
    """Fake reranker: prefers the shortest text."""

    def score(self, query, passages):
        return [-len(p) for p in passages]


def test_rerank_reorders_top_block(haystack):
    store = MemoryStore(HashingEncoder(128), reranker=_ReverseReranker())
    store.add_sessions(haystack)
    cfg = SearchConfig(mode="bm25", rerank_top=3)
    res = store.search("dog Max", k=10, cfg=cfg, now=NOW)
    lens = [len(h.unit.text) for h in res.hits[:3]]
    assert lens == sorted(lens)
    assert len(res.hits) == len(store)


# ------------------------------------------------------------------ metrics
def test_metrics():
    ranked = ["a", "b", "c", "d"]
    rel = {"b", "d"}
    assert metrics.recall_any(ranked, rel, 1) == 0
    assert metrics.recall_any(ranked, rel, 2) == 1
    assert metrics.recall_all(ranked, rel, 2) == 0
    assert metrics.recall_all(ranked, rel, 4) == 1
    assert metrics.recall_frac(ranked, rel, 2) == 0.5
    assert metrics.mrr(ranked, rel) == 0.5
    assert metrics.ndcg(["b", "d"], rel, 2) == pytest.approx(1.0)
    assert 0 < metrics.ndcg(ranked, rel, 4) < 1
    assert metrics.recall_all(ranked, set(), 1) == 1.0
    assert metrics.mrr(ranked, {"z"}) == 0.0


# ------------------------------------------------------------------ evaluation
def test_evaluate_question_and_aggregate(question):
    from memret.evaluate import QueryCache, aggregate, default_specs, evaluate_question

    specs = default_specs()
    enc = QueryCache(HashingEncoder(256))
    runs = evaluate_question(question, specs, enc)
    assert set(runs) == {s.name for s in specs}
    for m in runs.values():
        assert 0 <= m["s_recall_all@5"] <= 1
        assert m["s_recall_any@10"] == 1.0  # only 4 sessions in the haystack
    assert "u_recall_all@10" in runs["bm25-round"]
    assert "u_recall_all@10" not in runs["bm25-session"]
    agg = aggregate([{"question_type": "multi-session", "runs": runs}], specs)
    assert agg["hybrid-rrf"]["overall"]["n"] == 1
    assert "multi-session" in agg["hybrid-rrf"]["by_type"]
