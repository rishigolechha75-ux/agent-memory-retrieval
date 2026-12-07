"""Tune the temporal boost on a dev split, report on a held-out test split.

The questions are split 50/50 by a hash of the question id
(:func:`memret.evaluate.split_of`). Every (window_boost, recency_weight)
pair is scored on dev; the best by dev recall-all@5 (NDCG@10 breaks ties)
is then evaluated once on test, next to the same pipeline without time.
Choosing on test would report an optimistic number.

    python scripts/sweep_temporal.py   ->  reports/temporal_sweep.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from memret import metrics
from memret.data import DEFAULT_PATH, download, load_questions
from memret.dense import CachedEncoder, SentenceEncoder
from memret.evaluate import QueryCache, split_of
from memret.store import MemoryStore, SearchConfig

WINDOW = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)
RECENCY = (0.0, 0.02, 0.05, 0.15)


def score_question(store: MemoryStore, q, cfg: SearchConfig) -> tuple[float, float]:
    res = store.search(q.question, k=1, cfg=cfg, now=q.question_date)
    ranked = [s for s, _ in res.sessions]
    gold = set(q.answer_session_ids)
    return metrics.recall_all(ranked, gold, 5), metrics.ndcg(ranked, gold, 10)


def main() -> None:
    qs = [q for q in load_questions(download(DEFAULT_PATH)) if not q.is_abstention]
    enc = QueryCache(CachedEncoder(SentenceEncoder()))
    grid = list(itertools.product(WINDOW, RECENCY))
    dev_scores = {g: [] for g in grid}
    test_rows = []
    stores = {}
    for q in qs:
        store = MemoryStore(enc, "round")
        store.add_sessions(q.sessions)
        if split_of(q.question_id) == "dev":
            for wb, rw in grid:
                cfg = SearchConfig(mode="hybrid", temporal=True, window_boost=wb, recency_weight=rw)
                dev_scores[(wb, rw)].append(score_question(store, q, cfg))
        else:
            stores[q.question_id] = (store, q)

    def summary(rows):
        a = np.array(rows)
        return {"recall_all@5": round(float(a[:, 0].mean()), 4), "ndcg@10": round(float(a[:, 1].mean()), 4)}

    dev = {f"w={wb},r={rw}": summary(v) for (wb, rw), v in dev_scores.items()}
    best = max(grid, key=lambda g: (np.mean([x[0] for x in dev_scores[g]]), np.mean([x[1] for x in dev_scores[g]])))

    no_time, chosen, default = [], [], []
    for store, q in stores.values():
        no_time.append(score_question(store, q, SearchConfig(mode="hybrid")))
        chosen.append(score_question(store, q, SearchConfig(
            mode="hybrid", temporal=True, window_boost=best[0], recency_weight=best[1])))
        default.append(score_question(store, q, SearchConfig(mode="hybrid", temporal=True)))

    out = {
        "n_dev": len(dev_scores[grid[0]]),
        "n_test": len(no_time),
        "grid_dev": dev,
        "chosen": {"window_boost": best[0], "recency_weight": best[1]},
        "test": {
            "hybrid-rrf (no time)": summary(no_time),
            f"hybrid-rrf+time (tuned w={best[0]}, r={best[1]})": summary(chosen),
            "hybrid-rrf+time (default w=0.5, r=0.15)": summary(default),
        },
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/temporal_sweep.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["chosen"]), json.dumps(out["test"], indent=1))


if __name__ == "__main__":
    main()
