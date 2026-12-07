"""Run the LongMemEval-S retrieval benchmark and write reports/.

    python scripts/run_eval.py                    # all configs except rerank
    python scripts/run_eval.py --rerank 20        # add cross-encoder on top-20 rounds
    python scripts/run_eval.py --limit 50 --hashing   # quick smoke run, no model

Outputs:
    reports/results.json        aggregate metrics per config and question type
    reports/per_question.jsonl  every question x config
    reports/time_rules.json     which temporal rules fired and their effect
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

from memret.data import DEFAULT_PATH, download, load_questions
from memret.dense import CachedEncoder, HashingEncoder, SentenceEncoder
from memret.evaluate import QueryCache, aggregate, default_specs, evaluate_question


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rerank", type=int, default=0, help="rerank top-N rounds with a cross-encoder")
    ap.add_argument("--hashing", action="store_true", help="use the model-free hashing encoder")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    questions = [q for q in load_questions(download(args.data), args.limit) if not q.is_abstention]
    inner = HashingEncoder(512) if args.hashing else SentenceEncoder()
    cached = CachedEncoder(inner)
    encoder = QueryCache(cached)
    reranker = None
    if args.rerank:
        from memret.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    specs = default_specs(with_rerank=bool(args.rerank), rerank_top=args.rerank or 20)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_q = []
    start = time.time()
    with open(out / "per_question.jsonl", "w") as f:
        for i, q in enumerate(questions):
            runs = evaluate_question(q, specs, encoder, reranker)
            row = {"question_id": q.question_id, "question_type": q.question_type,
                   "n_gold_sessions": len(q.answer_session_ids), "runs": runs}
            per_q.append(row)
            f.write(json.dumps(row) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(questions)}  {time.time() - start:.0f}s", flush=True)
    if cached.misses:
        cached.save()

    results = {
        "dataset": "LongMemEval-S (cleaned), xiaowu0162/longmemeval-cleaned, MIT",
        "n_questions": len(per_q),
        "encoder": inner.name,
        "reranker": getattr(reranker, "name", None),
        "machine": f"{platform.system()} {platform.machine()}",
        "wall_seconds": round(time.time() - start, 1),
        "configs": aggregate(per_q, specs),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    # effect of temporal rules, split by which rule fired
    base, timed = "hybrid-rrf", "hybrid-rrf+time"
    rules = Counter(r["runs"][timed]["time_rule"] for r in per_q)
    effect = {}
    for rule in rules:
        rows = [r for r in per_q if r["runs"][timed]["time_rule"] == rule]
        effect[str(rule)] = {
            "n": len(rows),
            "by_type": dict(Counter(r["question_type"] for r in rows)),
            f"{base} s_recall_all@5": round(sum(r["runs"][base]["s_recall_all@5"] for r in rows) / len(rows), 4),
            f"{timed} s_recall_all@5": round(sum(r["runs"][timed]["s_recall_all@5"] for r in rows) / len(rows), 4),
        }
    (out / "time_rules.json").write_text(json.dumps(effect, indent=2))
    for name, r in results["configs"].items():
        o = r["overall"]
        print(f"{name:32s} R_all@5={o['s_recall_all@5']:.4f} R_any@5={o['s_recall_any@5']:.4f} "
              f"NDCG@10={o['s_ndcg@10']:.4f} p50={o['latency_p50_ms']:.1f}ms")


if __name__ == "__main__":
    main()
