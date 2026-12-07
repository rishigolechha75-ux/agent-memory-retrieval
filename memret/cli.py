"""Command line: inspect retrieval on a single LongMemEval question.

    python -m memret.cli show --index 0 --mode hybrid --temporal
    python -m memret.cli show --qid gpt4_2655b836 --hashing

Prints the question, the gold evidence sessions and the top-k retrieved
sessions with a marker on the gold ones. Useful for reading failures.
"""

from __future__ import annotations

import argparse
import json

from .data import DEFAULT_PATH, download, question_from_raw
from .dense import CachedEncoder, HashingEncoder
from .store import MemoryStore, SearchConfig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="memret")
    sub = ap.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="retrieve for one question")
    show.add_argument("--data", default=str(DEFAULT_PATH))
    g = show.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, default=0)
    g.add_argument("--qid")
    show.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    show.add_argument("--granularity", default="round", choices=["session", "round", "turn"])
    show.add_argument("--temporal", action="store_true")
    show.add_argument("--k", type=int, default=5)
    show.add_argument("--hashing", action="store_true", help="model-free encoder")
    args = ap.parse_args(argv)

    with open(download(args.data)) as f:
        raw = json.load(f)
    item = next(x for x in raw if x["question_id"] == args.qid) if args.qid else raw[args.index]
    q = question_from_raw(item)

    if args.hashing:
        enc = HashingEncoder(512)
    else:
        from .dense import SentenceEncoder

        enc = CachedEncoder(SentenceEncoder())
    store = MemoryStore(enc, args.granularity)
    store.add_sessions(q.sessions)
    cfg = SearchConfig(mode=args.mode, temporal=args.temporal)
    res = store.search(q.question, k=args.k, cfg=cfg, now=q.question_date)

    gold = set(q.answer_session_ids)
    print(f"[{q.question_type}] {q.question}")
    print(f"asked {q.question_date:%Y-%m-%d}  answer: {q.answer}")
    print(f"time hint: {res.hint.rule}  window={res.hint.window}  recency={res.hint.recency}")
    print(f"gold sessions: {sorted(gold)}")
    for rank, (sid, score) in enumerate(res.sessions[: args.k], 1):
        mark = "*" if sid in gold else " "
        print(f"{rank:2d} {mark} {sid:30s} {score:.4f}")
    print("top units:")
    for h in res.hits[: args.k]:
        mark = "*" if h.unit.has_answer else " "
        snippet = h.unit.text.replace("\n", " ")[:110]
        print(f"  {mark} {h.unit.unit_id:32s} {snippet}")


if __name__ == "__main__":
    main()
