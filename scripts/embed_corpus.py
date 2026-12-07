"""Pre-compute dense embeddings for every distinct LongMemEval turn.

Run once (about 30-40 minutes on a laptop CPU); evaluation then reads the
cache in cache/emb-<model>.npz. Safe to interrupt: progress is checkpointed.

    python scripts/embed_corpus.py --data data/longmemeval_s_cleaned.json
"""

from __future__ import annotations

import argparse
import time

from memret.data import DEFAULT_PATH, download, iter_unique_sessions, load_questions
from memret.dense import CachedEncoder, SentenceEncoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()

    path = download(args.data)
    questions = load_questions(path)
    texts = sorted({t.content for s in iter_unique_sessions(questions) for t in s.turns if t.content.strip()})
    enc = CachedEncoder(SentenceEncoder(args.model))
    todo = [t for t in texts if __import__("memret.dense", fromlist=["text_key"]).text_key(t) not in enc.store]
    print(f"{len(texts)} distinct turns, {len(todo)} to embed")
    start = time.time()
    for i in range(0, len(todo), args.chunk):
        enc.encode(todo[i : i + args.chunk])
        enc.save()
        done = i + len(todo[i : i + args.chunk])
        rate = done / (time.time() - start)
        print(f"{done}/{len(todo)}  {rate:.1f} texts/s  eta {(len(todo) - done) / rate / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
