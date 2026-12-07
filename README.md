# agent-memory-retrieval

A long-term memory retrieval layer for chat assistants, built from components and
measured on the LongMemEval benchmark.

A user's past conversations are stored as timestamped memory units. When a new
question arrives, the layer has to find the old messages that hold the answer. It
combines a from-scratch BM25 index, dense embeddings max-pooled over individual
messages, reciprocal rank fusion, optional time-aware boosts and an optional
cross-encoder reranker. The package is `memret`. It ships a per-user HTTP API, an
inspection CLI and an evaluation harness. The harness scores every configuration
against gold evidence labels on all 470 answerable LongMemEval-S questions, and
needs no LLM and no API keys.

## Key results

LongMemEval-S (cleaned): 470 questions with evidence (30 abstention questions
excluded), each with a haystack of about 48 sessions. Session-level metrics:
`recall_all@5` means every gold evidence session is in the top 5. Encoder:
`BAAI/bge-small-en-v1.5` (max 256 tokens per message). Reranker:
`cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 20 rounds. CPU, Apple M5.
Source: `reports/results.json`.

| Configuration | Unit | Recall-any@5 | Recall-all@5 | Recall-all@10 | NDCG@10 | MRR | Round recall-all@10 | Search p50 (ms) |
|---|---|---|---|---|---|---|---|---|
| bm25-session (baseline) | session | 0.9745 | 0.8511 | 0.9064 | 0.9064 | 0.9174 | - | 0.10 |
| bm25-round | round | 0.9660 | 0.8383 | 0.9106 | 0.8988 | 0.9090 | 0.7894 | 0.18 |
| dense-round | round | 0.9851 | 0.9255 | 0.9660 | 0.9296 | 0.9283 | 0.8149 | 0.22 |
| dense-round-user-only | round | 0.9787 | 0.9149 | 0.9638 | 0.9270 | 0.9254 | 0.8000 | 0.18 |
| hybrid-convex (alpha 0.5) | round | 0.9830 | 0.9021 | 0.9702 | 0.9437 | 0.9444 | 0.8426 | 0.28 |
| hybrid-rrf | round | 0.9851 | 0.9170 | 0.9681 | 0.9438 | 0.9428 | 0.8532 | 0.27 |
| hybrid-rrf+time | round | 0.9894 | 0.9021 | 0.9596 | 0.9426 | 0.9485 | 0.8574 | 0.28 |
| **hybrid-rrf+rerank20** | round | 0.9851 | **0.9489** | **0.9702** | **0.9556** | **0.9538** | **0.8830** | 487.03 |

Search latency covers index search only. Query encoding with bge-small is a
separate 9.95 ms p50 for every config that uses dense retrieval. The reranker p95
is 634.75 ms.

Recall-all@5 by question type (`reports/by_type.png`):

| Configuration | knowledge-update (72) | multi-session (121) | single-assistant (56) | single-preference (30) | single-user (64) | temporal-reasoning (127) |
|---|---|---|---|---|---|---|
| bm25-session | 0.9722 | 0.7355 | 1.0 | 0.8667 | 1.0 | 0.748 |
| dense-round | 1.0 | 0.9008 | 1.0 | 0.9667 | 0.9844 | 0.8346 |
| dense-round-user-only | 0.9861 | 0.9008 | 0.9464 | 0.9667 | 0.9844 | 0.8268 |
| hybrid-rrf | 0.9861 | 0.876 | 1.0 | 0.9667 | 0.9844 | 0.8346 |
| hybrid-rrf+time | 0.9722 | 0.8678 | 1.0 | 0.9667 | 0.9844 | 0.7953 |
| hybrid-rrf+rerank20 | 1.0 | 0.9587 | 1.0 | 0.9333 | 0.9844 | 0.874 |

![overall](reports/overall.png)
![by type](reports/by_type.png)

What the numbers say:

- **Recall-any hides the hard part.** Every method finds *some* evidence session
  for at least 96.6% of questions. Finding *all* of them is where methods differ:
  from 0.8383 (BM25 over rounds) to 0.9489 (with reranking). Multi-session and
  temporal-reasoning questions carry almost all of the gap.
- **Dense beats BM25 on complete recall.** Recall-all@5 is 0.9255 vs 0.8511 for the
  BM25 baseline. Multi-session questions go from 0.7355 to 0.9008.
- **Fusion improves ranking quality but not recall-all@5 over dense alone.**
  Hybrid RRF has the better NDCG@10 (0.9438 vs 0.9296) and round-level recall
  (0.8532 vs 0.8149). Its session recall-all@5 is slightly lower (0.9170 vs 0.9255).
  RRF beat the min-max convex combination on recall-all@5 (0.9170 vs 0.9021).
- **The cross-encoder is the biggest single gain**: +0.0319 recall-all@5 over hybrid
  RRF. It costs about 487 ms per query on CPU, against well under 1 ms for search
  without it. It hurt one category, single-session-preference (0.9667 to 0.9333,
  one question of 30). That fits a model trained on web search (MS MARCO) rather
  than on implicit preferences.
- **Time-aware boosting did not help (negative result).** Regex time hints
  ("two weeks ago", "last Friday", "in February", "currently") fired on 102 of 470
  questions. With the default boost, recall-all@5 fell from 0.9170 to 0.9021. On the rules
  that point at a specific past date it fell further: "N units ago"
  from 0.4 to 0.2 (n = 15), weekday from 0.7143 to 0.4286 (n = 7)
  (`reports/time_rules.json`). The cause: temporal questions usually compare two
  events, and one of the evidence sessions lies outside the window. Boosting
  in-window units pushes that session below in-window distractors. A grid search
  on a hash-based dev split (223 questions) chose window boost 0.0 and recency
  weight 0.02, which is effectively off. On the held-out test split (247 questions)
  that equals no time handling: 0.8947 recall-all@5 vs 0.8866 with the default boost
  (`reports/temporal_sweep.json`). The API keeps time hints opt-in.
- **Indexing only user messages** costs 0.0106 recall-all@5 overall. Almost all of
  that loss is in single-session-assistant questions (1.0 to 0.9464), whose
  evidence is in what the assistant said.

## Architecture

```mermaid
flowchart LR
    A[Sessions: timestamped turns] --> B[split_units: rounds]
    B --> C[BM25 index<br/>sparse weight matrix]
    B --> D[Per-message embeddings<br/>bge-small, sha1 cache]
    Q[Query + time asked] --> C
    Q --> D
    C --> F[Fusion: RRF or convex]
    D -->|max over messages| F
    Q --> T[Time hint parser]
    T -.opt-in soft boost.-> F
    F --> R[Cross-encoder rerank top-N<br/>optional]
    R --> S[Rounds ranked]
    S -->|max over rounds| SS[Sessions ranked]
    SS --> E[Metrics vs gold evidence]
```

## How it works

1. **Units.** Each session is split into rounds: a user message plus the assistant
   replies that follow it. Session and single-turn granularity are also supported.
2. **Sparse retrieval.** `bm25.py` stores BM25 term weights in a SciPy CSR matrix,
   so scoring a query is one sparse matrix-vector product. The tokeniser
   lowercases, drops stop words and strips common suffixes.
3. **Dense retrieval.** Every message is embedded on its own, because a 256-token
   model cannot see a whole round. The round's score is its best message's cosine
   similarity. Embeddings live in a content-addressed cache, since haystacks share
   sessions (19,195 distinct sessions and 189,514 distinct messages behind 500
   haystacks).
4. **Fusion.** Reciprocal rank fusion, `sum 1/(60 + rank)`, or a min-max-normalised
   convex combination.
5. **Time hints (opt-in).** Rules map relative expressions to a date window or a
   recency flag, relative to when the question is asked. They are applied as
   additive boosts, never as filters.
6. **Rerank (opt-in).** A cross-encoder rescores the top N rounds.
7. **Sessions.** A session's score is the score of its best round.

## Tech stack

Python 3.11, NumPy, SciPy (sparse BM25), sentence-transformers / PyTorch (bge-small
bi-encoder, MiniLM cross-encoder), FastAPI + Pydantic, Matplotlib, pytest, Docker,
GitHub Actions.

## Setup

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu   # Linux; on macOS plain `torch==2.5.1`
uv pip install -r requirements-dev.txt
```

The dataset is downloaded on first use to `data/` (277 MB):
[xiaowu0162/longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned),
MIT licence, from Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term
Interactive Memory* (ICLR 2025). Models are pulled from the Hugging Face Hub:
bge-small-en-v1.5 (MIT) and ms-marco-MiniLM-L-6-v2 (Apache-2.0). If Hub downloads
stall, set `HF_HUB_DISABLE_XET=1`.

## Run

```bash
# 1. embed every distinct message once (cached in cache/; resumable)
PYTHONPATH=. python scripts/embed_corpus.py
# 2. benchmark all configurations (add --rerank 20 for the cross-encoder)
PYTHONPATH=. python scripts/run_eval.py --rerank 20
# 3. tune time boosts on dev, report on test
PYTHONPATH=. python scripts/sweep_temporal.py
# 4. charts
python scripts/make_charts.py
# quick run with no model download
PYTHONPATH=. python scripts/run_eval.py --limit 50 --hashing --out /tmp/smoke

# look at one question: gold vs retrieved
python -m memret.cli show --qid gpt4_2655b836 --mode hybrid

# HTTP API
uvicorn memret.api:app --port 8000
curl -X POST localhost:8000/users/alice/sessions -H 'content-type: application/json' -d '{
  "sessions": [{"session_id": "s1", "timestamp": "2023-02-14T09:00:00",
    "turns": [{"role": "user", "content": "I adopted a golden retriever named Max."}]}]}'
curl -X POST localhost:8000/users/alice/search -H 'content-type: application/json' \
  -d '{"query": "what is my dog called?", "k": 3}'
```

API endpoints: `POST /users/{id}/sessions`, `POST /users/{id}/search` (fields:
`query`, `k`, `mode` = bm25 | dense | hybrid, `temporal`, `rerank_top`, `now`),
`GET /users/{id}/stats`, `DELETE /users/{id}`, `GET /health`. Set
`MEMRET_ENCODER=hashing` to run without any model, and `MEMRET_RERANK=1` to load
the reranker.

Docker:

```bash
docker build -t memret .
docker run -p 8000:8000 -e MEMRET_ENCODER=hashing memret
```

## Test

```bash
python -m pytest
```

44 tests: tokeniser, BM25, unit splitting, encoders and cache, time-hint rules
(including "May" as a modal verb), RRF ties, every mode x granularity on a synthetic
haystack, incremental vs bulk indexing, reranking order, metrics, the evaluation
harness and the HTTP API (validation, 404/409, user isolation). Tests use the
model-free hashing encoder, so CI downloads no models. CI also builds the Docker
image and smoke-tests the container.

## Project structure

```
memret/
  data.py        sessions, units, LongMemEval loader
  text.py        tokeniser + stemmer
  bm25.py        sparse BM25 index
  dense.py       bge / hashing encoders, embedding cache
  temporal.py    time-expression rules
  store.py       MemoryStore: fusion, time boosts, rerank, session ranking
  rerank.py      cross-encoder
  metrics.py     recall_any/all, NDCG, MRR
  evaluate.py    benchmark harness, dev/test split
  api.py         FastAPI service
  cli.py         inspect one question
scripts/         embed_corpus, run_eval, sweep_temporal, make_charts
reports/         results.json, per_question.jsonl, time_rules.json, temporal_sweep.json, charts
tests/
```

## Limitations

- **Retrieval only.** This measures whether the evidence is found, not whether an
  LLM then answers correctly. End-to-end QA accuracy needs a reader model and a
  judge.
- **Small haystacks.** LongMemEval-S has about 48 sessions per question. The `_m`
  variant (about 500 sessions, 2.7 GB) would separate methods more clearly but was
  not run.
- **Truncation.** Messages longer than 256 tokens are truncated for the bi-encoder,
  and rounds are truncated to 384 tokens for the cross-encoder. Long assistant
  replies lose their tails.
- **English-only rules.** The time parser is a set of English regexes. It does not
  understand absolute dates ("March 15th") or event-relative expressions ("after
  my first service").
- **In-memory API.** Stores are lost on restart. There is no auth and no
  persistence, and a global lock serialises writes and searches.
- **Single run, no confidence intervals.** With 470 questions, one question is
  0.0021 of recall. Differences under about 0.01 between configurations should
  not be read as real.
- **Slow embedding on the dev machine.** The one-time embedding of 189,514
  messages ran for many hours on CPU under background scheduling. On MPS (the
  Apple GPU) it was slower still.

## Licence

MIT. See `LICENSE`.
