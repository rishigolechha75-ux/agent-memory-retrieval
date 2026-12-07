# Walkthrough

This document explains the project end to end so you can defend every line of it.

## 1. The problem and why it matters

A chat assistant that talks to the same person for months builds up a long history:
hundreds of sessions and tens of thousands of messages. When the person asks
"what was the name of the restaurant I liked last month?", the assistant has to find
the right one or two old messages and put them in the model's context. The model's
context window is too small, and too expensive, to hold the whole history on every
turn. So this is a retrieval problem: given a question and a timestamped history,
return the few pieces of history that contain the evidence.

It is harder than ordinary document search for four reasons:

1. **Evidence is scattered.** "How many weddings did I attend this year?" needs
   every session where a wedding came up. Finding one of them is not enough.
2. **Most text is noise.** Assistant replies are long and generic. The fact is
   usually one sentence the user said in passing ("by the way, I just got my car
   serviced on March 15th").
3. **Time matters.** "Two weeks ago", "my current job", "which happened first".
   Embeddings do not know the date a message was written.
4. **Knowledge changes.** The user moved house. Both the old and the new address
   are in memory, and the question asks for the current one.

LongMemEval (Wu et al., ICLR 2025) is a benchmark built around exactly these
failure modes. Each of its 500 questions comes with a haystack of about 50 sessions
(about 115k tokens), the ids of the sessions that hold the evidence, and a flag on
each evidence turn. That lets us score retrieval on its own, without any LLM.

## 2. Architecture and data flow

```
LongMemEval JSON ──► data.py ──► Session(turns, timestamp)
                                   │ split_units(granularity)
                                   ▼
                               MemoryUnit (round = user msg + assistant reply)
                                   │
            ┌──────────────────────┼─────────────────────────┐
            ▼                      ▼                         ▼
     bm25.py: sparse        dense.py: one embedding    timestamps
     BM25 matrix over       per message (part),        kept on unit
     unit text              cached on disk by sha1
            │                      │ max over parts
            ▼                      ▼
        BM25 scores           cosine scores
            └────────► store.py: fusion (RRF or convex) ◄──── temporal.py hint
                                   │  (soft boosts, opt-in)
                                   ▼
                       optional rerank.py (cross-encoder, top-N)
                                   │
                                   ▼
                    units ranked ─► sessions ranked (max over units)
                                   │
              evaluate.py: recall-any/all@k, NDCG, MRR vs gold ids
```

At serving time, `api.py` keeps one `MemoryStore` per user id. At evaluation time,
`evaluate.py` builds a new store for each question from that question's haystack.

## 3. File-by-file tour

| File | What it does | What to look at |
|---|---|---|
| `memret/data.py` | Dataclasses `Turn`, `Session`, `MemoryUnit`, `Question`; LongMemEval loader and downloader; `split_units` | How a *round* is formed: a new unit starts at every user turn. `parts` keeps messages separate for the dense model. |
| `memret/text.py` | Tokeniser: lowercase, stop words, small suffix stemmer | Why stemming matters for BM25 ("puppies" vs "puppy") |
| `memret/bm25.py` | BM25 as a sparse matrix of precomputed term weights; a query is one sparse mat-vec | The weight formula in the module docstring; the Lucene idf variant `log(1 + (N - df + .5)/(df + .5))`, which is never negative |
| `memret/dense.py` | `SentenceEncoder` (bge-small), `HashingEncoder` (no model, for tests), `CachedEncoder` (content-addressed `.npz` cache) | The bge *query prefix*: bge models are trained with an instruction on the query side only |
| `memret/temporal.py` | Regex rules that turn "two weeks ago", "last Friday", "in February", "currently" into a date window or a recency flag | Why the hints are soft boosts and not filters |
| `memret/store.py` | `MemoryStore`: ingest, score, fuse, apply time boosts, rerank, aggregate to sessions | `rrf()`, `_dense_scores()` (max-pool with `np.maximum.at`), `_temporal_adjust()` |
| `memret/rerank.py` | Cross-encoder wrapper | The cost: one forward pass per candidate |
| `memret/metrics.py` | recall_any, recall_all, recall_frac, NDCG, MRR | Why recall_all is the headline metric |
| `memret/evaluate.py` | Runs every config on every question; aggregates by question type; dev/test split | Query encoding is timed separately from index search |
| `memret/api.py` | FastAPI: add sessions, search, stats, forget, per user | Duplicate-session check (409), user isolation |
| `memret/cli.py` | `show` one question: gold vs retrieved, with markers | Use it to read failures |
| `scripts/embed_corpus.py` | Embeds all 189,514 distinct messages once, with checkpoints | |
| `scripts/run_eval.py` | Main benchmark, writes `reports/results.json` | |
| `scripts/sweep_temporal.py` | Tunes the time boost on dev, reports on test | |
| `scripts/make_charts.py` | PNG charts from the JSON | |

## 4. Key design decisions and trade-offs

**Round granularity, with max-pooling over messages.** A whole session is too long
for a 256-token embedding model (it would only see the first few messages), and one
message alone loses the question/answer context. A round (user message plus the
reply) is the unit that gets ranked, but the dense model embeds each message
separately, and the round's score is the best message score. The alternatives are
sliding-window chunks (arbitrary boundaries) or LLM-written summaries per session
(more accurate but needs an LLM at write time, which is what the LongMemEval paper's
"fact-augmented keys" do).

**BM25 over unit text, dense over messages.** BM25 is good at rare exact tokens
(names, brands, "Crash Course") and needs no model. Dense retrieval handles
paraphrase ("my dog" vs "golden retriever puppy"). They fail on different questions,
which is why fusion helps NDCG.

**Reciprocal rank fusion (RRF) as the default.** BM25 scores are unbounded and
cosine scores sit in a narrow band (0.6-0.9 for bge), so adding them directly is
meaningless. You can either normalise (min-max, then a convex combination with a
weight to tune) or throw scores away and fuse ranks: `sum 1/(k + rank)`. RRF has one
parameter (k = 60, from Cormack et al. 2009) that rarely needs tuning. Both are
implemented and measured.

**Time as a soft boost, opt-in, and measured to be unhelpful here.** A hard date
filter would make every parsing error unrecoverable. The boost is additive on
min-max-normalised scores, so a unit with zero text match can still be lifted by
time alone. The sweep showed that even the soft boost lowers recall-all@5, because
temporal questions usually need two sessions: the one inside the window and an
older one outside it. See section 5.

**Per-user in-memory stores.** BM25 is rebuilt when sessions are added (a few ms at
about 500 units per user). Embeddings are appended. This is the right shape for a
memory layer, since every query is scoped to one user. A production version would
persist each user's units and vectors (SQLite plus a `.npy` file, or Postgres with
pgvector) and add an approximate-nearest-neighbour index only once a single user has
more than about 100k units. Exact dot product over 500 vectors takes microseconds.

**CPU for embeddings.** On the dev machine, MPS (the Apple GPU) was about 70 times
slower than CPU for this small model, because variable-length batches force kernel
recompiles. The embedding job was CPU-bound and took many hours under background
scheduling. The cache means it only runs once.

**Hashing encoder for tests.** Unit tests and CI must not download a model. The
hashing encoder (signed feature hashing of unigrams and bigrams) is deterministic
and exercises every code path that the real encoder does.

## 5. How the evaluation works and how to read it

- Abstention questions (`*_abs`, 30 of 500) have no evidence, so 470 questions
  are scored.
- **Session level**: is every gold session in the top k? (`recall_all@k`). This
  is the number that matters for answering, because a multi-session question
  answered from half its evidence is answered wrong. `recall_any@k` is the
  lenient version. NDCG@10 rewards putting gold sessions higher.
- **Round level**: `u_recall_all@k` asks whether every round containing an
  evidence turn is in the top k rounds. This matters if you put rounds, rather
  than whole sessions, into the LLM context.
- Question types tell you *where* it fails. Single-session types are close to
  solved. Multi-session and temporal-reasoning are the hard ones.
- `reports/time_rules.json` breaks the time-boost effect down by the rule that
  fired. `reports/temporal_sweep.json` holds the dev grid and the held-out test
  numbers.
- Latency is index search only. Query encoding is reported separately
  (`query_encode_p50_ms`), because it is the same for every dense config.

When reading the numbers, remember that a 50-session haystack is small: random
ranking already gets recall_any@5 of about 10% per gold session. The paper's
`_m` variant (500 sessions) is where the gaps between methods grow. Run it by
pointing `--data` at `longmemeval_m_cleaned.json`. It is 2.7 GB and the embedding
cost grows with it.

## 6. Interview questions

1. **Why not put the whole history in the context window?** Cost and accuracy.
   A 115k-token history on every turn is slow and expensive, and the LongMemEval
   paper shows that long-context models lose accuracy as the history grows
   ("lost in the middle"). Retrieval keeps the prompt short and focused.
2. **What does BM25 compute?** A sum over query terms of idf(t) multiplied by a
   saturating term-frequency function that is normalised by document length.
   k1 controls saturation, b controls the length penalty.
3. **Why store BM25 as a sparse matrix of weights?** All the work moves to index
   time, so a query is one sparse matrix-vector product. The cost is a re-index
   when documents change. Lucene makes the same trade.
4. **Why RRF instead of adding scores?** The scores are on incompatible scales.
   RRF only uses ranks, so it is scale-free and robust, with one parameter.
5. **What is the bge query prefix?** bge was trained with an instruction prepended
   to queries but not to passages (asymmetric retrieval). Leaving it out lowers
   quality.
6. **Bi-encoder vs cross-encoder?** A bi-encoder embeds query and passage separately,
   so passages are pre-computed and search is a dot product. A cross-encoder reads
   both together and is more accurate per pair, but needs a forward pass per pair,
   so it is used only to rerank the top N.
7. **Why recall_all and not just recall@k?** Multi-session questions need every
   piece of evidence. Recall_any hides the failure where retrieval finds one
   wedding out of three.
8. **Why did the time boost not help?** Temporal questions are usually comparisons
   ("how many days between X and Y") whose evidence spans the window boundary.
   Boosting in-window units pushes the out-of-window evidence below in-window
   distractors. The tuning on the dev split picked "no window boost".
9. **How do you avoid overfitting when tuning?** Use a fixed, hash-based dev/test
   split. Tune on dev, report test once.
10. **Why max-pool message scores into a round?** Evidence is usually one sentence
    in one message. Averaging dilutes it with the long generic assistant reply.
11. **How would you handle knowledge updates ("current address")?** Retrieve both
    old and new, return them with timestamps, and let the reader model resolve
    them. Or, at write time, extract facts with keys and supersede older values
    (Mem0/Zep-style memory). Recency boosting at retrieval time is the weak
    version of this, and it did not help here.
12. **How does this scale to millions of users?** Each user's store is small and
    independent, so it shards trivially by user id. Persist units and vectors per
    user. Use an ANN index only when a single user is large. Embed new sessions
    asynchronously from a queue.
13. **What is the user-only ablation telling you?** Indexing only user messages loses
    the single-session-assistant questions ("what did you recommend…"), because the
    evidence is in the assistant's turn. Recall there dropped from 1.0 to 0.9464.
14. **Why is the embedding cache keyed by content hash?** Haystacks overlap across
    questions (19,195 distinct sessions behind 500 haystacks), so content addressing
    deduplicates for free and stays correct if ids change.
15. **What would you do next?** Write-time fact extraction with a small local LLM
    (the paper's key expansion), a temporal model trained to resolve events instead
    of regexes, and an end-to-end QA accuracy evaluation with a reader model.

## 7. Concepts to study further

- LongMemEval paper: Wu et al., "LongMemEval: Benchmarking Chat Assistants on
  Long-Term Interactive Memory" — https://arxiv.org/abs/2410.10813
- BM25: Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and
  Beyond" (2009) — https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf
- Reciprocal rank fusion: Cormack, Clarke and Büttcher (SIGIR 2009) —
  https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
- bge embeddings: Xiao et al., "C-Pack" — https://arxiv.org/abs/2309.07597
- Cross-encoders and Sentence-BERT: Reimers and Gurevych —
  https://arxiv.org/abs/1908.10084
- Lost in the middle: Liu et al. — https://arxiv.org/abs/2307.03172
- MemGPT (memory hierarchy for agents): Packer et al. — https://arxiv.org/abs/2310.08560
- NDCG: Järvelin and Kekäläinen, "Cumulated gain-based evaluation of IR techniques"
  (2002) — https://dl.acm.org/doi/10.1145/582415.582418
