"""Okapi BM25 over a sparse document-term matrix.

The index is a CSR matrix ``W`` of shape (n_docs, vocab) whose entries are
already the BM25 term weights::

    w(d, t) = idf(t) * tf(d,t) * (k1 + 1) / (tf(d,t) + k1 * (1 - b + b * |d| / avgdl))

so scoring a query is one sparse matrix-vector product ``W @ q`` where ``q``
counts query terms. Building weights at index time is what Lucene-style
engines also do; it trades a re-index on every update for fast queries.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse

from .text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.matrix: sparse.csr_matrix | None = None
        self.n_docs = 0

    def fit(self, docs: list[str]) -> "BM25Index":
        """Index a list of document strings (replaces any previous index)."""
        rows, cols, tfs = [], [], []
        lengths = np.zeros(len(docs), dtype=np.float64)
        for i, doc in enumerate(docs):
            counts = Counter(tokenize(doc))
            lengths[i] = sum(counts.values())
            for term, c in counts.items():
                j = self.vocab.setdefault(term, len(self.vocab))
                rows.append(i)
                cols.append(j)
                tfs.append(c)
        self.n_docs = len(docs)
        shape = (len(docs), max(len(self.vocab), 1))
        if not tfs:
            self.matrix = sparse.csr_matrix(shape)
            return self
        rows_a = np.asarray(rows)
        cols_a = np.asarray(cols)
        tf = np.asarray(tfs, dtype=np.float64)
        df = np.bincount(cols_a, minlength=shape[1])
        # BM25+ style non-negative idf (Lucene formulation)
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))
        avgdl = lengths.mean() if lengths.mean() > 0 else 1.0
        norm = self.k1 * (1 - self.b + self.b * lengths[rows_a] / avgdl)
        w = idf[cols_a] * tf * (self.k1 + 1) / (tf + norm)
        self.matrix = sparse.csr_matrix((w, (rows_a, cols_a)), shape=shape)
        return self

    def query_vector(self, query: str) -> np.ndarray:
        q = np.zeros(self.matrix.shape[1], dtype=np.float64)
        for term, c in Counter(tokenize(query)).items():
            j = self.vocab.get(term)
            if j is not None:
                q[j] += c
        return q

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every document for ``query`` (shape: n_docs)."""
        if self.matrix is None:
            raise RuntimeError("index is empty; call fit() first")
        return np.asarray(self.matrix @ self.query_vector(query)).ravel()
