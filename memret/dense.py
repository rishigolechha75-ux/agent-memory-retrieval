"""Dense (embedding) retrieval.

``Encoder`` is the interface: ``encode(texts) -> (n, d) float32`` with
L2-normalised rows, so cosine similarity is a dot product.

* ``SentenceEncoder`` wraps a sentence-transformers model (default
  BAAI/bge-small-en-v1.5, MIT licence, 33M params, 384 dims).
* ``HashingEncoder`` is a deterministic, model-free stand-in (feature hashing
  of word unigrams and bigrams) used by the unit tests and as an offline
  fallback. It is a bag-of-words model, not a semantic one.
* ``CachedEncoder`` adds a content-addressed on-disk cache so the 200k
  LongMemEval turns are embedded once and reused across experiments.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from .text import tokenize

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


class HashingEncoder:
    """Feature-hashed bag of unigrams and bigrams (no model download)."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            for f in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
                j, sign = self._bucket(f)
                out[i, j] += sign
        return _normalise(out)


class SentenceEncoder:
    """A sentence-transformers bi-encoder."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        max_seq_length: int = 256,
        batch_size: int = 64,
    ):
        from sentence_transformers import SentenceTransformer  # heavy import

        # MPS was ~70x slower than CPU for this model on the dev machine
        # (variable-length batches recompile kernels), so default to CPU.
        device = device or os.environ.get("MEMRET_DEVICE", "cpu")
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = f"{model_name.split('/')[-1]}-{max_seq_length}"
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        emb = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(emb, dtype=np.float32)


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class CachedEncoder:
    """Content-addressed embedding cache in front of another encoder.

    Document embeddings are kept in memory as ``{sha1(text): vector}`` and
    persisted to a single ``.npz`` file. Queries are never cached.
    """

    def __init__(self, inner: Encoder, cache_dir: str | Path = "cache"):
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.path = Path(cache_dir) / f"emb-{inner.name}.npz"
        self.store: dict[str, np.ndarray] = {}
        if self.path.exists():
            data = np.load(self.path)
            for k, v in zip(data["keys"], data["vecs"]):
                self.store[str(k)] = v
        self.misses = 0

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query:
            return self.inner.encode(texts, is_query=True)
        keys = [text_key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self.store}
        if missing:
            self.misses += len(missing)
            new = self.inner.encode(list(missing.values()))
            for k, v in zip(missing.keys(), new):
                self.store[k] = v
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.store[k] for k in keys])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.store.keys()))
        vecs = np.stack(list(self.store.values())) if self.store else np.zeros((0, self.dim), np.float32)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=keys, vecs=vecs)
        os.replace(tmp, self.path)
