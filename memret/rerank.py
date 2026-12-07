"""Optional cross-encoder reranker.

A cross-encoder reads (query, passage) jointly and outputs a relevance
logit. It is far more accurate than a bi-encoder per pair but costs one
transformer forward pass per candidate, so it only rescores the top-N of
the first stage. Default model: cross-encoder/ms-marco-MiniLM-L-6-v2
(Apache-2.0), trained on MS MARCO web search, not on chat logs.
"""

from __future__ import annotations

import os


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 384):
        from sentence_transformers import CrossEncoder

        device = os.environ.get("MEMRET_DEVICE", "cpu")
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)
        self.name = model_name.split("/")[-1]

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], batch_size=32)]
