"""memret: a long-term memory retrieval layer for chat agents.

The package stores past conversation sessions as memory units, indexes them
with sparse (BM25) and dense (embedding) retrievers, fuses the two rankings,
applies time-aware re-weighting, and optionally reranks with a cross-encoder.
It ships an evaluation harness for the LongMemEval benchmark.
"""

__version__ = "0.1.0"
