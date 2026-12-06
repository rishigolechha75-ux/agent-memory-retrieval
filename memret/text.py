"""Tokenisation for the sparse retriever.

Lower-case, split on non-alphanumerics, drop English stop words and apply a
small suffix-stripping stemmer. Deliberately simple and dependency-free; the
stemmer is a reduced Porter step-1 (plurals, -ed, -ing, -ly).
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his how
    i if in into is it its itself just me more most my myself no nor not now of off on
    once only or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through to too
    under until up very was we were what when where which while who whom why will with
    would you your yours yourself yourselves also get got really like im ive dont thats
    s t""".split()
)


def stem(word: str) -> str:
    """Strip common English inflectional suffixes."""
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix, repl in (
        ("ies", "y"),
        ("sses", "ss"),
        ("ing", ""),
        ("edly", ""),
        ("ed", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith("ss"):
                return word
            out = word[: -len(suffix)] + repl
            # undouble consonants left by -ing/-ed: "running" -> "runn" -> "run"
            if suffix in ("ing", "ed") and len(out) > 3 and out[-1] == out[-2] and out[-1] not in "lsz":
                out = out[:-1]
            return out
    return word


def tokenize(text: str) -> list[str]:
    """Return stemmed, stop-word-filtered tokens."""
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
