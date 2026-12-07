"""Rule-based temporal cues in user queries.

Memory questions often carry time: "two weeks ago", "last Saturday",
"in February", "what is my *current* job". Embeddings and BM25 ignore that
the stored sessions have timestamps. This module extracts two kinds of hint
relative to the time the question is asked:

* ``window`` - a [start, end] date range the evidence probably falls in
* ``recency`` - the user wants the latest state of something

Both are applied as soft score adjustments in :mod:`memret.store`, never as
hard filters, because rules misfire and a filter would make a miss
unrecoverable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "couple of": 2,
    "few": 3,
}
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split()
)}
WEEKDAYS = {d: i for i, d in enumerate("monday tuesday wednesday thursday friday saturday sunday".split())}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}

_NUM = r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple of|few)"
_AGO = re.compile(rf"\b{_NUM}\s+(day|week|month|year)s?\s+ago\b")
_LAST_UNIT = re.compile(r"\b(?:last|past|previous)\s+(week|weekend|month|year)\b")
_PAST_N = re.compile(rf"\b(?:last|past)\s+{_NUM}\s+(day|week|month)s?\b")
_WEEKDAY = re.compile(r"\b(?:last|this past|on)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
_MONTH = re.compile(r"\b(?:in|during|of|early|late|mid-?)\s+(january|february|march|april|june|july|august|september|october|november|december|may)\b")
_YESTERDAY = re.compile(r"\byesterday\b")
_RECENCY = re.compile(
    r"\b(current|currently|now|latest|most recent|recently|these days|still|anymore|at the moment|so far|updated?)\b"
)


@dataclass(frozen=True)
class TimeHint:
    window: tuple[datetime, datetime] | None = None
    recency: bool = False
    rule: str | None = None


def _num(text: str) -> int:
    return int(text) if text.isdigit() else NUMBER_WORDS[text]


def parse_time_hint(query: str, now: datetime) -> TimeHint:
    """Extract a time window and/or recency intent from ``query``.

    ``now`` is the moment the question is asked. Windows are padded because
    people are vague ("two weeks ago" can mean 10-18 days).
    """
    q = query.lower()
    recency = bool(_RECENCY.search(q))

    m = _AGO.search(q)
    if m:
        n, unit = _num(m.group(1)), m.group(2)
        days = n * UNIT_DAYS[unit]
        pad = max(2, days // 4)
        center = now - timedelta(days=days)
        return TimeHint((center - timedelta(days=pad), center + timedelta(days=pad)), recency, "ago")

    m = _PAST_N.search(q)
    if m:
        days = _num(m.group(1)) * UNIT_DAYS[m.group(2)]
        return TimeHint((now - timedelta(days=days + 1), now), recency, "past_n")

    m = _LAST_UNIT.search(q)
    if m:
        unit = m.group(1)
        days = {"week": 7, "weekend": 7, "month": 31, "year": 366}[unit]
        return TimeHint((now - timedelta(days=days * 2), now), recency, "last_unit")

    m = _WEEKDAY.search(q)
    if m:
        target = WEEKDAYS[m.group(1)]
        delta = (now.weekday() - target) % 7 or 7
        day = (now - timedelta(days=delta)).replace(hour=0, minute=0)
        return TimeHint((day - timedelta(days=1), day + timedelta(days=2)), recency, "weekday")

    if _YESTERDAY.search(q):
        day = (now - timedelta(days=1)).replace(hour=0, minute=0)
        return TimeHint((day - timedelta(days=1), day + timedelta(days=2)), recency, "yesterday")

    m = _MONTH.search(q)
    if m:
        month = MONTHS[m.group(1)]
        year = now.year if month <= now.month else now.year - 1
        start = datetime(year, month, 1)
        end = datetime(year + (month == 12), month % 12 + 1, 1)
        # sessions often mention an event a few days after it happened
        return TimeHint((start - timedelta(days=3), end + timedelta(days=10)), recency, "month")

    return TimeHint(None, recency, "recency" if recency else None)


def in_window(ts: datetime, window: tuple[datetime, datetime]) -> bool:
    return window[0] <= ts <= window[1]
