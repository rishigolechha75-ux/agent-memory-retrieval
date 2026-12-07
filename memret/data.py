"""Data model and LongMemEval loader.

A *session* is one past conversation with a timestamp. A session is split into
*memory units* at a chosen granularity:

* ``session`` - the whole conversation is one unit
* ``round``   - one user turn plus the assistant reply that follows it
* ``turn``    - every message is its own unit

LongMemEval (Wu et al., 2024, MIT licence) gives, for every question, a
"haystack" of ~50 sessions, the ids of the sessions that hold the evidence
(``answer_session_ids``) and a per-turn ``has_answer`` flag.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

DATASET_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_s_cleaned.json"
)
DEFAULT_PATH = Path("data/longmemeval_s_cleaned.json")
GRANULARITIES = ("session", "round", "turn")


def parse_date(text: str) -> datetime:
    """Parse LongMemEval timestamps like ``2023/05/20 (Sat) 02:21``.

    Also accepts ISO strings (``2023-05-20T02:21``) for the API.
    """
    text = text.strip()
    if "(" in text:
        day, _, rest = text.partition("(")
        clock = rest.split(")", 1)[1].strip()
        return datetime.strptime(f"{day.strip()} {clock}", "%Y/%m/%d %H:%M")
    return datetime.fromisoformat(text)


@dataclass(frozen=True)
class Turn:
    role: str
    content: str
    has_answer: bool = False


@dataclass(frozen=True)
class Session:
    session_id: str
    timestamp: datetime
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class MemoryUnit:
    """The thing that gets indexed and scored.

    ``unit_id`` is ``<session_id>#<start_turn>`` so that a unit can be mapped
    back to its session and position.
    """

    unit_id: str
    session_id: str
    timestamp: datetime
    text: str
    # Separate texts that dense retrieval embeds one by one; the unit score
    # is the max over parts. Avoids truncating long units in a 512-token model.
    parts: tuple[str, ...]
    part_roles: tuple[str, ...]
    turn_indices: tuple[int, ...]
    has_answer: bool = False


@dataclass
class Question:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: datetime
    sessions: list[Session]
    answer_session_ids: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def is_abstention(self) -> bool:
        """Questions whose answer is not in the haystack (no evidence)."""
        return self.question_id.endswith("_abs")


def split_units(session: Session, granularity: str) -> list[MemoryUnit]:
    """Split a session into memory units."""
    if granularity not in GRANULARITIES:
        raise ValueError(f"unknown granularity {granularity!r}")
    turns = session.turns
    if not turns:
        return []

    def make(idx: list[int]) -> MemoryUnit:
        sel = [turns[i] for i in idx]
        kept = [t for t in sel if t.content.strip()]
        parts = tuple(t.content for t in kept)
        roles = tuple(t.role for t in kept)
        return MemoryUnit(
            unit_id=f"{session.session_id}#{idx[0]}",
            session_id=session.session_id,
            timestamp=session.timestamp,
            text="\n".join(f"{t.role}: {t.content}" for t in sel),
            parts=parts or ("",),
            part_roles=roles or ("user",),
            turn_indices=tuple(idx),
            has_answer=any(t.has_answer for t in sel),
        )

    if granularity == "session":
        return [make(list(range(len(turns))))]
    if granularity == "turn":
        return [make([i]) for i in range(len(turns))]
    # round: start a new unit at every user turn
    groups: list[list[int]] = []
    for i, t in enumerate(turns):
        if t.role == "user" or not groups:
            groups.append([i])
        else:
            groups[-1].append(i)
    return [make(g) for g in groups]


def _session_from_raw(sid: str, date: str, raw: list[dict]) -> Session:
    return Session(
        session_id=sid,
        timestamp=parse_date(date),
        turns=tuple(
            Turn(t["role"], t["content"], bool(t.get("has_answer", False))) for t in raw
        ),
    )


def question_from_raw(item: dict) -> Question:
    sessions = [
        _session_from_raw(sid, date, raw)
        for sid, date, raw in zip(
            item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
        )
    ]
    return Question(
        question_id=item["question_id"],
        question_type=item["question_type"],
        question=item["question"],
        answer=str(item["answer"]),
        question_date=parse_date(item["question_date"]),
        sessions=sessions,
        answer_session_ids=list(item["answer_session_ids"]),
    )


def download(path: Path = DEFAULT_PATH, url: str = DATASET_URL) -> Path:
    """Download LongMemEval-S (cleaned, ~277 MB) if it is not already present."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"downloading {url} -> {path}")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    return path


def load_questions(path: Path = DEFAULT_PATH, limit: int | None = None) -> list[Question]:
    """Load LongMemEval questions from a JSON file."""
    with open(path) as f:
        raw = json.load(f)
    if limit is not None:
        raw = raw[:limit]
    return [question_from_raw(x) for x in raw]


def iter_unique_sessions(questions: Iterable[Question]) -> Iterable[Session]:
    """Yield each distinct session once (haystacks overlap across questions)."""
    seen: set[str] = set()
    for q in questions:
        for s in q.sessions:
            if s.session_id not in seen:
                seen.add(s.session_id)
                yield s
