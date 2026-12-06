"""Shared fixtures: a tiny synthetic haystack with known evidence."""

from datetime import datetime

import pytest

from memret.data import Question, Session, Turn


def _session(sid, date, pairs, answer_idx=()):
    turns = []
    for i, (role, text) in enumerate(pairs):
        turns.append(Turn(role, text, i in answer_idx))
    return Session(sid, datetime.fromisoformat(date), tuple(turns))


@pytest.fixture
def haystack():
    return [
        _session("s1", "2023-01-05T10:00", [
            ("user", "Can you suggest a recipe for banana bread?"),
            ("assistant", "Sure, mash three ripe bananas and mix with flour."),
        ]),
        _session("s2", "2023-02-14T09:00", [
            ("user", "I adopted a golden retriever puppy named Max last weekend."),
            ("assistant", "Congratulations on adopting Max! Puppies need lots of training."),
            ("user", "What vaccines does he need?"),
            ("assistant", "Core vaccines include distemper and parvovirus."),
        ], answer_idx=(0,)),
        _session("s3", "2023-03-20T18:30", [
            ("user", "I'm planning a trip to Kyoto in April."),
            ("assistant", "Kyoto in April is cherry blossom season."),
        ]),
        _session("s4", "2023-04-02T08:15", [
            ("user", "My dog Max chewed my running shoes today."),
            ("assistant", "Chewing is common in young dogs; try chew toys."),
        ], answer_idx=(0,)),
    ]


@pytest.fixture
def question(haystack):
    return Question(
        question_id="q1",
        question_type="multi-session",
        question="What is the name of my dog and what did he chew?",
        answer="Max; running shoes",
        question_date=datetime(2023, 4, 10, 12, 0),
        sessions=haystack,
        answer_session_ids=["s2", "s4"],
    )
