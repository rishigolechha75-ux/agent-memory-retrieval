from datetime import datetime

import numpy as np
import pytest

from memret.bm25 import BM25Index
from memret.data import Session, Turn, parse_date, question_from_raw, split_units
from memret.text import stem, tokenize


def test_parse_longmemeval_date():
    assert parse_date("2023/05/20 (Sat) 02:21") == datetime(2023, 5, 20, 2, 21)
    assert parse_date("2023-05-20T02:21") == datetime(2023, 5, 20, 2, 21)


def test_split_round_groups_user_and_reply(haystack):
    units = split_units(haystack[1], "round")
    assert [u.turn_indices for u in units] == [(0, 1), (2, 3)]
    assert units[0].has_answer and not units[1].has_answer
    assert units[0].unit_id == "s2#0"
    assert len(units[0].parts) == 2


def test_split_session_and_turn(haystack):
    assert len(split_units(haystack[1], "session")) == 1
    assert len(split_units(haystack[1], "turn")) == 4


def test_split_round_starting_with_assistant():
    s = Session("x", datetime(2023, 1, 1), (Turn("assistant", "hi"), Turn("user", "hey"), Turn("assistant", "yo")))
    assert [u.turn_indices for u in split_units(s, "round")] == [(0,), (1, 2)]


def test_split_empty_and_bad_granularity():
    s = Session("x", datetime(2023, 1, 1), ())
    assert split_units(s, "round") == []
    with pytest.raises(ValueError):
        split_units(s, "paragraph")


def test_question_from_raw():
    raw = {
        "question_id": "a_abs", "question_type": "temporal-reasoning", "question": "q?",
        "answer": 7, "question_date": "2023/05/20 (Sat) 02:21",
        "haystack_session_ids": ["s"], "haystack_dates": ["2023/05/01 (Mon) 10:00"],
        "haystack_sessions": [[{"role": "user", "content": "hello", "has_answer": True}]],
        "answer_session_ids": ["s"],
    }
    q = question_from_raw(raw)
    assert q.is_abstention and q.answer == "7"
    assert q.sessions[0].turns[0].has_answer


def test_stem_and_tokenize():
    assert stem("puppies") == "puppy"
    assert stem("running") == "run"
    assert stem("class") == "class"
    assert tokenize("The dogs were running!") == ["dog", "run"]
    assert tokenize("") == []


def test_bm25_ranks_matching_doc_first():
    docs = ["my dog max loves walks", "banana bread recipe", "a cat named luna", ""]
    idx = BM25Index().fit(docs)
    scores = idx.score("dog named Max")
    assert np.argmax(scores) == 0
    assert scores[1] == 0 and scores[3] == 0


def test_bm25_unknown_terms_and_empty_index():
    idx = BM25Index().fit(["alpha beta"])
    assert idx.score("zeta") == pytest.approx([0.0])
    empty = BM25Index().fit([])
    assert empty.score("anything").shape == (0,)
    with pytest.raises(RuntimeError):
        BM25Index().score("x")


def test_bm25_length_normalisation():
    idx = BM25Index().fit(["max", "max " + "filler " * 50])
    s = idx.score("max")
    assert s[0] > s[1] > 0
