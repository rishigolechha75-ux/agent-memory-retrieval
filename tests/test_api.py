import os

os.environ["MEMRET_ENCODER"] = "hashing"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from memret import api  # noqa: E402


@pytest.fixture
def client():
    api._stores.clear()
    return TestClient(api.app)


SESSIONS = {
    "sessions": [
        {"session_id": "a", "timestamp": "2023-02-14T09:00:00",
         "turns": [{"role": "user", "content": "I adopted a golden retriever named Max."},
                   {"role": "assistant", "content": "Congratulations!"}]},
        {"session_id": "b", "timestamp": "2023-03-20T18:30:00",
         "turns": [{"role": "user", "content": "Planning a trip to Kyoto."}]},
    ]
}


def test_add_and_search(client):
    r = client.post("/users/u1/sessions", json=SESSIONS)
    assert r.status_code == 201 and r.json()["units_added"] == 2
    r = client.post("/users/u1/search", json={"query": "what is my dog called", "k": 2,
                                              "now": "2023-04-10T12:00:00"})
    assert r.status_code == 200
    body = r.json()
    assert body["sessions"][0]["session_id"] == "a"
    assert body["hits"][0]["text"].startswith("user: I adopted")
    assert client.get("/users/u1/stats").json() == {"units": 2, "sessions": 2, "granularity": "round"}


def test_time_hint_reported(client):
    client.post("/users/u1/sessions", json=SESSIONS)
    r = client.post("/users/u1/search", json={"query": "where was I going in March?", "temporal": True, "now": "2023-04-10T12:00:00"})
    body = r.json()
    assert body["time_hint"]["rule"] == "month"
    assert body["sessions"][0]["session_id"] == "b"


def test_errors(client):
    assert client.post("/users/nobody/search", json={"query": "x"}).status_code == 404
    assert client.post("/users/u1/sessions", json={"sessions": []}).status_code == 422
    client.post("/users/u1/sessions", json=SESSIONS)
    assert client.post("/users/u1/sessions", json=SESSIONS).status_code == 409
    assert client.post("/users/u1/search", json={"query": ""}).status_code == 422
    assert client.post("/users/u1/search", json={"query": "x", "mode": "magic"}).status_code == 422


def test_users_are_isolated_and_forget(client):
    client.post("/users/u1/sessions", json=SESSIONS)
    assert client.post("/users/u2/search", json={"query": "Max"}).status_code == 404
    assert client.delete("/users/u1").status_code == 204
    assert client.get("/users/u1/stats").status_code == 404
    assert client.delete("/users/u1").status_code == 404
    assert client.get("/health").json()["status"] == "ok"
