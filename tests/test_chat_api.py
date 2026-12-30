"""Coverage of test-plan R01-R03, R06-R07 and A01-A02."""

from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.init_db import connect_db
from tests.fakes import parse_events


@pytest.fixture
def client(setup_app):
    app, _, _ = setup_app
    with TestClient(app) as value:
        yield value


def request(client, endpoint, message="안녕", token="test-token", idol=1):
    return client.post(
        f"/idols/{idol}/messages{endpoint}",
        headers={"Authorization": f"Bearer {token}"} if token else {},
        json={"message": message},
    )


def rows():
    # A fresh connection verifies that writes really committed.
    with closing(connect_db(settings.db_path)) as db:
        return [
            tuple(row)
            for row in db.execute(
                "SELECT user_number,idol_number,role,content,photo_url FROM messages ORDER BY message_number"
            )
        ]


@pytest.fixture
def previous_exchange(setup_app):
    _, _, fan = setup_app
    with closing(connect_db(settings.db_path)) as db, db:
        db.executemany(
            "INSERT INTO messages(user_number,idol_number,role,content,photo_url) VALUES(?,?,?,?,?)",
            [(fan, 1, "user", "이전 질문", None), (fan, 1, "assistant", "이전 답변", None)],
        )
    return rows()


@pytest.mark.parametrize("endpoint", ["", "/stream"], ids=["json", "sse"])
@pytest.mark.parametrize(
    "token,idol,message,status",
    [
        (None, 1, "안녕", 401),
        ("bad-token", 1, "안녕", 401),
        ("expired-token", 1, "안녕", 401),
        ("test-token", 99999, "안녕", 404),
        ("test-token", 1, "", 422),
        ("test-token", 1, "   ", 422),
        ("test-token", 1, "\t\n", 422),
    ],
)
def test_rejected_request_never_executes_model(client, setup_app, endpoint, token, idol, message, status):
    _, agent, _ = setup_app
    response = request(client, endpoint, message, token, idol)
    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")
    assert (agent.invoke_calls, agent.stream_calls) == (0, 0)
    assert rows() == []


@pytest.mark.parametrize("endpoint", ["", "/stream"], ids=["json", "sse"])
@pytest.mark.parametrize("photo", [False, True], ids=["text", "photo"])
def test_completed_exchange_commits_exact_values(client, setup_app, previous_exchange, endpoint, photo):
    _, agent, fan = setup_app
    agent.mode = "photo" if photo else "greeting"
    agent.release.set()
    response = request(client, endpoint)
    assert response.status_code == 200
    expected_photo = "/photos/test-only.png" if photo else None
    expected_reply = "안녕! 반가워!" if endpoint else "기존 답변"
    if endpoint:
        events = parse_events(response)
        assert events[-1] == ("done", {"photo_url": expected_photo})
        assert "".join(data["text"] for name, data in events if name == "delta") == expected_reply
    else:
        assert response.json() == {"reply": expected_reply, "photo_url": expected_photo}
    assert rows() == previous_exchange + [
        (fan, 1, "user", "안녕", None),
        (fan, 1, "assistant", expected_reply, expected_photo),
    ]
    assert (agent.invoke_calls, agent.stream_calls) == ((0, 1) if endpoint else (1, 0))
    own = client.get("/idols/1/messages", headers={"Authorization": "Bearer test-token"})
    other = client.get("/idols/1/messages", headers={"Authorization": "Bearer other-token"})
    assert own.status_code == other.status_code == 200
    assert own.json() == [{"role": row[2], "content": row[3], "photo_url": row[4]} for row in rows()]
    assert other.json() == []


@pytest.mark.parametrize("mode,status", [("failure", 502), ("timeout", 504)])
def test_failed_json_preserves_existing_history(client, setup_app, previous_exchange, mode, status):
    _, agent, _ = setup_app
    agent.mode = mode
    response = request(client, "")
    assert response.status_code == status
    assert agent.invoke_calls == 1
    assert rows() == previous_exchange
    history = client.get("/idols/1/messages", headers={"Authorization": "Bearer test-token"})
    assert history.status_code == 200
    assert len(history.json()) == len(previous_exchange)


@pytest.mark.parametrize("mode", ["failure", "partial_failure", "empty"])
def test_failed_stream_preserves_existing_history(client, setup_app, previous_exchange, mode):
    _, agent, _ = setup_app
    agent.mode = mode
    response = request(client, "/stream")
    assert response.status_code == 200
    events = parse_events(response)
    assert all(name != "done" for name, _ in events)
    if mode == "partial_failure":
        assert any(name == "delta" for name, _ in events)
    assert agent.stream_calls == 1
    assert rows() == previous_exchange
    history = client.get("/idols/1/messages", headers={"Authorization": "Bearer test-token"})
    assert history.status_code == 200
    assert len(history.json()) == len(previous_exchange)
