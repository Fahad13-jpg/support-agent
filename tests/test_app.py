import pytest
from fastapi.testclient import TestClient

import app as web
from agent.gemini import DailyLimitReached, GeminiUnavailable
from agent.service import Reply


class FakeService:
    tenants = {"shop": {"id": "shop", "name": "Shop", "greeting": "Hi", "examples": [], "about": "secret"}}
    error = None

    def __init__(self, store):
        self.store = self

    def overview(self, tenant):
        return {"messages": 1}

    def answer(self, tenant, conversation, text):
        if self.error:
            raise self.error
        return Reply("Hello", [], [], None, 0.1)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "SupportService", FakeService)
    monkeypatch.setattr(web, "Store", lambda path: None)
    web.recent.clear()
    with TestClient(web.app) as client:
        yield client


def test_conversation_id_is_kept(client):
    first = client.post("/api/chat", json={"tenant": "shop", "text": "hi"}).json()["conversation"]
    again = client.post("/api/chat", json={"tenant": "shop", "text": "hi", "conversation": first}).json()
    assert len(first) == 32 and again["conversation"] == first


@pytest.mark.parametrize(
    "body, code",
    [
        ({"tenant": "nope", "text": "hi"}, 404),
        ({"tenant": "shop", "text": ""}, 422),
        ({"tenant": "shop", "text": "x" * 1001}, 422),
        ({"tenant": "shop", "text": "hi", "conversation": "1"}, 422),
    ],
)
def test_bad_requests(client, body, code):
    assert client.post("/api/chat", json=body).status_code == code


def test_visitor_limit(client):
    codes = [client.post("/api/chat", json={"tenant": "shop", "text": "hi"}).status_code for _ in range(11)]
    assert codes == [200] * 10 + [429]


def test_quota_message_is_friendly(client, monkeypatch):
    monkeypatch.setattr(FakeService, "error", DailyLimitReached("secret detail"))
    reply = client.post("/api/chat", json={"tenant": "shop", "text": "hi"})
    assert reply.status_code == 503 and "secret" not in reply.text


def test_admin_needs_the_password(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.get("/api/admin/shop", headers={"Authorization": "Bearer "}).status_code == 401
    monkeypatch.setenv("ADMIN_TOKEN", "right")
    assert client.get("/api/admin/shop", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/admin/shop", headers={"Authorization": "Bearer right"}).json() == {"messages": 1}


def test_pages_and_tenants(client):
    assert client.get("/").status_code == client.get("/admin").status_code == 200
    assert client.get("/api/tenants").json() == [{"id": "shop", "name": "Shop", "greeting": "Hi", "examples": []}]


def test_lost_connection_is_not_a_crash(client, monkeypatch):
    monkeypatch.setattr(FakeService, "error", GeminiUnavailable("connection lost"))
    assert client.post("/api/chat", json={"tenant": "shop", "text": "hi"}).status_code == 502


@pytest.mark.parametrize("on_vercel, last", [(True, 200), (False, 429)])
def test_limit_is_per_visitor_behind_the_proxy(client, monkeypatch, on_vercel, last):
    monkeypatch.setenv("VERCEL", "1" if on_vercel else "")
    for _ in range(10):
        client.post("/api/chat", json={"tenant": "shop", "text": "hi"}, headers={"x-real-ip": "1.1.1.1"})
    other = client.post("/api/chat", json={"tenant": "shop", "text": "hi"}, headers={"x-real-ip": "2.2.2.2"})
    assert other.status_code == last
