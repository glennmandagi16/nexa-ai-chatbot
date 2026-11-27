"""Unit and integration tests for Nexa AI Chatbot v1.2."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from app import create_app
from ollama_client import OllamaConnectionError, OllamaResponseError


class FakeOllamaClient:
    """In-memory mock replacement for OllamaClient in Flask route tests."""

    def __init__(self) -> None:
        self.connected = True
        self.models = [
            {
                "name": "llama3.2:latest",
                "size": 2019393189,
                "size_label": "1.9 GB",
                "parameter_size": "3.2B",
                "family": "llama",
                "quantization": "Q4_K_M",
                "modified_at": "2026-01-01",
                "details": {},
            },
            {
                "name": "qwen2.5:7b",
                "size": 4294967296,
                "size_label": "4.0 GB",
                "parameter_size": "7B",
                "family": "qwen2",
                "quantization": "Q4_K_M",
                "modified_at": "2026-01-02",
                "details": {},
            },
        ]
        self.last_messages: list[dict[str, str]] | None = None
        self.last_model: str | None = None
        self.raise_on_chat: Exception | None = None

    def health_check(self) -> dict[str, Any]:
        if not self.connected:
            return {"connected": False, "models": [], "model_details": [], "error": "Cannot reach Ollama"}
        return {
            "connected": True,
            "models": [m["name"] for m in self.models],
            "model_details": self.models,
        }

    def list_models(self) -> list[dict[str, Any]]:
        if not self.connected:
            raise OllamaConnectionError("Cannot reach Ollama")
        return self.models

    def show_model(self, model: str) -> dict[str, Any]:
        if not self.connected:
            raise OllamaConnectionError("Cannot reach Ollama")
        return {"model": model, "details": {"family": "llama"}, "parameters": "", "template": "", "capabilities": ["completion"]}

    def stream_pull(self, model: str) -> Iterator[dict[str, Any]]:
        if not self.connected:
            raise OllamaConnectionError("Cannot reach Ollama")

        def _gen() -> Iterator[dict[str, Any]]:
            yield {"status": "downloading", "total": 200, "completed": 100}
            yield {"status": "success"}

        return _gen()

    def chat(self, messages: list[dict[str, str]], model: str | None = None) -> dict[str, Any]:
        if self.raise_on_chat:
            raise self.raise_on_chat
        self.last_messages = messages
        self.last_model = model
        chosen = model or "llama3.2:latest"
        return {
            "model": chosen,
            "message": {"role": "assistant", "content": f"Hello from {chosen}!"},
            "done": True,
            "eval_count": 12,
            "prompt_eval_count": 8,
            "eval_duration": 600_000_000,
            "total_duration": 1_000_000_000,
            "done_reason": "stop",
        }

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        if self.raise_on_chat:
            raise self.raise_on_chat
        self.last_messages = messages
        self.last_model = model
        chosen = model or "llama3.2:latest"

        def _gen() -> Iterator[dict[str, Any]]:
            yield {"model": chosen, "message": {"role": "assistant", "content": "Hello "}, "done": False}
            yield {
                "model": chosen,
                "message": {"role": "assistant", "content": "world!"},
                "done": True,
                "eval_count": 20,
                "prompt_eval_count": 10,
                "eval_duration": 1_000_000_000,
                "total_duration": 1_500_000_000,
                "done_reason": "stop",
            }

        return _gen()


def _extract_csrf(html: bytes) -> str:
    match = re.search(rb'name="csrf_token"\s+value="([^"]+)"', html)
    assert match is not None, "CSRF token input missing from form HTML"
    return match.group(1).decode("utf-8")


@pytest.fixture()
def fake_ollama() -> FakeOllamaClient:
    return FakeOllamaClient()


@pytest.fixture()
def app(tmp_path: Path, fake_ollama: FakeOllamaClient):
    flask_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-secret-key",
            "DATABASE_PATH": str(tmp_path / "test_nexa.db"),
            "OLLAMA_MODEL": "llama3.2",
            "OLLAMA_MODELS": ["custom-model:latest"],
            "SYSTEM_PROMPT": "Test system prompt",
        }
    )
    flask_app.extensions["ollama_client"] = fake_ollama
    return flask_app


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def auth_client(app):
    c = app.test_client()
    res = c.post(
        "/register",
        json={
            "username": "glenn",
            "email": "glenn@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    assert res.status_code == 201
    return c


def test_unauthenticated_access_blocked(client) -> None:
    res_index = client.get("/")
    assert res_index.status_code == 302
    assert "/login" in res_index.headers["Location"]

    assert client.get("/api/models").status_code == 401
    assert client.get("/api/auth/me").status_code == 401
    assert client.put("/api/auth/preferences", json={"preferred_model": "qwen2.5:7b"}).status_code == 401
    assert client.post("/api/models/pull", json={"model": "mistral"}).status_code == 401
    assert client.post("/api/models/show", json={"model": "llama3.2:latest"}).status_code == 401
    assert client.get("/api/documents").status_code == 401
    assert client.post("/api/documents").status_code == 401
    assert client.delete("/api/documents/1").status_code == 401
    assert client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hi"}]}).status_code == 401


def test_register_login_and_logout_html_flow(client) -> None:
    reg_page = client.get("/register")
    assert reg_page.status_code == 200
    csrf = _extract_csrf(reg_page.data)

    reg_res = client.post(
        "/register",
        data={
            "csrf_token": csrf,
            "username": "tester01",
            "email": "tester01@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
        follow_redirects=True,
    )
    assert reg_res.status_code == 200
    assert b"Nexa AI" in reg_res.data
    assert b"@tester01" in reg_res.data
    assert b"v2.0.0" in reg_res.data

    logout_csrf = _extract_csrf(reg_res.data)
    logout_res = client.post("/logout", data={"csrf_token": logout_csrf}, follow_redirects=False)
    assert logout_res.status_code == 302
    assert "/login" in logout_res.headers["Location"]
    assert client.get("/api/auth/me").status_code == 401

    login_page = client.get("/login")
    login_csrf = _extract_csrf(login_page.data)
    bad_login = client.post(
        "/login",
        data={"csrf_token": login_csrf, "identifier": "tester01", "password": "wrong"},
    )
    assert bad_login.status_code == 401
    assert b"Invalid username/email or password." in bad_login.data

    ok_login = client.post(
        "/login",
        data={"csrf_token": login_csrf, "identifier": "tester01@example.com", "password": "password123"},
        follow_redirects=False,
    )
    assert ok_login.status_code == 302
    me_res = client.get("/api/auth/me")
    assert me_res.status_code == 200
    assert me_res.get_json()["user"]["username"] == "tester01"


def test_register_duplicate_and_validation_json(client) -> None:
    bad_res = client.post(
        "/register",
        json={"username": "x", "email": "bad", "password": "123", "confirm_password": "456"},
    )
    assert bad_res.status_code == 400

    ok_res = client.post(
        "/register",
        json={
            "username": "unique_user",
            "email": "unique@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    assert ok_res.status_code == 201

    dup_res = client.post(
        "/register",
        json={
            "username": "UNIQUE_USER",
            "email": "other@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    assert dup_res.status_code == 409


def test_health_online_and_offline(client, fake_ollama: FakeOllamaClient) -> None:
    res_ok = client.get("/api/health")
    assert res_ok.status_code == 200
    data_ok = res_ok.get_json()
    assert data_ok["status"] == "ok"
    assert data_ok["version"] == "2.0.0"
    assert data_ok["authenticated"] is False
    assert data_ok["ollama_connected"] is True
    assert data_ok["models"] == ["llama3.2:latest", "qwen2.5:7b"]
    assert len(data_ok["recommended_models"]) >= 2

    fake_ollama.connected = False
    res_down = client.get("/api/health")
    assert res_down.status_code == 200
    data_down = res_down.get_json()
    assert data_down["status"] == "degraded"
    assert data_down["ollama_connected"] is False


def test_models_catalog_preferences_show_and_pull(auth_client, fake_ollama: FakeOllamaClient) -> None:
    res = auth_client.get("/api/models")
    assert res.status_code == 200
    payload = res.get_json()
    assert len(payload["models"]) == 2
    assert payload["default_model"] == "llama3.2"
    rec_map = {item["name"]: item for item in payload["recommended_models"]}
    assert rec_map["llama3.2"]["installed"] is True
    assert rec_map["qwen2.5:7b"]["installed"] is True
    assert rec_map["custom-model:latest"]["installed"] is False

    # Save preferred model and verify default_model updates across requests
    pref_res = auth_client.put("/api/auth/preferences", json={"preferred_model": "qwen2.5:7b"})
    assert pref_res.status_code == 200
    assert pref_res.get_json()["user"]["preferred_model"] == "qwen2.5:7b"
    assert auth_client.get("/api/models").get_json()["default_model"] == "qwen2.5:7b"

    # Chat without explicit model uses user's preferred_model
    chat_res = auth_client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert chat_res.status_code == 200
    assert chat_res.get_json()["model"] == "qwen2.5:7b"

    # Show model info
    show_res = auth_client.post("/api/models/show", json={"model": "llama3.2:latest"})
    assert show_res.status_code == 200
    assert show_res.get_json()["model"] == "llama3.2:latest"

    # Pull model SSE progress
    pull_res = auth_client.post("/api/models/pull", json={"model": "mistral"})
    assert pull_res.status_code == 200
    assert pull_res.mimetype == "text/event-stream"
    events = [
        json.loads(line.removeprefix("data: "))
        for line in pull_res.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert events[0]["percent"] == 50
    assert events[1]["done"] is True

    fake_ollama.connected = False
    res_err = auth_client.get("/api/models")
    assert res_err.status_code == 503


def test_chat_validation_errors(auth_client) -> None:
    res_bad_json = auth_client.post("/api/chat", data="not json", content_type="application/json")
    assert res_bad_json.status_code == 400

    res_empty = auth_client.post("/api/chat", json={"messages": []})
    assert res_empty.status_code == 400

    res_bad_role = auth_client.post("/api/chat", json={"messages": [{"role": "admin", "content": "hi"}]})
    assert res_bad_role.status_code == 400

    res_empty_content = auth_client.post("/api/chat", json={"messages": [{"role": "user", "content": "   "}]})
    assert res_empty_content.status_code == 400


def test_chat_switching_models_and_streaming_sse(auth_client, fake_ollama: FakeOllamaClient) -> None:
    res1 = auth_client.post(
        "/api/chat",
        json={
            "model": "llama3.2:latest",
            "messages": [{"role": "user", "content": "Hi there"}],
            "stream": False,
        },
    )
    assert res1.status_code == 200
    data1 = res1.get_json()
    assert data1["model"] == "llama3.2:latest"
    assert data1["message"]["content"] == "Hello from llama3.2:latest!"
    assert data1["stats"]["eval_count"] == 12
    assert data1["stats"]["tokens_per_sec"] == 20.0
    assert data1["stats"]["duration_sec"] == 1.0

    res2 = auth_client.post(
        "/api/chat",
        json={
            "model": "qwen2.5:7b",
            "messages": [{"role": "user", "content": "Say hello"}],
            "stream": True,
        },
    )
    assert res2.status_code == 200
    assert res2.mimetype == "text/event-stream"

    events = [
        json.loads(line.removeprefix("data: "))
        for line in res2.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert len(events) == 2
    assert events[0]["model"] == "qwen2.5:7b"
    assert events[0]["content"] == "Hello "
    assert "stats" not in events[0]
    assert events[1]["content"] == "world!"
    assert events[1]["done"] is True
    assert events[1]["stats"]["eval_count"] == 20
    assert events[1]["stats"]["tokens_per_sec"] == 20.0
    assert events[1]["stats"]["duration_sec"] == 1.5
    assert events[1]["stats"]["done_reason"] == "stop"


def test_chat_ollama_errors_return_proper_status(auth_client, fake_ollama: FakeOllamaClient) -> None:
    fake_ollama.raise_on_chat = OllamaConnectionError("Ollama down")
    res_conn = auth_client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    )
    assert res_conn.status_code == 503
    assert res_conn.get_json()["error"] == "Ollama down"

    fake_ollama.raise_on_chat = OllamaResponseError("model not found", status_code=404)
    res_missing = auth_client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": False},
    )
    assert res_missing.status_code == 404
    assert res_missing.get_json()["error"] == "model not found"


def test_document_upload_qa_and_delete(auth_client, fake_ollama: FakeOllamaClient) -> None:
    import io

    # Upload a text document
    upload_res = auth_client.post(
        "/api/documents",
        data={"file": (io.BytesIO(b"Nexa release date is November 28, 2026."), "release_notes.txt")},
        content_type="multipart/form-data",
    )
    assert upload_res.status_code == 201
    doc = upload_res.get_json()["document"]
    assert doc["filename"] == "release_notes.txt"
    doc_id = doc["id"]

    # List documents
    list_res = auth_client.get("/api/documents")
    assert list_res.status_code == 200
    assert len(list_res.get_json()["documents"]) == 1

    # Ask a grounded question (non-streaming)
    qa_res = auth_client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "When is the Nexa release date?"}],
            "document_ids": [doc_id],
            "stream": False,
        },
    )
    assert qa_res.status_code == 200
    qa_data = qa_res.get_json()
    assert len(qa_data["sources"]) == 1
    assert qa_data["sources"][0]["filename"] == "release_notes.txt"
    assert fake_ollama.last_messages is not None
    assert any("November 28, 2026" in m["content"] for m in fake_ollama.last_messages)

    # Ask a grounded question (streaming SSE includes sources on final event)
    stream_qa = auth_client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Confirm the release date"}],
            "document_ids": [doc_id],
            "stream": True,
        },
    )
    events = [
        json.loads(line.removeprefix("data: "))
        for line in stream_qa.get_data(as_text=True).splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1]["done"] is True
    assert events[-1]["sources"][0]["filename"] == "release_notes.txt"

    # Delete document
    del_res = auth_client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert auth_client.get("/api/documents").get_json()["documents"] == []
    assert auth_client.delete(f"/api/documents/{doc_id}").status_code == 404
