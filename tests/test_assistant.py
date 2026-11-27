"""Tests for v2.0 AI Personal Assistant: Conversations, Tasks, Notes, and Dashboard."""

from __future__ import annotations

from pathlib import Path
import pytest
from app import create_app
from assistant_store import AssistantStore, AssistantStoreError
from tests.test_app import FakeOllamaClient


def test_assistant_store_crud(tmp_path: Path) -> None:
    store = AssistantStore(tmp_path / "assistant.db")

    # Tasks
    task = store.create_task(user_id=1, title="Review Q4 revenue", due_date="2026-12-01", priority="high")
    assert task["title"] == "Review Q4 revenue"
    assert task["status"] == "todo"

    updated_task = store.update_task(user_id=1, task_id=task["id"], status="done")
    assert updated_task is not None
    assert updated_task["status"] == "done"

    tasks = store.list_tasks(user_id=1)
    assert len(tasks) == 1

    # Notes
    note = store.create_note(user_id=1, title="API Key Specs", content="Use prefix nxa_live for prod", pinned=True)
    assert note["pinned"] is True

    notes = store.list_notes(user_id=1)
    assert len(notes) == 1

    # Context generator
    ctx = store.build_assistant_context(user_id=1)
    assert ctx is not None
    assert "API Key Specs" in ctx

    # Conversations & messages
    conv = store.create_conversation(user_id=1, title="Initial Chat")
    store.append_turn(
        user_id=1,
        conv_id=conv["id"],
        user_content="What are my tasks?",
        assistant_content="You have 1 completed task.",
        model="llama3.2:1b",
    )
    full_conv = store.get_conversation(user_id=1, conv_id=conv["id"])
    assert full_conv is not None
    assert len(full_conv["messages"]) == 2

    # Dashboard summary
    summary = store.get_dashboard_summary(user_id=1)
    assert summary["stats"]["total_conversations"] == 1
    assert summary["stats"]["total_messages"] == 2
    assert summary["stats"]["total_notes"] == 1


def test_v2_dashboard_and_assistant_api(tmp_path: Path) -> None:
    fake_ollama = FakeOllamaClient()
    flask_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-v2",
            "DATABASE_PATH": str(tmp_path / "v2_api.db"),
            "OLLAMA_MODEL": "llama3.2:1b",
        }
    )
    flask_app.extensions["ollama_client"] = fake_ollama
    client = flask_app.test_client()

    # Register user
    reg = client.post(
        "/register",
        json={"username": "assistantuser", "email": "asst@example.com", "password": "password123", "confirm_password": "password123"},
    )
    assert reg.status_code == 201

    # Dashboard page HTML renders
    dash_page = client.get("/dashboard")
    assert dash_page.status_code == 200
    assert b"Nexa AI Assistant" in dash_page.data

    # Task API
    task_res = client.post("/api/tasks", json={"title": "Prepare slide deck", "priority": "high"})
    assert task_res.status_code == 201
    task_id = task_res.get_json()["task"]["id"]

    tasks_list = client.get("/api/tasks")
    assert len(tasks_list.get_json()["tasks"]) == 1

    # Note API
    note_res = client.post("/api/notes", json={"title": "Team policy", "content": "Daily standup at 9am", "pinned": True})
    assert note_res.status_code == 201

    # Dashboard JSON API
    dash_json = client.get("/api/dashboard")
    assert dash_json.status_code == 200
    d_data = dash_json.get_json()
    assert d_data["stats"]["open_tasks"] == 1
    assert d_data["stats"]["total_notes"] == 1

    # Chat with personal assistant context and conversation persistence
    conv_res = client.post("/api/conversations", json={"title": "Standup Chat"})
    assert conv_res.status_code == 201
    conv_id = conv_res.get_json()["conversation"]["id"]

    chat_res = client.post(
        "/api/chat",
        json={
            "conversation_id": conv_id,
            "include_assistant_context": True,
            "messages": [{"role": "user", "content": "What time is standup?"}],
            "stream": False,
        },
    )
    assert chat_res.status_code == 200
    assert chat_res.get_json()["conversation_id"] == conv_id

    # Verify conversation history stored messages
    history_res = client.get(f"/api/conversations/{conv_id}")
    assert history_res.status_code == 200
    assert len(history_res.get_json()["conversation"]["messages"]) == 2
