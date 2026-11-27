"""Unit tests for SQLite-backed UserStore, preferences, and validation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from auth_db import DuplicateUserError, UserStore, ValidationError


def test_create_and_authenticate_user(tmp_path: Path) -> None:
    db_file = tmp_path / "users.db"
    store = UserStore(db_file)

    user = store.create_user("Alice_01", "Alice@Example.com", "strongpass123", "strongpass123")
    assert user["username"] == "Alice_01"
    assert user["email"] == "alice@example.com"
    assert user["preferred_model"] is None
    assert "password_hash" not in user

    # Verify password is stored hashed, not plaintext
    with sqlite3.connect(db_file) as conn:
        raw_hash = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()[0]
    assert raw_hash != "strongpass123"

    # Login works with username or email (case-insensitive)
    assert store.authenticate("alice_01", "strongpass123")["id"] == user["id"]
    assert store.authenticate("ALICE@EXAMPLE.COM", "strongpass123")["id"] == user["id"]
    assert store.authenticate("alice_01", "wrongpass") is None
    assert store.authenticate("unknown", "strongpass123") is None


def test_preferred_model_persistence_and_migration(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    # Simulate an older v1.1 database without preferred_model column
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()

    store = UserStore(db_file)
    user = store.create_user("migrated", "migrated@example.com", "password123", "password123")
    updated = store.update_preferred_model(user["id"], "qwen2.5:7b")
    assert updated is not None
    assert updated["preferred_model"] == "qwen2.5:7b"

    fetched = store.get_by_id(user["id"])
    assert fetched is not None
    assert fetched["preferred_model"] == "qwen2.5:7b"


def test_registration_validation_errors(tmp_path: Path) -> None:
    store = UserStore(tmp_path / "users.db")

    with pytest.raises(ValidationError):
        store.create_user("ab", "a@b.com", "password123", "password123")

    with pytest.raises(ValidationError):
        store.create_user("valid_user", "not-an-email", "password123", "password123")

    with pytest.raises(ValidationError):
        store.create_user("valid_user", "a@b.com", "short", "short")

    with pytest.raises(ValidationError):
        store.create_user("valid_user", "a@b.com", "password123", "different123")


def test_duplicate_username_and_email(tmp_path: Path) -> None:
    store = UserStore(tmp_path / "users.db")
    store.create_user("NexaUser", "nexa@example.com", "password123", "password123")

    with pytest.raises(DuplicateUserError):
        store.create_user("nexauser", "other@example.com", "password123", "password123")

    with pytest.raises(DuplicateUserError):
        store.create_user("another_user", "NEXA@example.com", "password123", "password123")
