"""SQLite-backed user store and credential validation for Nexa AI Chatbot."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from werkzeug.security import check_password_hash, generate_password_hash

USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,30}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


class AuthError(Exception):
    """Base error for user registration and authentication failures."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class ValidationError(AuthError):
    """Raised when registration input fails validation rules."""


class DuplicateUserError(AuthError):
    """Raised when username or email is already registered."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=409)


def _row_to_public_user(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "preferred_model": row["preferred_model"],
        "created_at": row["created_at"],
    }


def validate_registration(
    username: str,
    email: str,
    password: str,
    confirm_password: str | None = None,
) -> tuple[str, str, str]:
    """Validate and normalize registration fields."""
    clean_username = username.strip()
    clean_email = email.strip().lower()

    if not USERNAME_RE.match(clean_username):
        raise ValidationError(
            "Username must be 3-30 characters and contain only letters, numbers, '_' or '-'."
        )

    if not EMAIL_RE.match(clean_email) or len(clean_email) > 254:
        raise ValidationError("Please enter a valid email address.")

    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValidationError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )

    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValidationError(
            f"Password must be at most {MAX_PASSWORD_LENGTH} characters long."
        )

    if confirm_password is not None and password != confirm_password:
        raise ValidationError("Passwords do not match.")

    return clean_username, clean_email, password


class UserStore:
    """Manages user persistence, preferences, and authentication in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create the users table and apply lightweight column migrations."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    preferred_model TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if "preferred_model" not in columns:
                conn.execute("ALTER TABLE users ADD COLUMN preferred_model TEXT")
            conn.commit()

    def create_user(
        self,
        username: str,
        email: str,
        password: str,
        confirm_password: str | None = None,
    ) -> dict[str, Any]:
        """Validate, hash password, and insert a new user."""
        clean_username, clean_email, valid_password = validate_registration(
            username=username,
            email=email,
            password=password,
            confirm_password=confirm_password,
        )
        password_hash = generate_password_hash(valid_password)
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO users (username, email, password_hash, preferred_model, created_at)
                    VALUES (?, ?, ?, NULL, ?)
                    """,
                    (clean_username, clean_email, password_hash, created_at),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                existing_user = conn.execute(
                    "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                    (clean_username,),
                ).fetchone()
                if existing_user:
                    raise DuplicateUserError("That username is already taken.") from exc
                raise DuplicateUserError("An account with that email already exists.") from exc

            row = conn.execute(
                "SELECT id, username, email, preferred_model, created_at FROM users WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()

        if row is None:
            raise AuthError("Failed to retrieve newly created user.", status_code=500)
        return _row_to_public_user(row)

    def authenticate(self, identifier: str, password: str) -> dict[str, Any] | None:
        """Verify username/email and password, returning the user dict if valid."""
        clean_identifier = identifier.strip()
        if not clean_identifier or not password:
            return None

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, password_hash, preferred_model, created_at
                FROM users
                WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
                """,
                (clean_identifier, clean_identifier.lower()),
            ).fetchone()

        if row is None or not check_password_hash(row["password_hash"], password):
            return None
        return _row_to_public_user(row)

    def get_by_id(self, user_id: int) -> dict[str, Any] | None:
        """Fetch a public user record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, preferred_model, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return _row_to_public_user(row) if row is not None else None

    def update_preferred_model(self, user_id: int, model: str | None) -> dict[str, Any] | None:
        """Persist the user's preferred AI model name (or clear it with None/empty)."""
        clean_model = model.strip() if isinstance(model, str) and model.strip() else None
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET preferred_model = ? WHERE id = ?",
                (clean_model, user_id),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, username, email, preferred_model, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return _row_to_public_user(row) if row is not None else None
