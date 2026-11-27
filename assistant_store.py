"""SQLite persistence for v2.0 AI Personal Assistant: conversations, tasks, and notes."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_PRIORITIES = {"low", "medium", "high"}
VALID_TASK_STATUSES = {"todo", "done"}


class AssistantStoreError(Exception):
    """Raised when personal assistant validation or lookup fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate_title(text: str, max_len: int = 56) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return "New Conversation"
    return clean if len(clean) <= max_len else f"{clean[: max_len - 3].rstrip()}..."


class AssistantStore:
    """Manages persistent conversations, messages, tasks, and personal notes in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        """Create conversations, messages, tasks, and notes tables."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    model TEXT,
                    system_prompt TEXT,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model TEXT,
                    sources_json TEXT,
                    stats_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    due_date TEXT,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'todo',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations (user_id, updated_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages (conversation_id, id ASC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_user ON tasks (user_id, status, id DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_notes_user ON notes (user_id, pinned DESC, updated_at DESC)"
            )
            conn.commit()

    # --- Conversations & Messages ---

    def create_conversation(
        self,
        user_id: int,
        title: str = "New Conversation",
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        clean_title = _truncate_title(title)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations (user_id, title, model, system_prompt, pinned, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (user_id, clean_title, model, system_prompt, now, now),
            )
            conv_id = int(cur.lastrowid)
            conn.commit()
        return self.get_conversation(user_id, conv_id)  # type: ignore[return-value]

    def list_conversations(self, user_id: int, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.model, c.system_prompt, c.pinned,
                       c.created_at, c.updated_at, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ?
                GROUP BY c.id
                ORDER BY c.pinned DESC, c.updated_at DESC, c.id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "model": row["model"],
                "system_prompt": row["system_prompt"],
                "pinned": bool(row["pinned"]),
                "message_count": row["message_count"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def get_conversation(self, user_id: int, conv_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            conv = conn.execute(
                """
                SELECT id, title, model, system_prompt, pinned, created_at, updated_at
                FROM conversations
                WHERE id = ? AND user_id = ?
                """,
                (conv_id, user_id),
            ).fetchone()
            if conv is None:
                return None
            msg_rows = conn.execute(
                """
                SELECT id, role, content, model, sources_json, stats_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conv_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for m in msg_rows:
            messages.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "model": m["model"],
                    "sources": json.loads(m["sources_json"]) if m["sources_json"] else [],
                    "stats": json.loads(m["stats_json"]) if m["stats_json"] else None,
                    "created_at": m["created_at"],
                }
            )

        return {
            "id": conv["id"],
            "title": conv["title"],
            "model": conv["model"],
            "system_prompt": conv["system_prompt"],
            "pinned": bool(conv["pinned"]),
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
            "messages": messages,
        }

    def update_conversation(
        self,
        user_id: int,
        conv_id: int,
        title: str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, title, pinned FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            ).fetchone()
            if existing is None:
                return None

            new_title = _truncate_title(title) if title is not None else existing["title"]
            new_pinned = int(pinned) if pinned is not None else existing["pinned"]
            conn.execute(
                "UPDATE conversations SET title = ?, pinned = ?, updated_at = ? WHERE id = ?",
                (new_title, new_pinned, _now_iso(), conv_id),
            )
            conn.commit()
        return self.get_conversation(user_id, conv_id)

    def delete_conversation(self, user_id: int, conv_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def append_turn(
        self,
        user_id: int,
        conv_id: int,
        user_content: str,
        assistant_content: str,
        model: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> bool:
        """Persist a user+assistant exchange and auto-title new conversations."""
        now = _now_iso()
        with self._connect() as conn:
            conv = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            ).fetchone()
            if conv is None:
                return False

            msg_count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                (conv_id,),
            ).fetchone()[0]

            conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, model, sources_json, stats_json, created_at)
                VALUES (?, 'user', ?, NULL, NULL, NULL, ?)
                """,
                (conv_id, user_content, now),
            )
            conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, model, sources_json, stats_json, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?, ?)
                """,
                (
                    conv_id,
                    assistant_content,
                    model,
                    json.dumps(sources) if sources else None,
                    json.dumps(stats) if stats else None,
                    now,
                ),
            )

            new_title = (
                _truncate_title(user_content)
                if msg_count == 0 and conv["title"] == "New Conversation"
                else conv["title"]
            )
            conn.execute(
                "UPDATE conversations SET title = ?, model = COALESCE(?, model), updated_at = ? WHERE id = ?",
                (new_title, model, now, conv_id),
            )
            conn.commit()
            return True

    # --- Tasks ---

    def list_tasks(self, user_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, due_date, priority, status, created_at
                FROM tasks
                WHERE user_id = ?
                ORDER BY CASE WHEN status = 'todo' THEN 0 ELSE 1 END,
                         CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END,
                         id DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def create_task(
        self,
        user_id: int,
        title: str,
        due_date: str | None = None,
        priority: str = "medium",
    ) -> dict[str, Any]:
        clean_title = title.strip()
        if not clean_title:
            raise AssistantStoreError("Task title cannot be empty.")
        clean_priority = priority.strip().lower()
        if clean_priority not in VALID_PRIORITIES:
            raise AssistantStoreError("Priority must be 'low', 'medium', or 'high'.")
        clean_due = due_date.strip() if isinstance(due_date, str) and due_date.strip() else None

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (user_id, title, due_date, priority, status, created_at)
                VALUES (?, ?, ?, ?, 'todo', ?)
                """,
                (user_id, clean_title, clean_due, clean_priority, _now_iso()),
            )
            task_id = int(cur.lastrowid)
            conn.commit()
            row = conn.execute(
                "SELECT id, title, due_date, priority, status, created_at FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def update_task(
        self,
        user_id: int,
        task_id: int,
        title: str | None = None,
        due_date: str | None = None,
        priority: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, title, due_date, priority, status, created_at FROM tasks WHERE id = ? AND user_id = ?",
                (task_id, user_id),
            ).fetchone()
            if existing is None:
                return None

            new_title = title.strip() if isinstance(title, str) and title.strip() else existing["title"]
            new_due = (
                (due_date.strip() or None)
                if due_date is not None
                else existing["due_date"]
            )
            new_priority = existing["priority"]
            if priority is not None:
                cand = priority.strip().lower()
                if cand not in VALID_PRIORITIES:
                    raise AssistantStoreError("Priority must be 'low', 'medium', or 'high'.")
                new_priority = cand

            new_status = existing["status"]
            if status is not None:
                cand_status = status.strip().lower()
                if cand_status not in VALID_TASK_STATUSES:
                    raise AssistantStoreError("Status must be 'todo' or 'done'.")
                new_status = cand_status

            conn.execute(
                "UPDATE tasks SET title = ?, due_date = ?, priority = ?, status = ? WHERE id = ?",
                (new_title, new_due, new_priority, new_status, task_id),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, title, due_date, priority, status, created_at FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def delete_task(self, user_id: int, task_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ? AND user_id = ?", (task_id, user_id))
            conn.commit()
            return cur.rowcount > 0

    # --- Notes ---

    def list_notes(self, user_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, content, pinned, created_at, updated_at
                FROM notes
                WHERE user_id = ?
                ORDER BY pinned DESC, updated_at DESC, id DESC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "content": r["content"],
                "pinned": bool(r["pinned"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def create_note(
        self,
        user_id: int,
        title: str,
        content: str,
        pinned: bool = False,
    ) -> dict[str, Any]:
        clean_title = title.strip() or "Untitled Note"
        clean_content = content.strip()
        if not clean_content:
            raise AssistantStoreError("Note content cannot be empty.")
        now = _now_iso()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO notes (user_id, title, content, pinned, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, clean_title, clean_content, int(bool(pinned)), now, now),
            )
            note_id = int(cur.lastrowid)
            conn.commit()
            row = conn.execute(
                "SELECT id, title, content, pinned, created_at, updated_at FROM notes WHERE id = ?",
                (note_id,),
            ).fetchone()
        return {
            "id": row["id"],
            "title": row["title"],
            "content": row["content"],
            "pinned": bool(row["pinned"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def update_note(
        self,
        user_id: int,
        note_id: int,
        title: str | None = None,
        content: str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, title, content, pinned FROM notes WHERE id = ? AND user_id = ?",
                (note_id, user_id),
            ).fetchone()
            if existing is None:
                return None

            new_title = title.strip() if isinstance(title, str) and title.strip() else existing["title"]
            new_content = content.strip() if isinstance(content, str) and content.strip() else existing["content"]
            new_pinned = int(bool(pinned)) if pinned is not None else existing["pinned"]
            conn.execute(
                "UPDATE notes SET title = ?, content = ?, pinned = ?, updated_at = ? WHERE id = ?",
                (new_title, new_content, new_pinned, _now_iso(), note_id),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, title, content, pinned, created_at, updated_at FROM notes WHERE id = ?",
                (note_id,),
            ).fetchone()
        return {
            "id": row["id"],
            "title": row["title"],
            "content": row["content"],
            "pinned": bool(row["pinned"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def delete_note(self, user_id: int, note_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM notes WHERE id = ? AND user_id = ?", (note_id, user_id))
            conn.commit()
            return cur.rowcount > 0

    # --- Assistant Context & Dashboard Summary ---

    def build_assistant_context(self, user_id: int) -> str | None:
        """Build a compact summary of open tasks and pinned notes for personalized chat."""
        tasks = [t for t in self.list_tasks(user_id) if t["status"] == "todo"][:8]
        notes = self.list_notes(user_id)
        pinned_notes = [n for n in notes if n["pinned"]][:4] or notes[:2]

        if not tasks and not pinned_notes:
            return None

        sections: list[str] = [
            "Personal Assistant Context for the current user (use only when relevant):"
        ]
        if tasks:
            task_lines = [
                f"- [{t['priority']}] {t['title']}" + (f" (due {t['due_date']})" if t["due_date"] else "")
                for t in tasks
            ]
            sections.append("Open Tasks:\n" + "\n".join(task_lines))

        if pinned_notes:
            note_lines = [f"- {n['title']}: {n['content'][:220]}" for n in pinned_notes]
            sections.append("Personal Notes:\n" + "\n".join(note_lines))

        return "\n\n".join(sections)

    def get_dashboard_summary(self, user_id: int) -> dict[str, Any]:
        """Return aggregated counts and recent items for the Personal Assistant Dashboard."""
        conversations = self.list_conversations(user_id, limit=8)
        tasks = self.list_tasks(user_id)
        notes = self.list_notes(user_id)

        with self._connect() as conn:
            counts = conn.execute(
                """
                SELECT COUNT(DISTINCT c.id) AS total_conversations,
                       COUNT(m.id) AS total_messages
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ?
                """,
                (user_id,),
            ).fetchone()

        open_tasks = sum(1 for t in tasks if t["status"] == "todo")
        done_tasks = sum(1 for t in tasks if t["status"] == "done")

        return {
            "stats": {
                "total_conversations": int(counts["total_conversations"] or 0),
                "total_messages": int(counts["total_messages"] or 0),
                "open_tasks": open_tasks,
                "done_tasks": done_tasks,
                "total_notes": len(notes),
            },
            "recent_conversations": conversations,
            "tasks": tasks,
            "notes": notes,
        }
