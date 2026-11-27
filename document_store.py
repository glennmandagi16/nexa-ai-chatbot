"""SQLite document persistence, PDF/text extraction, and Hybrid RAG retrieval."""

from __future__ import annotations

import io
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json", ".py", ".log"}
DEFAULT_MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
STOP_WORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "how", "why", "can", "could", "would", "should", "about", "into", "your",
    "you", "our", "their", "they", "them", "been", "being", "will", "just",
    "yang", "dan", "dari", "untuk", "dengan", "pada", "adalah", "ini", "itu",
    "apa", "bagaimana", "mengapa", "siapa", "kapan", "dimana",
}

EmbedFn = Callable[[list[str]], list[list[float]]]


class DocumentError(Exception):
    """Raised when document upload, parsing, or lookup fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOP_WORDS]


def _trigrams(text: str) -> Counter[str]:
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if len(normalized) < 3:
        return Counter()
    return Counter(normalized[i : i + 3] for i in range(len(normalized) - 2))


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _trigram_similarity(query_grams: Counter[str], text: str) -> float:
    if not query_grams:
        return 0.0
    doc_grams = _trigrams(text)
    if not doc_grams:
        return 0.0
    overlap = sum(min(cnt, doc_grams[g]) for g, cnt in query_grams.items())
    return overlap / max(sum(query_grams.values()), 1)


def extract_pages(filename: str, raw_bytes: bytes) -> tuple[str, int, list[tuple[int, str]]]:
    """Extract normalized (page_number, text) pairs from PDF or plain-text bytes."""
    clean_name = Path(filename).name.strip()
    if not clean_name:
        raise DocumentError("A valid filename is required.")

    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentError(f"Unsupported file type '{ext or 'unknown'}'. Supported: {supported}.")

    if not raw_bytes:
        raise DocumentError("Uploaded file is empty.")

    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except (PdfReadError, Exception) as exc:
            raise DocumentError("Could not parse this PDF file. Please verify it is a valid PDF.") from exc

        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise DocumentError("Password-protected PDFs are not supported.")
            except Exception as exc:
                raise DocumentError("Password-protected PDFs are not supported.") from exc

        total_pages = len(reader.pages)
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                page_text = _clean_text(page.extract_text() or "")
            except Exception:
                page_text = ""
            if page_text:
                pages.append((idx, page_text))

        if not pages:
            raise DocumentError(
                "No readable text was found in this PDF (scanned image-only PDFs are not supported)."
            )
        return "pdf", total_pages, pages

    decoded = _clean_text(raw_bytes.decode("utf-8", errors="replace"))
    if not decoded:
        raise DocumentError("Uploaded document contains no readable text.")
    return ext.lstrip("."), 1, [(1, decoded)]


def chunk_pages(
    pages: list[tuple[int, str]],
    max_chars: int = 900,
    overlap: int = 150,
) -> list[tuple[int, str]]:
    """Split extracted pages into overlapping chunks while preserving page numbers."""
    chunks: list[tuple[int, str]] = []
    step_overlap = min(overlap, max_chars // 2)

    for page_num, text in pages:
        if len(text) <= max_chars:
            chunks.append((page_num, text))
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + max_chars, text_len)
            if end < text_len:
                window = text[start:end]
                split_at = max(
                    window.rfind("\n\n"),
                    window.rfind(". "),
                    window.rfind("\n"),
                    window.rfind(" "),
                )
                if split_at > max_chars // 3:
                    end = start + split_at + 1

            piece = text[start:end].strip()
            if piece:
                chunks.append((page_num, piece))

            if end >= text_len:
                break
            start = max(end - step_overlap, start + 1)

    return chunks


class DocumentStore:
    """Manages per-user uploaded documents, chunks, embeddings, and Hybrid RAG retrieval."""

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
        """Create document tables and apply lightweight migrations."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT,
                    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
                )
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(document_chunks)").fetchall()
            }
            if "embedding" not in columns:
                conn.execute("ALTER TABLE document_chunks ADD COLUMN embedding TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_doc_chunks_doc_id ON document_chunks (document_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_user_id ON documents (user_id)"
            )
            conn.commit()

    def save_document(
        self,
        user_id: int,
        filename: str,
        raw_bytes: bytes,
        max_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
        embed_fn: EmbedFn | None = None,
    ) -> dict[str, Any]:
        """Extract text, split into chunks, optionally embed, and persist a document."""
        if len(raw_bytes) > max_bytes:
            limit_mb = round(max_bytes / (1024 * 1024), 1)
            raise DocumentError(
                f"File exceeds the {limit_mb} MB upload limit.",
                status_code=413,
            )

        clean_name = Path(filename).name.strip()
        file_type, page_count, pages = extract_pages(clean_name, raw_bytes)
        chunks = chunk_pages(pages)
        char_count = sum(len(text) for _, text in pages)
        created_at = datetime.now(timezone.utc).isoformat()

        embeddings: list[str | None] = [None] * len(chunks)
        if embed_fn is not None and chunks:
            try:
                vectors = embed_fn([chunk_text for _, chunk_text in chunks])
                if len(vectors) == len(chunks):
                    embeddings = [json.dumps(vec) for vec in vectors]
            except Exception:
                pass

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (user_id, filename, file_type, file_size, page_count, char_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, clean_name, file_type, len(raw_bytes), page_count, char_count, created_at),
            )
            doc_id = int(cursor.lastrowid)
            conn.executemany(
                """
                INSERT INTO document_chunks (document_id, chunk_index, page_number, content, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (doc_id, idx, page_num, chunk_text, embeddings[idx])
                    for idx, (page_num, chunk_text) in enumerate(chunks)
                ],
            )
            conn.commit()

        embedded_count = sum(1 for item in embeddings if item is not None)
        return {
            "id": doc_id,
            "filename": clean_name,
            "file_type": file_type,
            "file_size": len(raw_bytes),
            "page_count": page_count,
            "char_count": char_count,
            "chunk_count": len(chunks),
            "embedded_count": embedded_count,
            "created_at": created_at,
        }

    def list_documents(self, user_id: int) -> list[dict[str, Any]]:
        """List all documents uploaded by a given user."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.filename, d.file_type, d.file_size, d.page_count,
                       d.char_count, d.created_at,
                       COUNT(c.id) AS chunk_count,
                       SUM(CASE WHEN c.embedding IS NOT NULL THEN 1 ELSE 0 END) AS embedded_count
                FROM documents d
                LEFT JOIN document_chunks c ON c.document_id = d.id
                WHERE d.user_id = ?
                GROUP BY d.id
                ORDER BY d.id DESC
                """,
                (user_id,),
            ).fetchall()

        return [
            {
                "id": row["id"],
                "filename": row["filename"],
                "file_type": row["file_type"],
                "file_size": row["file_size"],
                "page_count": row["page_count"],
                "char_count": row["char_count"],
                "chunk_count": row["chunk_count"],
                "embedded_count": row["embedded_count"] or 0,
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_rag_stats(self, user_id: int) -> dict[str, int]:
        """Return document, total chunk, and vector-embedded chunk counts for user_id."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(DISTINCT d.id) AS document_count,
                       COUNT(c.id) AS chunk_count,
                       COALESCE(SUM(CASE WHEN c.embedding IS NOT NULL THEN 1 ELSE 0 END), 0) AS embedded_chunk_count
                FROM documents d
                LEFT JOIN document_chunks c ON c.document_id = d.id
                WHERE d.user_id = ?
                """,
                (user_id,),
            ).fetchone()
        return {
            "document_count": int(row["document_count"] or 0),
            "chunk_count": int(row["chunk_count"] or 0),
            "embedded_chunk_count": int(row["embedded_chunk_count"] or 0),
        }

    def reindex_embeddings(self, user_id: int, embed_fn: EmbedFn) -> dict[str, int]:
        """Compute and store vector embeddings for all chunks belonging to user_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.content
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.user_id = ?
                ORDER BY c.id ASC
                """,
                (user_id,),
            ).fetchall()

        if not rows:
            return {"total_chunks": 0, "embedded_chunks": 0}

        batch_size = 16
        embedded = 0
        with self._connect() as conn:
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                vectors = embed_fn([str(r["content"]) for r in batch])
                if len(vectors) != len(batch):
                    continue
                conn.executemany(
                    "UPDATE document_chunks SET embedding = ? WHERE id = ?",
                    [(json.dumps(vec), r["id"]) for r, vec in zip(batch, vectors)],
                )
                embedded += len(batch)
            conn.commit()

        return {"total_chunks": len(rows), "embedded_chunks": embedded}

    def delete_document(self, user_id: int, doc_id: int) -> bool:
        """Delete a document owned by user_id, returning True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE id = ? AND user_id = ?",
                (doc_id, user_id),
            )
            conn.commit()
            return cursor.rowcount > 0

    def retrieve_chunks(
        self,
        user_id: int,
        query: str,
        document_ids: list[int] | None = None,
        query_embedding: list[float] | None = None,
        top_k: int = 4,
        max_total_chars: int = 3600,
    ) -> list[dict[str, Any]]:
        """Rank and return relevant chunks using Hybrid RAG (vector + lexical + trigram)."""
        if document_ids is not None and len(document_ids) == 0:
            return []

        with self._connect() as conn:
            if document_ids is not None:
                placeholders = ",".join("?" for _ in document_ids)
                sql = f"""
                    SELECT c.document_id, d.filename, c.chunk_index, c.page_number, c.content, c.embedding
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE d.user_id = ? AND c.document_id IN ({placeholders})
                    ORDER BY c.document_id ASC, c.chunk_index ASC
                """
                params: list[Any] = [user_id, *document_ids]
            else:
                sql = """
                    SELECT c.document_id, d.filename, c.chunk_index, c.page_number, c.content, c.embedding
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE d.user_id = ?
                    ORDER BY c.document_id ASC, c.chunk_index ASC
                """
                params = [user_id]

            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        query_tokens = _tokenize(query)
        query_grams = _trigrams(query)
        total_docs = len(rows)
        chunk_tokens_list = [_tokenize(row["content"]) for row in rows]

        doc_freq: Counter[str] = Counter()
        for toks in chunk_tokens_list:
            doc_freq.update(set(toks))

        query_lower = query.strip().lower()
        scored: list[tuple[float, int, sqlite3.Row, str]] = []
        used_vector = False

        for idx, (row, toks) in enumerate(zip(rows, chunk_tokens_list)):
            lexical_score = 0.0
            if query_tokens and toks:
                tf = Counter(toks)
                length_norm = 1.0 + math.log(1.0 + len(toks))
                for term in set(query_tokens):
                    if term in tf:
                        idf = math.log((total_docs + 1.0) / (doc_freq[term] + 0.5)) + 1.0
                        lexical_score += (tf[term] / length_norm) * idf
            if len(query_lower) >= 4 and query_lower in row["content"].lower():
                lexical_score += 3.0

            fuzzy_score = _trigram_similarity(query_grams, row["content"]) * 2.0

            vector_score = 0.0
            raw_emb = row["embedding"]
            if query_embedding and raw_emb:
                try:
                    vec = json.loads(raw_emb)
                    if isinstance(vec, list) and len(vec) == len(query_embedding):
                        vector_score = max(0.0, _cosine_similarity(query_embedding, vec)) * 6.0
                        used_vector = True
                except ValueError:
                    pass

            total_score = lexical_score + fuzzy_score + vector_score
            mode = "hybrid-vector" if used_vector and vector_score > 0 else "hybrid-lexical"
            scored.append((total_score, idx, row, mode))

        has_signal = any(item[0] > 0.05 for item in scored)
        if has_signal:
            scored.sort(key=lambda item: (-item[0], item[1]))
        else:
            scored.sort(key=lambda item: item[1])

        selected: list[dict[str, Any]] = []
        total_chars = 0
        for score, _, row, mode in scored:
            content = str(row["content"])
            if selected and (len(selected) >= top_k or total_chars + len(content) > max_total_chars):
                continue
            excerpt = content[:180].rstrip() + ("..." if len(content) > 180 else "")
            selected.append(
                {
                    "document_id": row["document_id"],
                    "filename": row["filename"],
                    "page_number": row["page_number"],
                    "chunk_index": row["chunk_index"],
                    "content": content,
                    "excerpt": excerpt,
                    "score": round(score, 3),
                    "retrieval_mode": mode,
                }
            )
            total_chars += len(content)
            if len(selected) >= top_k:
                break

        return selected
