"""Tests for v1.5 Hybrid RAG: embeddings, search, status, and reindexing."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app import create_app
from document_store import DocumentStore
from tests.test_app import FakeOllamaClient, _extract_csrf


def test_document_store_hybrid_vector_retrieval(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "rag.db")

    # Mock embedder that creates distinct 3-dim vectors
    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            if "financial" in t.lower() or "revenue" in t.lower():
                vecs.append([0.9, 0.1, 0.0])
            elif "architecture" in t.lower():
                vecs.append([0.0, 0.9, 0.1])
            else:
                vecs.append([0.1, 0.1, 0.8])
        return vecs

    doc1 = store.save_document(
        user_id=1,
        filename="report.txt",
        raw_bytes=b"Q4 financial revenue surged by 30 percent across divisions.",
        embed_fn=fake_embed,
    )
    doc2 = store.save_document(
        user_id=1,
        filename="system.txt",
        raw_bytes=b"Nexa software architecture utilizes Flask blueprints and Ollama.",
        embed_fn=fake_embed,
    )

    stats = store.get_rag_stats(user_id=1)
    assert stats["document_count"] == 2
    assert stats["chunk_count"] == 2
    assert stats["embedded_chunk_count"] == 2

    # Query with vector close to financial
    query_vec = [0.85, 0.15, 0.0]
    hits = store.retrieve_chunks(
        user_id=1,
        query="What is the fiscal growth?",
        query_embedding=query_vec,
        top_k=1,
    )
    assert len(hits) == 1
    assert hits[0]["document_id"] == doc1["id"]
    assert hits[0]["retrieval_mode"] == "hybrid-vector"


def test_api_rag_endpoints(tmp_path: Path) -> None:
    fake_ollama = FakeOllamaClient()
    fake_ollama.embed = MagicMock(return_value=[[0.5, 0.5, 0.5]])

    flask_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-key",
            "DATABASE_PATH": str(tmp_path / "rag_api.db"),
            "OLLAMA_MODEL": "llama3.2:1b",
            "OLLAMA_EMBED_MODEL": "all-minilm",
        }
    )
    flask_app.extensions["ollama_client"] = fake_ollama
    client = flask_app.test_client()

    # Register user
    reg = client.post(
        "/register",
        json={"username": "raguser", "email": "rag@example.com", "password": "password123", "confirm_password": "password123"},
    )
    assert reg.status_code == 201

    # Upload document
    up = client.post(
        "/api/documents",
        data={"file": (io.BytesIO(b"Quarterly sales report figures for 2026."), "sales.txt")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 201
    doc_id = up.get_json()["document"]["id"]

    # Check RAG status
    status_res = client.get("/api/rag/status")
    assert status_res.status_code == 200
    status_data = status_res.get_json()
    assert status_data["document_count"] == 1
    assert status_data["embed_model"] == "all-minilm"

    # Search knowledge endpoint
    search_res = client.get("/api/documents/search?q=quarterly")
    assert search_res.status_code == 200
    search_data = search_res.get_json()
    assert len(search_data["results"]) == 1
    assert search_data["results"][0]["filename"] == "sales.txt"

    # Reindex embeddings endpoint
    reindex_res = client.post("/api/rag/reindex")
    assert reindex_res.status_code == 200
    reindex_data = reindex_res.get_json()
    assert reindex_data["embedded_chunks"] == 1
