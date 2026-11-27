"""Unit tests for PDF/text extraction, chunking, and DocumentStore retrieval."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from document_store import DocumentError, DocumentStore, chunk_pages


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a minimal valid PDF in memory with blank pages or readable streams."""
    # Build a minimal PDF containing literal text streams so pypdf extracts exact strings.
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"<< /Type /Catalog /Pages 2 0 R >>")
    pages_placeholder = add_obj(b"")  # id 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in page_texts:
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
            + stream_data
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_placeholder} 0 R "
            f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("latin-1")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_placeholder - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    assert catalog_id == 1

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("latin-1"))
        buf.write(body)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()


def test_save_pdf_and_retrieve_relevant_page(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "docs.db")
    pdf_bytes = _make_pdf_bytes(
        [
            "Introduction to Nexa AI Chatbot architecture and Flask routes.",
            "Budget report Q4 revenue reached 45000 dollars with lower cloud costs.",
            "Appendix describing Python virtual environments and pytest.",
        ]
    )

    doc = store.save_document(user_id=1, filename="report.pdf", raw_bytes=pdf_bytes)
    assert doc["filename"] == "report.pdf"
    assert doc["file_type"] == "pdf"
    assert doc["page_count"] == 3
    assert doc["chunk_count"] == 3

    results = store.retrieve_chunks(
        user_id=1,
        query="What was Q4 revenue in the budget report?",
        document_ids=[doc["id"]],
        top_k=2,
    )
    assert len(results) >= 1
    assert results[0]["page_number"] == 2
    assert "45000" in results[0]["content"]


def test_user_isolation_and_delete(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.save_document(user_id=1, filename="notes.md", raw_bytes=b"Secret project alpha notes.")

    assert len(store.list_documents(user_id=1)) == 1
    assert len(store.list_documents(user_id=2)) == 0
    assert store.retrieve_chunks(user_id=2, query="alpha", document_ids=[doc["id"]]) == []
    assert store.delete_document(user_id=2, doc_id=doc["id"]) is False
    assert store.delete_document(user_id=1, doc_id=doc["id"]) is True
    assert store.list_documents(user_id=1) == []


def test_document_validation_errors(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "docs.db")

    with pytest.raises(DocumentError) as exc_ext:
        store.save_document(user_id=1, filename="image.png", raw_bytes=b"123")
    assert exc_ext.value.status_code == 400

    with pytest.raises(DocumentError) as exc_size:
        store.save_document(user_id=1, filename="big.txt", raw_bytes=b"a" * 200, max_bytes=50)
    assert exc_size.value.status_code == 413

    # Blank PDF (no text) rejected cleanly
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    blank_buf = io.BytesIO()
    writer.write(blank_buf)
    with pytest.raises(DocumentError):
        store.save_document(user_id=1, filename="blank.pdf", raw_bytes=blank_buf.getvalue())


def test_chunk_pages_splits_long_text_with_overlap() -> None:
    long_text = " ".join(f"sentence_{i}." for i in range(250))
    chunks = chunk_pages([(4, long_text)], max_chars=400, overlap=80)
    assert len(chunks) > 2
    assert all(page == 4 for page, _ in chunks)
