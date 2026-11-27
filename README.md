# Nexa AI Chatbot v2.0

A local AI chatbot and personal assistant built with **Python**, **Flask**, and **Ollama**, featuring user authentication, multi-model management, real-time streaming, Hybrid RAG, and an AI Personal Assistant Dashboard.

## Features

- **v2.0 — AI Personal Assistant & Dashboard**:
  - **Assistant Dashboard (`/dashboard`)**: Dedicated overview showing active conversations, messages sent, task counters, and RAG knowledge metrics.
  - **Task Manager**: Create, schedule, and track to-do items with priorities (`high`, `medium`, `low`) and due dates.
  - **Personal Notes & Memory**: Save personal instructions, snippets, and project context. Pinned notes are automatically provided to Nexa as assistant background context during chat.
  - **Persistent Conversation History**: Multi-chat session management with a retractable sidebar in the chat UI, auto-titling, message history retrieval, and conversation deletion.
- **v1.5 — Retrieval-Augmented Generation (RAG)**:
  - **Hybrid Search**: Combines dense vector embeddings via Ollama (`/api/embed` with `all-minilm` or `nomic-embed-text`) and lexical BM25/trigram keyword search.
  - **RAG Knowledge Hub**: Dedicated modal to inspect indexed documents, view embedded chunk ratios, search your document knowledge base, and trigger full embedding reindexing on demand (`POST /api/rag/reindex`).
  - **Grounded Chat**: Automatically embeds incoming user queries, pulls the most relevant chunk excerpts, formats citation prompts, and highlights `[filename · p. N]` sources in assistant bubbles.
- **v1.4 — Upload PDF & Document Q&A**:
  - Upload PDFs and text files (`.pdf`, `.txt`, `.md`, `.csv`, `.json`, `.py`, `.log`) with page-by-page text extraction (`pypdf`) and interactive citation badges.
- **v1.3 — Streaming AI Responses**:
  - Real-time SSE token streaming with `requestAnimationFrame`-coalesced markdown rendering, animated streaming cursor, live throughput telemetry (`tok/s`), smart auto-scroll, and **Stream: ON / OFF** toggle.
- **v1.2 — Multiple AI Models**:
  - Rich model selector with metadata, per-user preferred model persistence, **Manage Models** modal with live `/api/models/pull`, **Compare Mode**, and per-message model tags.
- **v1.1 — User Authentication & Registration**:
  - Account registration (`/register`), sign-in (`/login`), salted password hashing, HTTP-only session cookies, CSRF-protected forms, and sign-out (`POST /logout`).
- **v1.0 — Flask + Ollama Chat**:
  - Basic local LLM inference, customizable system prompt, markdown & code block copy buttons, and starter prompts.

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running locally ([ollama.com](https://ollama.com))

Pull a lightweight model before chatting:

```bash
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b
```

## Setup & Run

1. **Create and activate a virtual environment** (a `.venv` is already set up in this workspace):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment (optional)**:

   Copy `.env.example` to `.env` and adjust `SECRET_KEY`, `OLLAMA_MODEL`, or `MAX_DOCUMENT_SIZE_MB` as needed:

   ```powershell
   Copy-Item .env.example .env
   ```

4. **Start the Flask server**:

   ```powershell
   python app.py
   ```

   Open `http://127.0.0.1:5000` in your browser.

## Running Tests

```powershell
pytest -v
```

## Routes & API Endpoints

- `GET /register`, `POST /register` — Create a new user account.
- `GET /login`, `POST /login` — Sign in with username or email.
- `POST /logout` — Sign out and clear the session.
- `GET /` — Protected chat web interface.
- `GET /api/auth/me` — Returns the currently authenticated user.
- `PUT /api/auth/preferences` — Saves the user's `preferred_model`.
- `GET /api/documents` — Lists documents uploaded by the current user.
- `POST /api/documents` — Uploads and indexes a PDF or text file (`multipart/form-data`).
- `DELETE /api/documents/<id>` — Deletes an uploaded document owned by the current user.
- `GET /api/health` — Returns Flask health, authentication status, Ollama connection status, and model catalog.
- `GET /api/models` — Lists installed models and recommended catalog (requires auth).
- `POST /api/models/show` — Returns model details from Ollama `/api/show` (requires auth).
- `POST /api/models/pull` — Streams Ollama `/api/pull` download progress via SSE (requires auth).
- `POST /api/chat` — Sends conversation `messages` (and optional `document_ids`) to Ollama (requires auth).
