"""Nexa AI Chatbot v2.0 - Flask AI Personal Assistant, Dashboard, RAG, and Multi-Model Ollama."""

from __future__ import annotations

import hmac
import json
import os
import secrets
from datetime import timedelta
from functools import wraps
from typing import Any, Callable

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    stream_with_context,
    url_for,
)

from assistant_store import AssistantStore, AssistantStoreError
from auth_db import AuthError, UserStore
from document_store import DEFAULT_MAX_DOCUMENT_BYTES, DocumentError, DocumentStore, EmbedFn
from ollama_client import RECOMMENDED_MODELS, OllamaClient, OllamaError

APP_VERSION = "2.0.0"
VALID_ROLES = {"system", "user", "assistant"}


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _parse_model_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _extract_response_stats(chunk: dict[str, Any]) -> dict[str, Any] | None:
    """Extract token counts, duration, and throughput from a completed Ollama response."""
    if not chunk.get("done"):
        return None

    eval_count = chunk.get("eval_count")
    prompt_eval_count = chunk.get("prompt_eval_count")
    eval_duration = chunk.get("eval_duration")
    total_duration = chunk.get("total_duration")
    done_reason = chunk.get("done_reason")

    duration_sec = (
        round(total_duration / 1_000_000_000, 2)
        if isinstance(total_duration, (int, float)) and total_duration > 0
        else None
    )
    tokens_per_sec = (
        round(eval_count / (eval_duration / 1_000_000_000), 1)
        if isinstance(eval_count, (int, float))
        and isinstance(eval_duration, (int, float))
        and eval_duration > 0
        else None
    )

    stats = {
        "eval_count": eval_count,
        "prompt_eval_count": prompt_eval_count,
        "duration_sec": duration_sec,
        "tokens_per_sec": tokens_per_sec,
        "done_reason": done_reason,
    }
    if any(value is not None for value in stats.values()):
        return stats
    return None


def _build_document_context(chunks: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Format retrieved chunks into a grounded prompt section and citation metadata."""
    context_sections: list[str] = []
    sources: list[dict[str, Any]] = []
    seen_citations: set[tuple[int, int]] = set()

    for chunk in chunks:
        filename = chunk["filename"]
        page_num = int(chunk["page_number"])
        context_sections.append(f"[{filename}, p. {page_num}]\n{chunk['content']}")

        key = (int(chunk["document_id"]), page_num)
        if key not in seen_citations:
            seen_citations.add(key)
            sources.append(
                {
                    "document_id": chunk["document_id"],
                    "filename": filename,
                    "page_number": page_num,
                    "excerpt": chunk["excerpt"],
                    "score": chunk.get("score"),
                    "retrieval_mode": chunk.get("retrieval_mode", "hybrid-lexical"),
                }
            )

    instruction = (
        "Use the following retrieved RAG document excerpts to answer the user's question accurately. "
        "Cite sources inline as [filename, p. N] when referencing facts from the excerpts. "
        "If the excerpts do not contain the answer, clearly say so.\n\n"
        "--- RAG DOCUMENT CONTEXT ---\n"
        + "\n\n".join(context_sections)
        + "\n--- END RAG DOCUMENT CONTEXT ---"
    )
    return instruction, sources


def _safe_next_url(next_url: str | None, fallback: str) -> str:
    """Allow only local relative redirect paths to avoid open-redirect issues."""
    if not next_url:
        return fallback
    candidate = next_url.strip()
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    return fallback


def _validate_messages(raw_messages: Any) -> tuple[list[dict[str, str]] | None, str | None]:
    """Validate and normalize the incoming chat message history."""
    if not isinstance(raw_messages, list) or not raw_messages:
        return None, "'messages' must be a non-empty list."

    normalized: list[dict[str, str]] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            return None, f"Message at index {idx} must be an object."
        role = item.get("role")
        content = item.get("content")
        if role not in VALID_ROLES:
            return None, f"Message at index {idx} has invalid role '{role}'."
        if not isinstance(content, str) or not content.strip():
            return None, f"Message at index {idx} must have non-empty text 'content'."
        normalized.append({"role": role, "content": content.strip()})

    return normalized, None


def _build_recommended_catalog(
    installed_names: list[str],
    extra_models: list[str],
) -> list[dict[str, Any]]:
    """Build a curated list of models annotated with whether each is already installed."""
    installed_set = set(installed_names)
    seen: set[str] = set()
    catalog: list[dict[str, Any]] = []

    for entry in RECOMMENDED_MODELS:
        name = entry["name"]
        seen.add(name)
        is_installed = name in installed_set or f"{name}:latest" in installed_set
        catalog.append(
            {
                "name": name,
                "description": entry["description"],
                "installed": is_installed,
            }
        )

    for extra in extra_models:
        if extra in seen:
            continue
        seen.add(extra)
        is_installed = extra in installed_set or f"{extra}:latest" in installed_set
        catalog.append(
            {
                "name": extra,
                "description": "Configured via OLLAMA_MODELS",
                "installed": is_installed,
            }
        )

    return catalog


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application."""
    load_dotenv()

    app = Flask(__name__)
    import tempfile

    default_db_path = (
        os.path.join(tempfile.gettempdir(), "nexa.db")
        if os.getenv("VERCEL")
        else os.path.join(app.instance_path, "nexa.db")
    )
    secret_key = (
        os.getenv("SECRET_KEY")
        or os.getenv("FLASK_SECRET_KEY")
        or secrets.token_hex(32)
    )

    app.config.update(
        {
            "APP_VERSION": APP_VERSION,
            "SECRET_KEY": secret_key,
            "SESSION_COOKIE_HTTPONLY": True,
            "SESSION_COOKIE_SAMESITE": "Lax",
            "PERMANENT_SESSION_LIFETIME": timedelta(days=7),
            "CSRF_ENABLED": True,
            "DATABASE_PATH": os.getenv("DATABASE_PATH", default_db_path),
            "MAX_DOCUMENT_BYTES": int(
                float(os.getenv("MAX_DOCUMENT_SIZE_MB", "10")) * 1024 * 1024
            )
            if os.getenv("MAX_DOCUMENT_SIZE_MB")
            else DEFAULT_MAX_DOCUMENT_BYTES,
            "OLLAMA_BASE_URL": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            "OLLAMA_MODEL": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
            "OLLAMA_EMBED_MODEL": os.getenv("OLLAMA_EMBED_MODEL", "all-minilm"),
            "OLLAMA_MODELS": _parse_model_list(os.getenv("OLLAMA_MODELS", "")),
            "OLLAMA_TIMEOUT": float(os.getenv("OLLAMA_TIMEOUT", "120")),
            "SYSTEM_PROMPT": os.getenv(
                "SYSTEM_PROMPT",
                "You are Nexa, a helpful, concise, and accurate AI assistant.",
            ),
        }
    )
    if config:
        app.config.update(config)

    db_path = app.config["DATABASE_PATH"]
    app.extensions["user_store"] = UserStore(db_path)
    app.extensions["document_store"] = DocumentStore(db_path)
    app.extensions["assistant_store"] = AssistantStore(db_path)

    if "ollama_client" not in app.extensions:
        app.extensions["ollama_client"] = OllamaClient(
            base_url=app.config["OLLAMA_BASE_URL"],
            default_model=app.config["OLLAMA_MODEL"],
            timeout=app.config["OLLAMA_TIMEOUT"],
        )

    def get_client() -> OllamaClient:
        return app.extensions["ollama_client"]

    def get_user_store() -> UserStore:
        return app.extensions["user_store"]

    def get_document_store() -> DocumentStore:
        return app.extensions["document_store"]

    def get_assistant_store() -> AssistantStore:
        return app.extensions["assistant_store"]

    def get_effective_default_model() -> str:
        if g.current_user and g.current_user.get("preferred_model"):
            return str(g.current_user["preferred_model"])
        return str(app.config["OLLAMA_MODEL"])

    def resolve_embed_fn() -> tuple[EmbedFn | None, str]:
        embed_model = str(app.config.get("OLLAMA_EMBED_MODEL") or "all-minilm").strip()
        client = get_client()
        if not hasattr(client, "embed"):
            return None, embed_model

        def _embed(texts: list[str]) -> list[list[float]]:
            return client.embed(texts, model=embed_model)

        return _embed, embed_model

    def try_embed_query(query: str) -> list[float] | None:
        embed_fn, _ = resolve_embed_fn()
        if embed_fn is None or not query.strip():
            return None
        try:
            vectors = embed_fn([query])
            return vectors[0] if vectors else None
        except Exception:
            return None

    def get_csrf_token() -> str:
        token = session.get("_csrf_token")
        if not token:
            token = secrets.token_urlsafe(32)
            session["_csrf_token"] = token
        return token

    app.jinja_env.globals["csrf_token"] = get_csrf_token

    def verify_form_csrf() -> bool:
        if not app.config.get("CSRF_ENABLED", True):
            return True
        expected = session.get("_csrf_token", "")
        submitted = request.form.get("csrf_token", "")
        return bool(expected and submitted and hmac.compare_digest(expected, submitted))

    def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if g.current_user is None:
                if request.path.startswith("/api/") or request.is_json:
                    return jsonify({"error": "Authentication required."}), 401
                next_path = request.full_path.rstrip("?")
                return redirect(url_for("login", next=next_path))
            return view(*args, **kwargs)

        return wrapped

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        if user_id is None:
            g.current_user = None
            return
        user = get_user_store().get_by_id(int(user_id))
        if user is None:
            session.pop("user_id", None)
        g.current_user = user

    # --- Auth Pages & Routes ---

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if request.method == "GET":
            if g.current_user is not None:
                return redirect(url_for("index"))
            return render_template(
                "login.html",
                app_version=app.config["APP_VERSION"],
                next_url=request.args.get("next", ""),
            )

        is_json = request.is_json
        if not is_json and not verify_form_csrf():
            return (
                render_template(
                    "login.html",
                    app_version=app.config["APP_VERSION"],
                    error="Your session expired. Please refresh and try again.",
                    next_url=request.form.get("next", ""),
                ),
                400,
            )

        if is_json:
            payload = request.get_json(silent=True) or {}
            identifier = str(payload.get("identifier") or payload.get("username") or "")
            password = str(payload.get("password") or "")
        else:
            identifier = request.form.get("identifier", "")
            password = request.form.get("password", "")

        user = get_user_store().authenticate(identifier=identifier, password=password)
        if user is None:
            error_msg = "Invalid username/email or password."
            if is_json:
                return jsonify({"error": error_msg}), 401
            return (
                render_template(
                    "login.html",
                    app_version=app.config["APP_VERSION"],
                    error=error_msg,
                    identifier=identifier,
                    next_url=request.form.get("next", ""),
                ),
                401,
            )

        session.clear()
        session["user_id"] = user["id"]
        session.permanent = True

        if is_json:
            return jsonify({"user": user}), 200
        target = _safe_next_url(request.form.get("next"), url_for("index"))
        return redirect(target)

    @app.route("/register", methods=["GET", "POST"])
    def register() -> Any:
        if request.method == "GET":
            if g.current_user is not None:
                return redirect(url_for("index"))
            return render_template("register.html", app_version=app.config["APP_VERSION"])

        is_json = request.is_json
        if not is_json and not verify_form_csrf():
            return (
                render_template(
                    "register.html",
                    app_version=app.config["APP_VERSION"],
                    error="Your session expired. Please refresh and try again.",
                ),
                400,
            )

        if is_json:
            payload = request.get_json(silent=True) or {}
            username = str(payload.get("username") or "")
            email = str(payload.get("email") or "")
            password = str(payload.get("password") or "")
            confirm_password = payload.get("confirm_password")
            if confirm_password is not None:
                confirm_password = str(confirm_password)
        else:
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

        try:
            user = get_user_store().create_user(
                username=username,
                email=email,
                password=password,
                confirm_password=confirm_password,
            )
        except AuthError as exc:
            if is_json:
                return jsonify({"error": str(exc)}), exc.status_code
            return (
                render_template(
                    "register.html",
                    app_version=app.config["APP_VERSION"],
                    error=str(exc),
                    username=username,
                    email=email,
                ),
                exc.status_code,
            )

        session.clear()
        session["user_id"] = user["id"]
        session.permanent = True

        if is_json:
            return jsonify({"user": user}), 201
        return redirect(url_for("index"))

    @app.post("/logout")
    def logout() -> Any:
        is_json = request.is_json
        if not is_json and not verify_form_csrf():
            return jsonify({"error": "Invalid CSRF token."}), 400
        session.clear()
        if is_json:
            return jsonify({"message": "Signed out."}), 200
        return redirect(url_for("login"))

    @app.get("/api/auth/me")
    @login_required
    def api_auth_me() -> Response:
        return jsonify({"user": g.current_user})

    @app.put("/api/auth/preferences")
    @login_required
    def api_auth_preferences() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        preferred_model = payload.get("preferred_model")
        if preferred_model is not None and not isinstance(preferred_model, str):
            return jsonify({"error": "'preferred_model' must be a string or null."}), 400
        if isinstance(preferred_model, str) and len(preferred_model.strip()) > 120:
            return jsonify({"error": "'preferred_model' is too long."}), 400

        updated = get_user_store().update_preferred_model(
            user_id=int(g.current_user["id"]),
            model=preferred_model,
        )
        g.current_user = updated
        return jsonify({"user": updated})

    # --- Main Views ---

    @app.get("/")
    @login_required
    def index() -> str:
        return render_template(
            "index.html",
            app_version=app.config["APP_VERSION"],
            default_model=get_effective_default_model(),
            default_system_prompt=app.config["SYSTEM_PROMPT"],
            current_user=g.current_user,
        )

    @app.get("/dashboard")
    @login_required
    def dashboard() -> str:
        return render_template(
            "dashboard.html",
            app_version=app.config["APP_VERSION"],
            default_model=get_effective_default_model(),
            embed_model=app.config["OLLAMA_EMBED_MODEL"],
            current_user=g.current_user,
        )

    # --- Health & Models ---

    @app.get("/api/health")
    def api_health() -> Response:
        health = get_client().health_check()
        installed_names = health["models"]
        return jsonify(
            {
                "status": "ok" if health["connected"] else "degraded",
                "version": app.config["APP_VERSION"],
                "authenticated": g.current_user is not None,
                "ollama_connected": health["connected"],
                "ollama_base_url": app.config["OLLAMA_BASE_URL"],
                "default_model": get_effective_default_model(),
                "embed_model": app.config["OLLAMA_EMBED_MODEL"],
                "models": installed_names,
                "model_details": health.get("model_details", []),
                "recommended_models": _build_recommended_catalog(
                    installed_names,
                    app.config.get("OLLAMA_MODELS") or [],
                ),
                "error": health.get("error"),
            }
        )

    @app.get("/api/models")
    @login_required
    def api_models() -> tuple[Response, int] | Response:
        try:
            models = get_client().list_models()
        except OllamaError as exc:
            return jsonify({"error": str(exc), "models": []}), exc.status_code

        installed_names = [m["name"] for m in models]
        return jsonify(
            {
                "models": models,
                "recommended_models": _build_recommended_catalog(
                    installed_names,
                    app.config.get("OLLAMA_MODELS") or [],
                ),
                "default_model": get_effective_default_model(),
            }
        )

    @app.post("/api/models/show")
    @login_required
    def api_models_show() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
            return jsonify({"error": "'model' must be a non-empty string."}), 400
        model_name = payload["model"].strip()
        if not model_name:
            return jsonify({"error": "'model' must be a non-empty string."}), 400

        try:
            info = get_client().show_model(model_name)
        except OllamaError as exc:
            return jsonify({"error": str(exc)}), exc.status_code

        return jsonify(info)

    @app.post("/api/models/pull")
    @login_required
    def api_models_pull() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
            return jsonify({"error": "'model' must be a non-empty string."}), 400
        model_name = payload["model"].strip()
        if not model_name or len(model_name) > 120:
            return jsonify({"error": "Invalid model name."}), 400

        try:
            chunks = get_client().stream_pull(model_name)
        except OllamaError as exc:
            return jsonify({"error": str(exc)}), exc.status_code

        def pull_stream():
            try:
                for chunk in chunks:
                    total = chunk.get("total")
                    completed = chunk.get("completed")
                    percent = None
                    if isinstance(total, (int, float)) and total > 0 and isinstance(completed, (int, float)):
                        percent = min(100, round((completed / total) * 100))
                    status = str(chunk.get("status") or "")
                    event = {
                        "model": model_name,
                        "status": status,
                        "total": total,
                        "completed": completed,
                        "percent": percent,
                        "done": status == "success",
                    }
                    yield f"data: {json.dumps(event)}\n\n"
            except OllamaError as exc:
                yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"

        return Response(
            stream_with_context(pull_stream()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Documents & v1.5 RAG ---

    @app.get("/api/documents")
    @login_required
    def api_list_documents() -> Response:
        docs = get_document_store().list_documents(int(g.current_user["id"]))
        return jsonify({"documents": docs})

    @app.post("/api/documents")
    @login_required
    def api_upload_document() -> tuple[Response, int] | Response:
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "Please select a PDF or text file to upload."}), 400

        raw_bytes = uploaded.read()
        embed_fn, _ = resolve_embed_fn()
        try:
            doc = get_document_store().save_document(
                user_id=int(g.current_user["id"]),
                filename=uploaded.filename,
                raw_bytes=raw_bytes,
                max_bytes=int(app.config["MAX_DOCUMENT_BYTES"]),
                embed_fn=embed_fn,
            )
        except DocumentError as exc:
            return jsonify({"error": str(exc)}), exc.status_code

        return jsonify({"document": doc}), 201

    @app.delete("/api/documents/<int:doc_id>")
    @login_required
    def api_delete_document(doc_id: int) -> tuple[Response, int] | Response:
        deleted = get_document_store().delete_document(
            user_id=int(g.current_user["id"]),
            doc_id=doc_id,
        )
        if not deleted:
            return jsonify({"error": "Document not found."}), 404
        return jsonify({"deleted": doc_id})

    @app.get("/api/documents/search")
    @login_required
    def api_search_documents() -> tuple[Response, int] | Response:
        query = (request.args.get("q") or "").strip()
        if not query:
            return jsonify({"error": "Query parameter 'q' is required."}), 400

        query_embedding = try_embed_query(query)
        results = get_document_store().retrieve_chunks(
            user_id=int(g.current_user["id"]),
            query=query,
            query_embedding=query_embedding,
            top_k=6,
        )
        mode = (
            "hybrid-vector"
            if any(r.get("retrieval_mode") == "hybrid-vector" for r in results)
            else "hybrid-lexical"
        )
        return jsonify({"query": query, "retrieval_mode": mode, "results": results})

    @app.get("/api/rag/status")
    @login_required
    def api_rag_status() -> Response:
        rag_stats = get_document_store().get_rag_stats(int(g.current_user["id"]))
        embed_model = str(app.config.get("OLLAMA_EMBED_MODEL") or "all-minilm")
        return jsonify(
            {
                **rag_stats,
                "embed_model": embed_model,
                "vector_ready": rag_stats["embedded_chunk_count"] > 0,
            }
        )

    @app.post("/api/rag/reindex")
    @login_required
    def api_rag_reindex() -> tuple[Response, int] | Response:
        embed_fn, embed_model = resolve_embed_fn()
        if embed_fn is None:
            return jsonify({"error": "Embedding client is not configured."}), 503

        try:
            result = get_document_store().reindex_embeddings(
                user_id=int(g.current_user["id"]),
                embed_fn=embed_fn,
            )
        except OllamaError as exc:
            return jsonify({"error": f"{exc} (embedding model: {embed_model})"}), exc.status_code

        return jsonify({**result, "embed_model": embed_model})

    # --- v2.0 Personal Assistant: Conversations, Tasks, Notes & Dashboard ---

    @app.get("/api/conversations")
    @login_required
    def api_list_conversations() -> Response:
        items = get_assistant_store().list_conversations(int(g.current_user["id"]))
        return jsonify({"conversations": items})

    @app.post("/api/conversations")
    @login_required
    def api_create_conversation() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        title = str(payload.get("title") or "New Conversation")
        model = payload.get("model")
        system_prompt = payload.get("system_prompt")
        conv = get_assistant_store().create_conversation(
            user_id=int(g.current_user["id"]),
            title=title,
            model=model if isinstance(model, str) else None,
            system_prompt=system_prompt if isinstance(system_prompt, str) else None,
        )
        return jsonify({"conversation": conv}), 201

    @app.get("/api/conversations/<int:conv_id>")
    @login_required
    def api_get_conversation(conv_id: int) -> tuple[Response, int] | Response:
        conv = get_assistant_store().get_conversation(int(g.current_user["id"]), conv_id)
        if conv is None:
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify({"conversation": conv})

    @app.patch("/api/conversations/<int:conv_id>")
    @login_required
    def api_update_conversation(conv_id: int) -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        title = payload.get("title")
        pinned = payload.get("pinned")
        if title is not None and not isinstance(title, str):
            return jsonify({"error": "'title' must be a string."}), 400
        if pinned is not None and not isinstance(pinned, bool):
            return jsonify({"error": "'pinned' must be a boolean."}), 400

        conv = get_assistant_store().update_conversation(
            user_id=int(g.current_user["id"]),
            conv_id=conv_id,
            title=title,
            pinned=pinned,
        )
        if conv is None:
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify({"conversation": conv})

    @app.delete("/api/conversations/<int:conv_id>")
    @login_required
    def api_delete_conversation(conv_id: int) -> tuple[Response, int] | Response:
        if not get_assistant_store().delete_conversation(int(g.current_user["id"]), conv_id):
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify({"deleted": conv_id})

    @app.get("/api/tasks")
    @login_required
    def api_list_tasks() -> Response:
        tasks = get_assistant_store().list_tasks(int(g.current_user["id"]))
        return jsonify({"tasks": tasks})

    @app.post("/api/tasks")
    @login_required
    def api_create_task() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        try:
            task = get_assistant_store().create_task(
                user_id=int(g.current_user["id"]),
                title=str(payload.get("title") or ""),
                due_date=payload.get("due_date") if isinstance(payload.get("due_date"), str) else None,
                priority=str(payload.get("priority") or "medium"),
            )
        except AssistantStoreError as exc:
            return jsonify({"error": str(exc)}), exc.status_code
        return jsonify({"task": task}), 201

    @app.patch("/api/tasks/<int:task_id>")
    @login_required
    def api_update_task(task_id: int) -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        try:
            task = get_assistant_store().update_task(
                user_id=int(g.current_user["id"]),
                task_id=task_id,
                title=payload.get("title") if isinstance(payload.get("title"), str) else None,
                due_date=payload.get("due_date") if "due_date" in payload else None,
                priority=payload.get("priority") if isinstance(payload.get("priority"), str) else None,
                status=payload.get("status") if isinstance(payload.get("status"), str) else None,
            )
        except AssistantStoreError as exc:
            return jsonify({"error": str(exc)}), exc.status_code
        if task is None:
            return jsonify({"error": "Task not found."}), 404
        return jsonify({"task": task})

    @app.delete("/api/tasks/<int:task_id>")
    @login_required
    def api_delete_task(task_id: int) -> tuple[Response, int] | Response:
        if not get_assistant_store().delete_task(int(g.current_user["id"]), task_id):
            return jsonify({"error": "Task not found."}), 404
        return jsonify({"deleted": task_id})

    @app.get("/api/notes")
    @login_required
    def api_list_notes() -> Response:
        notes = get_assistant_store().list_notes(int(g.current_user["id"]))
        return jsonify({"notes": notes})

    @app.post("/api/notes")
    @login_required
    def api_create_note() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        try:
            note = get_assistant_store().create_note(
                user_id=int(g.current_user["id"]),
                title=str(payload.get("title") or "Untitled Note"),
                content=str(payload.get("content") or ""),
                pinned=bool(payload.get("pinned", False)),
            )
        except AssistantStoreError as exc:
            return jsonify({"error": str(exc)}), exc.status_code
        return jsonify({"note": note}), 201

    @app.patch("/api/notes/<int:note_id>")
    @login_required
    def api_update_note(note_id: int) -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        note = get_assistant_store().update_note(
            user_id=int(g.current_user["id"]),
            note_id=note_id,
            title=payload.get("title") if isinstance(payload.get("title"), str) else None,
            content=payload.get("content") if isinstance(payload.get("content"), str) else None,
            pinned=payload.get("pinned") if isinstance(payload.get("pinned"), bool) else None,
        )
        if note is None:
            return jsonify({"error": "Note not found."}), 404
        return jsonify({"note": note})

    @app.delete("/api/notes/<int:note_id>")
    @login_required
    def api_delete_note(note_id: int) -> tuple[Response, int] | Response:
        if not get_assistant_store().delete_note(int(g.current_user["id"]), note_id):
            return jsonify({"error": "Note not found."}), 404
        return jsonify({"deleted": note_id})

    @app.get("/api/dashboard")
    @login_required
    def api_dashboard() -> Response:
        user_id = int(g.current_user["id"])
        summary = get_assistant_store().get_dashboard_summary(user_id)
        docs = get_document_store().list_documents(user_id)
        rag_stats = get_document_store().get_rag_stats(user_id)
        summary["stats"].update(
            {
                "total_documents": rag_stats["document_count"],
                "total_chunks": rag_stats["chunk_count"],
                "embedded_chunks": rag_stats["embedded_chunk_count"],
                "preferred_model": get_effective_default_model(),
                "embed_model": app.config["OLLAMA_EMBED_MODEL"],
            }
        )
        summary["documents"] = docs
        summary["user"] = g.current_user
        return jsonify(summary)

    # --- Chat Completion Endpoint ---

    @app.post("/api/chat")
    @login_required
    def api_chat() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        messages, error = _validate_messages(payload.get("messages"))
        if error or messages is None:
            return jsonify({"error": error}), 400

        user_id = int(g.current_user["id"])

        model = payload.get("model")
        if model is not None and not isinstance(model, str):
            return jsonify({"error": "'model' must be a string."}), 400
        default_model = get_effective_default_model()
        chosen_model = (model or default_model).strip() or default_model

        system_prompt = payload.get("system_prompt")
        if system_prompt is None:
            system_prompt = app.config["SYSTEM_PROMPT"]
        elif not isinstance(system_prompt, str):
            return jsonify({"error": "'system_prompt' must be a string."}), 400

        latest_user_msg = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )

        raw_conv_id = payload.get("conversation_id")
        conversation_id: int | None = None
        if raw_conv_id is not None:
            if not isinstance(raw_conv_id, int) or isinstance(raw_conv_id, bool):
                return jsonify({"error": "'conversation_id' must be an integer."}), 400
            if get_assistant_store().get_conversation(user_id, raw_conv_id) is None:
                return jsonify({"error": "Conversation not found."}), 404
            conversation_id = raw_conv_id
        else:
            # Automatically create a persistent conversation on the first exchange
            new_conv = get_assistant_store().create_conversation(
                user_id=user_id,
                title=latest_user_msg or "New Conversation",
                model=chosen_model,
                system_prompt=system_prompt if system_prompt != app.config["SYSTEM_PROMPT"] else None,
            )
            conversation_id = new_conv["id"]

        raw_doc_ids = payload.get("document_ids")
        document_ids: list[int] | None = None
        if raw_doc_ids is not None:
            if not isinstance(raw_doc_ids, list) or not all(
                isinstance(item, int) and not isinstance(item, bool) for item in raw_doc_ids
            ):
                return jsonify({"error": "'document_ids' must be a list of integers."}), 400
            document_ids = raw_doc_ids

        has_system = any(m["role"] == "system" for m in messages)
        if system_prompt.strip() and not has_system:
            messages = [{"role": "system", "content": system_prompt.strip()}, *messages]

        if _parse_bool(payload.get("include_assistant_context"), default=False):
            personal_ctx = get_assistant_store().build_assistant_context(user_id)
            if personal_ctx:
                messages = [*messages[:-1], {"role": "system", "content": personal_ctx}, messages[-1]]

        sources: list[dict[str, Any]] = []
        retrieval_mode: str | None = None
        if document_ids:
            query_embedding = try_embed_query(latest_user_msg)
            chunks = get_document_store().retrieve_chunks(
                user_id=user_id,
                query=latest_user_msg,
                document_ids=document_ids,
                query_embedding=query_embedding,
            )
            if chunks:
                doc_context, sources = _build_document_context(chunks)
                retrieval_mode = (
                    "hybrid-vector"
                    if any(c.get("retrieval_mode") == "hybrid-vector" for c in chunks)
                    else "hybrid-lexical"
                )
                messages = [*messages[:-1], {"role": "system", "content": doc_context}, messages[-1]]

        stream = _parse_bool(payload.get("stream"), default=False)
        client = get_client()

        if not stream:
            try:
                result = client.chat(messages=messages, model=chosen_model)
            except OllamaError as exc:
                return jsonify({"error": str(exc)}), exc.status_code

            assistant_msg = result.get("message") or {}
            assistant_content = str(assistant_msg.get("content", ""))
            resolved_model = str(result.get("model", chosen_model))
            stats = _extract_response_stats(result)

            if conversation_id is not None and latest_user_msg:
                get_assistant_store().append_turn(
                    user_id=user_id,
                    conv_id=conversation_id,
                    user_content=latest_user_msg,
                    assistant_content=assistant_content,
                    model=resolved_model,
                    sources=sources,
                    stats=stats,
                )

            response_body: dict[str, Any] = {
                "model": resolved_model,
                "message": {
                    "role": assistant_msg.get("role", "assistant"),
                    "content": assistant_content,
                },
                "done": bool(result.get("done", True)),
            }
            if conversation_id is not None:
                response_body["conversation_id"] = conversation_id
            if sources:
                response_body["sources"] = sources
                response_body["retrieval_mode"] = retrieval_mode
            if stats is not None:
                response_body["stats"] = stats
            return jsonify(response_body)

        try:
            chunks_iter = client.stream_chat(messages=messages, model=chosen_model)
        except OllamaError as exc:
            return jsonify({"error": str(exc)}), exc.status_code

        def event_stream():
            collected_parts: list[str] = []
            resolved_model = chosen_model
            saved = False
            try:
                for chunk in chunks_iter:
                    msg = chunk.get("message") or {}
                    part = str(msg.get("content", ""))
                    if part:
                        collected_parts.append(part)
                    if chunk.get("model"):
                        resolved_model = str(chunk["model"])
                    is_done = bool(chunk.get("done", False))
                    event_data: dict[str, Any] = {
                        "content": part,
                        "done": is_done,
                        "model": resolved_model,
                    }
                    if is_done:
                        stats = _extract_response_stats(chunk)
                        if conversation_id is not None and latest_user_msg and not saved:
                            get_assistant_store().append_turn(
                                user_id=user_id,
                                conv_id=conversation_id,
                                user_content=latest_user_msg,
                                assistant_content="".join(collected_parts),
                                model=resolved_model,
                                sources=sources,
                                stats=stats,
                            )
                            saved = True
                            event_data["conversation_id"] = conversation_id
                        if sources:
                            event_data["sources"] = sources
                            event_data["retrieval_mode"] = retrieval_mode
                        if stats is not None:
                            event_data["stats"] = stats
                    yield f"data: {json.dumps(event_data)}\n\n"
            except OllamaError as exc:
                yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"

        return Response(
            stream_with_context(event_stream()),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = _parse_bool(os.getenv("FLASK_DEBUG"), default=False)
    app.run(host=host, port=port, debug=debug)
