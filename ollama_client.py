"""HTTP client wrapper for communicating with a local Ollama server."""

from __future__ import annotations

import json
from typing import Any, Iterator

import requests

RECOMMENDED_MODELS: list[dict[str, str]] = [
    {"name": "llama3.2:1b", "description": "Ultra-fast lightweight Llama 3.2 (1B, low RAM)"},
    {"name": "qwen2.5:1.5b", "description": "Fast compact Qwen 2.5 (1.5B, low RAM)"},
    {"name": "gemma2:2b", "description": "Lightweight Google Gemma 2 (2B)"},
    {"name": "qwen2.5:3b", "description": "Compact multilingual & coding model (3B)"},
    {"name": "llama3.2", "description": "General-purpose Llama 3.2 (3B)"},
    {"name": "qwen2.5:7b", "description": "Strong reasoning and coding (7B)"},
    {"name": "mistral", "description": "Balanced Mistral 7B instruct model"},
    {"name": "all-minilm", "description": "Tiny fast RAG embedding model (~45 MB)"},
    {"name": "nomic-embed-text", "description": "High-quality RAG text embedding model (~274 MB)"},
]


class OllamaError(Exception):
    """Base exception for Ollama client errors."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama server cannot be reached."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503)


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an error or invalid payload."""


def _format_bytes(size: Any) -> str | None:
    """Format a byte count into a human-readable string."""
    if not isinstance(size, (int, float)) or size <= 0:
        return None
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return None


def _extract_error_message(response: requests.Response) -> str:
    """Extract a readable error message from an Ollama HTTP error response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error"):
            return str(payload["error"])
    except ValueError:
        pass
    text = response.text.strip()
    return text or f"Ollama returned HTTP {response.status_code}"


class OllamaClient:
    """Thin wrapper around Ollama's REST API (/api/tags, /api/chat, /api/embed, /api/pull, /api/show)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        default_model: str = "llama3.2:1b",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = float(timeout)

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def list_models(self) -> list[dict[str, Any]]:
        """Return locally installed Ollama models from /api/tags with metadata."""
        try:
            response = requests.get(
                self._url("/api/tags"),
                timeout=min(self.timeout, 10.0),
            )
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?"
            ) from exc

        if not response.ok:
            raise OllamaResponseError(
                _extract_error_message(response),
                status_code=502 if response.status_code >= 500 else response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaResponseError("Invalid JSON received from Ollama /api/tags.") from exc

        raw_models = payload.get("models") or []
        models: list[dict[str, Any]] = []
        for item in raw_models:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            details = item.get("details") if isinstance(item.get("details"), dict) else {}
            size = item.get("size")
            models.append(
                {
                    "name": str(item["name"]),
                    "size": size,
                    "size_label": _format_bytes(size),
                    "parameter_size": details.get("parameter_size"),
                    "family": details.get("family"),
                    "quantization": details.get("quantization_level"),
                    "modified_at": item.get("modified_at"),
                    "details": details,
                }
            )
        return models

    def health_check(self) -> dict[str, Any]:
        """Check whether Ollama is reachable and return available model names."""
        try:
            models = self.list_models()
            return {
                "connected": True,
                "models": [m["name"] for m in models],
                "model_details": models,
            }
        except OllamaError as exc:
            return {
                "connected": False,
                "models": [],
                "model_details": [],
                "error": str(exc),
            }

    def embed(self, texts: list[str], model: str = "all-minilm") -> list[list[float]]:
        """Generate vector embeddings for one or more texts via Ollama /api/embed."""
        if not texts:
            return []
        target_model = model.strip() or "all-minilm"

        try:
            response = requests.post(
                self._url("/api/embed"),
                json={"model": target_model, "input": texts},
                timeout=min(self.timeout, 30.0),
            )
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?"
            ) from exc

        if not response.ok:
            status = 404 if response.status_code == 404 else 502
            raise OllamaResponseError(_extract_error_message(response), status_code=status)

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaResponseError("Invalid JSON received from Ollama /api/embed.") from exc

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaResponseError("Unexpected embeddings structure from Ollama /api/embed.")
        return [[float(v) for v in vec] for vec in embeddings]

    def show_model(self, model: str) -> dict[str, Any]:
        """Fetch metadata and parameter details for an installed model via /api/show."""
        target_model = model.strip()
        if not target_model:
            raise OllamaResponseError("Model name is required.", status_code=400)

        try:
            response = requests.post(
                self._url("/api/show"),
                json={"model": target_model},
                timeout=min(self.timeout, 15.0),
            )
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?"
            ) from exc

        if not response.ok:
            status = 404 if response.status_code == 404 else 502
            raise OllamaResponseError(_extract_error_message(response), status_code=status)

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaResponseError("Invalid JSON received from Ollama /api/show.") from exc

        if not isinstance(payload, dict):
            raise OllamaResponseError("Unexpected response structure from Ollama /api/show.")

        return {
            "model": target_model,
            "details": payload.get("details") or {},
            "parameters": payload.get("parameters") or "",
            "template": payload.get("template") or "",
            "capabilities": payload.get("capabilities") or [],
        }

    def stream_pull(self, model: str) -> Iterator[dict[str, Any]]:
        """Stream model download progress chunks from Ollama /api/pull."""
        target_model = model.strip()
        if not target_model:
            raise OllamaResponseError("Model name is required.", status_code=400)

        try:
            response = requests.post(
                self._url("/api/pull"),
                json={"model": target_model, "stream": True},
                stream=True,
                timeout=max(self.timeout, 300.0),
            )
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?"
            ) from exc

        if not response.ok:
            message = _extract_error_message(response)
            status = 404 if response.status_code == 404 else 502
            response.close()
            raise OllamaResponseError(message, status_code=status)

        def _iter_pull() -> Iterator[dict[str, Any]]:
            try:
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except ValueError as exc:
                        raise OllamaResponseError(
                            "Received malformed JSON chunk from Ollama pull stream."
                        ) from exc
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise OllamaResponseError(str(chunk["error"]))
                    if isinstance(chunk, dict):
                        yield chunk
            finally:
                response.close()

        return _iter_pull()

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
    ) -> dict[str, Any]:
        """Send a non-streaming chat completion request to Ollama /api/chat."""
        target_model = (model or self.default_model).strip() or self.default_model
        body = {
            "model": target_model,
            "messages": messages,
            "stream": False,
        }

        try:
            response = requests.post(
                self._url("/api/chat"),
                json=body,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?"
            ) from exc

        if not response.ok:
            status = 404 if response.status_code == 404 else 502
            raise OllamaResponseError(_extract_error_message(response), status_code=status)

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaResponseError("Invalid JSON received from Ollama /api/chat.") from exc

        if not isinstance(payload, dict) or "message" not in payload:
            raise OllamaResponseError("Unexpected response structure from Ollama /api/chat.")

        return payload

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Open a streaming /api/chat request eagerly and return a chunk iterator."""
        target_model = (model or self.default_model).strip() or self.default_model
        body = {
            "model": target_model,
            "messages": messages,
            "stream": True,
        }

        try:
            response = requests.post(
                self._url("/api/chat"),
                json=body,
                stream=True,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Cannot reach Ollama at {self.base_url}. Is 'ollama serve' running?"
            ) from exc

        if not response.ok:
            message = _extract_error_message(response)
            status = 404 if response.status_code == 404 else 502
            response.close()
            raise OllamaResponseError(message, status_code=status)

        def _iter_chunks() -> Iterator[dict[str, Any]]:
            try:
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except ValueError as exc:
                        raise OllamaResponseError(
                            "Received malformed JSON chunk from Ollama stream."
                        ) from exc
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise OllamaResponseError(str(chunk["error"]))
                    if isinstance(chunk, dict):
                        yield chunk
            finally:
                response.close()

        return _iter_chunks()
