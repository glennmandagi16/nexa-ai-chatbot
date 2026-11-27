"""Unit tests for OllamaClient HTTP interactions and error handling."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from ollama_client import OllamaClient, OllamaConnectionError, OllamaResponseError


def test_list_models_success_enriches_metadata() -> None:
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.json.return_value = {
        "models": [
            {
                "name": "llama3.2:latest",
                "size": 2147483648,
                "modified_at": "2026-01-01",
                "details": {
                    "family": "llama",
                    "parameter_size": "3.2B",
                    "quantization_level": "Q4_K_M",
                },
            },
            {"invalid": "entry"},
        ]
    }

    client = OllamaClient(base_url="http://127.0.0.1:11434/")
    with patch("ollama_client.requests.get", return_value=mock_resp) as mock_get:
        models = client.list_models()

    mock_get.assert_called_once_with("http://127.0.0.1:11434/api/tags", timeout=10.0)
    assert len(models) == 1
    assert models[0]["name"] == "llama3.2:latest"
    assert models[0]["size_label"] == "2.0 GB"
    assert models[0]["parameter_size"] == "3.2B"
    assert models[0]["family"] == "llama"
    assert models[0]["quantization"] == "Q4_K_M"


def test_list_models_connection_error() -> None:
    client = OllamaClient()
    with patch("ollama_client.requests.get", side_effect=requests.ConnectionError("refused")):
        with pytest.raises(OllamaConnectionError):
            client.list_models()


def test_show_model_and_stream_pull() -> None:
    client = OllamaClient()

    show_resp = MagicMock()
    show_resp.ok = True
    show_resp.json.return_value = {
        "details": {"family": "qwen2", "parameter_size": "3B"},
        "parameters": "temperature 0.7",
        "capabilities": ["completion"],
    }
    with patch("ollama_client.requests.post", return_value=show_resp):
        info = client.show_model("qwen2.5:3b")
    assert info["model"] == "qwen2.5:3b"
    assert info["details"]["family"] == "qwen2"

    pull_resp = MagicMock()
    pull_resp.ok = True
    pull_resp.iter_lines.return_value = [
        '{"status":"pulling manifest"}',
        '{"status":"downloading","total":100,"completed":50}',
        '{"status":"success"}',
    ]
    with patch("ollama_client.requests.post", return_value=pull_resp):
        chunks = list(client.stream_pull("qwen2.5:3b"))
    assert [c["status"] for c in chunks] == ["pulling manifest", "downloading", "success"]
    pull_resp.close.assert_called_once()


def test_chat_success_and_error() -> None:
    client = OllamaClient(default_model="llama3.2")

    ok_resp = MagicMock()
    ok_resp.ok = True
    ok_resp.json.return_value = {"model": "llama3.2", "message": {"role": "assistant", "content": "Hi"}, "done": True}

    with patch("ollama_client.requests.post", return_value=ok_resp) as mock_post:
        result = client.chat([{"role": "user", "content": "Hello"}])

    assert result["message"]["content"] == "Hi"
    mock_post.assert_called_once()

    err_resp = MagicMock()
    err_resp.ok = False
    err_resp.status_code = 404
    err_resp.json.return_value = {"error": "model 'missing' not found"}
    err_resp.text = ""

    with patch("ollama_client.requests.post", return_value=err_resp):
        with pytest.raises(OllamaResponseError) as exc_info:
            client.chat([{"role": "user", "content": "Hello"}], model="missing")
    assert exc_info.value.status_code == 404
    assert "missing" in str(exc_info.value)


def test_stream_chat_yields_chunks_and_closes() -> None:
    client = OllamaClient()

    stream_resp = MagicMock()
    stream_resp.ok = True
    stream_resp.iter_lines.return_value = [
        '{"model":"llama3.2","message":{"role":"assistant","content":"Hi "},"done":false}',
        "",
        '{"model":"llama3.2","message":{"role":"assistant","content":"there"},"done":true}',
    ]

    with patch("ollama_client.requests.post", return_value=stream_resp):
        chunks = list(client.stream_chat([{"role": "user", "content": "Hello"}]))

    assert [c["message"]["content"] for c in chunks] == ["Hi ", "there"]
    stream_resp.close.assert_called_once()
