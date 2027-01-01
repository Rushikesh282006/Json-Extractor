import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
import main  # noqa: E402


def make_httpx_response(payload: Dict[str, Any], status_code: int = 200) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = payload
    if status_code >= 400:
        req = httpx.Request("POST", "http://localhost:11434/api/chat")
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "upstream error", request=req, response=httpx.Response(status_code)
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def ollama_chat_payload(content: str, prompt_toks: int = 50, comp_toks: int = 40) -> Dict[str, Any]:
    return {
        "message": {"content": content},
        "prompt_eval_count": prompt_toks,
        "eval_count": comp_toks,
    }


@pytest.fixture
def client():
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_ok(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_get = AsyncMock(
        return_value=make_httpx_response({"models": [{"name": "json-extractor:latest"}]})
    )
    monkeypatch.setattr(main.http_client, "get", mock_get)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_available"] is True


def test_health_missing_model_returns_503(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_get = AsyncMock(
        return_value=make_httpx_response({"models": [{"name": "other-model:latest"}]})
    )
    monkeypatch.setattr(main.http_client, "get", mock_get)

    resp = client.get("/health")
    assert resp.status_code == 503


def test_health_ollama_unreachable_returns_503(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_get = AsyncMock(side_effect=httpx.ConnectError("connection refused"))
    monkeypatch.setattr(main.http_client, "get", mock_get)

    resp = client.get("/health")
    assert resp.status_code == 503


def test_extract_happy_path(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    valid_json = json.dumps(
        {
            "menu": [{"nm": "Iced Latte", "cnt": "2x", "price": "9.00"}],
            "sub_total": {"subtotal_price": "9.00", "tax_price": "0.90"},
            "total": {"total_price": "9.90"},
        }
    )
    mock_post = AsyncMock(return_value=make_httpx_response(ollama_chat_payload(valid_json)))
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post("/extract", json={"raw_ocr_text": "2x Iced Latte 9.00"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["warnings"] == []
    assert body["meta"]["fallback_used"] is False
    assert body["meta"]["prompt_tokens"] == 50
    assert body["meta"]["completion_tokens"] == 40
    assert mock_post.await_count == 1


def test_extract_normalizes_cord_dict_and_unitprice(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    cord_json = json.dumps(
        {
            "menu": {"nm": "DONAT GULA", "unitprice": "11,000", "cnt": "1X"},
            "sub_total": {"subtotal_price": "11,000"},
            "total": {"total_price": "11,000"},
        }
    )
    mock_post = AsyncMock(return_value=make_httpx_response(ollama_chat_payload(cord_json)))
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post("/extract", json={"raw_ocr_text": "1X DONAT GULA 11,000"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["meta"]["fallback_used"] is False
    assert body["data"]["menu"] == [{"nm": "DONAT GULA", "cnt": "1X", "price": "11,000"}]
    assert body["warnings"] == []


def test_extract_triggers_schema_fallback(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    bad_first = json.dumps({"menu": [{"nm": "Coffee", "price": "4.00"}]})  # missing total
    good_second = json.dumps(
        {
            "menu": [{"nm": "Coffee", "price": "4.00"}],
            "total": {"total_price": "4.00"},
        }
    )
    mock_post = AsyncMock(
        side_effect=[
            make_httpx_response(ollama_chat_payload(bad_first)),
            make_httpx_response(ollama_chat_payload(good_second)),
        ]
    )
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post("/extract", json={"raw_ocr_text": "Coffee 4.00 Total 4.00"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["meta"]["fallback_used"] is True
    assert body["meta"]["prompt_tokens"] == 100
    assert body["meta"]["completion_tokens"] == 80
    assert mock_post.await_count == 2
    # Second call should pass JSON schema dict instead of "json"
    second_call_format = mock_post.await_args_list[1].kwargs["json"]["format"]
    assert isinstance(second_call_format, dict)


def test_extract_arithmetic_warning(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mismatched_json = json.dumps(
        {
            "menu": [{"nm": "Burger", "price": "10.00"}],
            "sub_total": {"subtotal_price": "10.00", "tax_price": "1.00"},
            "total": {"total_price": "15.00"},
        }
    )
    mock_post = AsyncMock(return_value=make_httpx_response(ollama_chat_payload(mismatched_json)))
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post("/extract", json={"raw_ocr_text": "Burger 10.00 Total 15.00"})
    assert resp.status_code == 200
    assert len(resp.json()["warnings"]) == 1


def test_extract_empty_input_returns_422(client: TestClient):
    resp = client.post("/extract", json={"raw_ocr_text": "   "})
    assert resp.status_code == 422


def test_extract_timeout_returns_504(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_post = AsyncMock(side_effect=httpx.ReadTimeout("timed out"))
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post("/extract", json={"raw_ocr_text": "Tea 3.00 Total 3.00"})
    assert resp.status_code == 504


def test_extract_invalid_after_fallback_returns_500(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    invalid = json.dumps({"menu": []})
    mock_post = AsyncMock(
        side_effect=[
            make_httpx_response(ollama_chat_payload(invalid)),
            make_httpx_response(ollama_chat_payload(invalid)),
        ]
    )
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post("/extract", json={"raw_ocr_text": "Invalid receipt"})
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "request_id=" in detail
    assert invalid not in detail


def test_extract_image_happy_path(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "extract_text_from_image", lambda *_, **__ : "Latte 5.00\nTotal 5.00")
    valid_json = json.dumps(
        {
            "menu": [{"nm": "Latte", "price": "5.00"}],
            "total": {"total_price": "5.00"},
        }
    )
    mock_post = AsyncMock(return_value=make_httpx_response(ollama_chat_payload(valid_json)))
    monkeypatch.setattr(main.http_client, "post", mock_post)

    resp = client.post(
        "/extract-image",
        files={"file": ("receipt.png", b"fake-png-bytes", "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ocr_text"] == "Latte 5.00\nTotal 5.00"
    assert body["data"]["total"]["total_price"] == "5.00"


def test_extract_image_invalid_file_returns_422(client: TestClient):
    resp = client.post(
        "/extract-image",
        files={"file": ("bad.txt", b"not-an-image", "text/plain")},
    )
    assert resp.status_code == 422


def test_extract_image_empty_ocr_returns_422(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "extract_text_from_image", lambda *_, **__ : "   ")
    resp = client.post(
        "/extract-image",
        files={"file": ("blank.png", b"fake-png-bytes", "image/png")},
    )
    assert resp.status_code == 422


def test_extract_image_too_large_returns_413(client: TestClient):
    oversized = b"x" * (main.MAX_IMAGE_BYTES + 1)
    resp = client.post(
        "/extract-image",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert resp.status_code == 413


def test_request_id_generated_and_propagated(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_get = AsyncMock(
        return_value=make_httpx_response({"models": [{"name": "json-extractor:latest"}]})
    )
    monkeypatch.setattr(main.http_client, "get", mock_get)

    resp_auto = client.get("/health")
    assert resp_auto.status_code == 200
    assert resp_auto.headers.get("X-Request-ID")

    resp_custom = client.get("/health", headers={"X-Request-ID": "req-abc-123"})
    assert resp_custom.status_code == 200
    assert resp_custom.headers.get("X-Request-ID") == "req-abc-123"


def test_settings_from_env_overrides(monkeypatch: pytest.MonkeyPatch):
    from config import Settings

    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "custom-model")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "240")
    monkeypatch.setenv("LOG_FORMAT", "text")

    cfg = Settings.from_env()
    assert cfg.ollama_url == "http://ollama:11434"
    assert cfg.ollama_model == "custom-model"
    assert cfg.ollama_timeout_seconds == 240.0
    assert cfg.log_format == "text"


def test_json_log_formatter_includes_request_id_and_extras():
    import logging
    from config import JsonLogFormatter, RequestIdFilter, request_id_ctx

    formatter = JsonLogFormatter()
    filt = RequestIdFilter()
    token = request_id_ctx.set("trace-99")
    try:
        record = logging.LogRecord(
            name="json_extractor",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="extract_completed",
            args=(),
            exc_info=None,
        )
        record.latency_ms = 42.5
        filt.filter(record)
        parsed = json.loads(formatter.format(record))
        assert parsed["request_id"] == "trace-99"
        assert parsed["message"] == "extract_completed"
        assert parsed["latency_ms"] == 42.5
    finally:
        request_id_ctx.reset(token)


def test_extract_image_empty_file(client: TestClient):
    resp = client.post(
        "/extract-image",
        files={"file": ("blank.png", b"", "image/png")},
    )
    assert resp.status_code == 422


def test_read_bounded_upload_aborts_before_reading_entire_stream():
    class FakeUpload:
        def __init__(self, total_chunks: int = 10):
            self.remaining = total_chunks
            self.reads = 0

        async def read(self, size: int) -> bytes:
            if self.remaining <= 0:
                return b""
            self.remaining -= 1
            self.reads += 1
            return b"a" * size

    fake_file = FakeUpload(total_chunks=10)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(main.read_bounded_upload(fake_file, max_bytes=100, chunk_size=40))

    assert exc_info.value.status_code == 413
    assert fake_file.reads == 3