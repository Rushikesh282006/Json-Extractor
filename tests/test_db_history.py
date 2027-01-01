import csv
import io
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from db import Database


def _mock_ollama_response(content_dict: dict, status_code: int = 200) -> httpx.Response:
    body = {
        "message": {"role": "assistant", "content": json.dumps(content_dict)},
        "prompt_eval_count": 40,
        "eval_count": 25,
    }
    return httpx.Response(
        status_code=status_code,
        json=body,
        request=httpx.Request("POST", "http://localhost:11434/api/chat"),
    )


@pytest.fixture
def isolated_client(tmp_path):
    """TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_extractions.db"
    test_db_url = f"sqlite:///{db_file.as_posix()}"
    original_url = main.settings.database_url
    original_db = main.db

    main.settings.database_url = test_db_url
    main.db = Database(test_db_url)
    main.db.create_tables()

    try:
        with TestClient(main.app) as client:
            yield client
    finally:
        if main.db is not None:
            main.db.dispose()
        main.settings.database_url = original_url
        main.db = original_db


def test_extract_persists_and_lists_history(isolated_client: TestClient):
    sample = {
        "menu": [{"nm": "Espresso", "cnt": "2", "price": "6.00"}],
        "sub_total": {"subtotal_price": "6.00", "tax_price": "0.60"},
        "total": {"total_price": "6.60"},
    }
    with patch.object(
        main.http_client,
        "post",
        new=AsyncMock(return_value=_mock_ollama_response(sample)),
    ):
        resp = isolated_client.post(
            "/extract",
            json={"raw_ocr_text": "2x Espresso 6.00\nTax 0.60\nTotal 6.60"},
        )

    assert resp.status_code == 200
    body = resp.json()
    ext_id = body["id"]
    assert ext_id is not None

    list_resp = isolated_client.get("/extractions?limit=10&offset=0")
    assert list_resp.status_code == 200
    listing = list_resp.json()
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == ext_id
    assert listing["items"][0]["total_price"] == "6.60"
    assert listing["items"][0]["source"] == "text"
    assert listing["items"][0]["is_corrected"] is False

    detail_resp = isolated_client.get(f"/extractions/{ext_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == ext_id
    assert detail["ocr_text"] == "2x Espresso 6.00\nTax 0.60\nTotal 6.60"
    assert detail["data"]["total"]["total_price"] == "6.60"
    assert detail["corrected_data"] is None


def test_get_extraction_not_found(isolated_client: TestClient):
    resp = isolated_client.get("/extractions/nonexistent-id")
    assert resp.status_code == 404


def test_patch_correction_recomputes_warnings(isolated_client: TestClient):
    # Initial extraction has arithmetic mismatch (5.00 != 10.00)
    bad = {
        "menu": [{"nm": "Latte", "cnt": "1", "price": "5.00"}],
        "total": {"total_price": "10.00"},
    }
    with patch.object(
        main.http_client,
        "post",
        new=AsyncMock(return_value=_mock_ollama_response(bad)),
    ):
        resp = isolated_client.post("/extract", json={"raw_ocr_text": "Latte 5.00 Total 10.00"})
    assert resp.status_code == 200
    ext_id = resp.json()["id"]
    assert len(resp.json()["warnings"]) == 1

    # Human correction fixes the item price to match total
    fixed = {
        "menu": [{"nm": "Latte", "cnt": "2", "price": "10.00"}],
        "total": {"total_price": "10.00"},
    }
    patch_resp = isolated_client.patch(f"/extractions/{ext_id}", json={"data": fixed})
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["is_corrected"] is True
    assert updated["warnings"] == []
    assert updated["corrected_data"]["menu"][0]["cnt"] == "2"
    # Original model output is preserved for auditability
    assert updated["data"]["menu"][0]["price"] == "5.00"


def test_export_json_and_csv(isolated_client: TestClient):
    sample = {
        "menu": [
            {"nm": "Tea", "cnt": "1", "price": "3.00"},
            {"nm": "Muffin", "cnt": "1", "price": "4.00"},
        ],
        "sub_total": {"subtotal_price": "7.00", "tax_price": "0.70"},
        "total": {"total_price": "7.70"},
    }
    with patch.object(
        main.http_client,
        "post",
        new=AsyncMock(return_value=_mock_ollama_response(sample)),
    ):
        ext_id = isolated_client.post("/extract", json={"raw_ocr_text": "Tea 3 Muffin 4"}).json()["id"]

    json_resp = isolated_client.get(f"/extractions/{ext_id}/export?format=json")
    assert json_resp.status_code == 200
    assert "attachment;" in json_resp.headers["content-disposition"]
    exported_json = json_resp.json()
    assert exported_json["id"] == ext_id
    assert len(exported_json["data"]["menu"]) == 2

    csv_resp = isolated_client.get(f"/extractions/{ext_id}/export?format=csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == 2
    assert rows[0]["item_name"] == "Tea"
    assert rows[1]["item_name"] == "Muffin"
    assert rows[0]["total_price"] == "7.70"


def test_extract_batch_mixed_items_and_size_limit(isolated_client: TestClient):
    good = {
        "menu": [{"nm": "Bread", "cnt": "1", "price": "2.50"}],
        "total": {"total_price": "2.50"},
    }
    with patch.object(
        main.http_client,
        "post",
        new=AsyncMock(return_value=_mock_ollama_response(good)),
    ):
        resp = isolated_client.post(
            "/extract-batch",
            json={"items": ["Bread 2.50 Total 2.50", "   ", "Bread 2.50"]},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert body["succeeded"] == 2
    assert body["failed"] == 1
    assert body["results"][0]["status"] == "ok"
    assert body["results"][0]["id"] is not None
    assert body["results"][1]["status"] == "error"
    assert body["results"][2]["status"] == "ok"

    # Over batch limit returns 422
    too_many = ["item"] * (main.settings.max_batch_size + 1)
    limit_resp = isolated_client.post("/extract-batch", json={"items": too_many})
    assert limit_resp.status_code == 422


def test_csv_export_neutralizes_formula_injection(isolated_client: TestClient):
    malicious = {
        "menu": [
            {"nm": "=CMD|' /C calc'!A0", "cnt": "+1", "price": "1.00"},
            {"nm": "@SUM(1+1)", "cnt": "1", "price": "2.00"},
        ],
        "total": {"total_price": "3.00"},
    }
    with patch.object(
        main.http_client,
        "post",
        new=AsyncMock(return_value=_mock_ollama_response(malicious)),
    ):
        ext_id = isolated_client.post("/extract", json={"raw_ocr_text": "receipt"}).json()["id"]

    csv_resp = isolated_client.get(f"/extractions/{ext_id}/export?format=csv")
    assert csv_resp.status_code == 200
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert rows[0]["item_name"].startswith("'=")
    assert rows[0]["item_qty"].startswith("'+")
    assert rows[1]["item_name"].startswith("'@")


def test_patch_and_export_not_found(isolated_client: TestClient):
    fix = {"data": {"menu": [{"nm": "Tea", "price": "3.00"}], "total": {"total_price": "3.00"}}}
    assert isolated_client.patch("/extractions/missing-id", json=fix).status_code == 404
    assert isolated_client.get("/extractions/missing-id/export?format=csv").status_code == 404
    assert isolated_client.get("/extractions/missing-id/export?format=json").status_code == 404


def test_extract_image_persists_to_history(isolated_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "extract_text_from_image", lambda *_, **__: "Coffee 4.00\nTotal 4.00")
    sample = {"menu": [{"nm": "Coffee", "price": "4.00"}], "total": {"total_price": "4.00"}}
    with patch.object(
        main.http_client,
        "post",
        new=AsyncMock(return_value=_mock_ollama_response(sample)),
    ):
        resp = isolated_client.post(
            "/extract-image",
            files={"file": ("receipt.png", b"fake-png-bytes", "image/png")},
        )

    assert resp.status_code == 200
    ext_id = resp.json()["id"]
    assert ext_id is not None

    listing = isolated_client.get("/extractions").json()
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == ext_id
    assert listing["items"][0]["source"] == "image"
