# Day 1 Baseline Report

Recorded on **2026-12-03** before Phase 1 refactoring.

## 1. Automated Unit Tests (`pytest`)
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **14 passed, 0 failed, 0 warnings** in `16.43s` (`tests/test_api.py`).

## 2. Live Benchmark Verification (`eval/benchmark.py`)
- **Command:** `.\.venv\Scripts\python.exe eval/benchmark.py --model json-extractor --mode json_with_fallback --limit 5`
- **Hardware:** Windows CPU-only (`100% CPU`, Ollama `llamacpp`, `~2.1 GB` RAM footprint).

| Metric | Live Baseline (`n = 5`) | Reference Full Run (`n = 100`)* |
|---|---:|---:|
| Schema Valid Rate | **100.0%** (`5/5`) | **100.0%** (`100/100`) |
| Fallback Trigger Rate | **0.0%** (`0/5`) | **8.0%** (`8/100`) |
| `total_price` Accuracy | **100.0%** | **96.84%** (`92/95` eligible) |
| `subtotal_price` Accuracy | **100.0%** | **84.62%** |
| `tax_price` Accuracy | **100.0%** | **85.37%** |
| Menu Precision / Recall / F1 | **0.7500 / 0.6000 / 0.6667** | **0.8222 / 0.7735 / 0.7971** |
| Latency (`p50` / `p95`) | **118.4s / 121.1s** *(max `137.9s`)* | **52.4s / 149.3s** |

*\*Full 100-receipt baseline stored in `eval/results_json-extractor_json_with_fallback_100_tests_res.json`.*

## 3. Immediate Regressions & Phase 1 Engineering Gaps
1. **Unbounded Upload Read Before Size Check (`main.py`):** `extract_receipt_image` executes `await file.read()` into RAM before checking `MAX_IMAGE_BYTES` (10 MB), allowing oversized uploads to spike memory prior to returning `413`.
2. **Image Validation & Orientation (`ocr.py`):** `extract_text_from_image` checks `img.verify()` but lacks pixel-count / decompression-bomb bounds and EXIF orientation normalization (`ImageOps.exif_transpose`) for rotated mobile receipt photos.
3. **Hardcoded Runtime Config (`main.py`):** Timeout (`180.0s`), `keep_alive` (`15m`), `num_ctx` (`2048`), `num_predict` (`512`), `MAX_IMAGE_BYTES`, and log formatting are hardcoded instead of centralized in typed settings.
4. **Monolithic `main.py` (351 lines):** Schemas, Ollama HTTP client, extraction pipeline, reconciliation math, and FastAPI routes are coupled in one file.
5. **Plain-Text Logging:** Logs lack request IDs and structured JSON formatting for production observability.
6. **Direct Unit Coverage Gaps:** `parse_amount`, `reconcile_receipt`, `ocr._sort_boxes_reading_order`, and chunked upload size enforcement lack dedicated unit tests.
