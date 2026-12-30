# Deterministic Receipt JSON Extractor

A fully local, zero-API-cost receipt extraction service that converts **receipt images or raw OCR text** into strictly validated JSON, persists extraction history with human-in-the-loop correction, and exports JSON/CSV. Built with a QLoRA fine-tuned `Qwen2.5-3B-Instruct` (`Q4_K_M` GGUF), **Ollama**, **RapidOCR**, **FastAPI**, and **SQLAlchemy** (PostgreSQL in Docker / SQLite locally).

Runs **100% offline on standard CPU-only laptops** (~2.1 GB RAM footprint, no discrete GPU required).

*Built with Qwen.*

---

## Architecture

![Receipt Extraction & Validation Pipeline](docs/architecture.svg)

### Key Engineering Decisions

1. **Two-Stage Decoding (`"json"` Primary + JSON-Schema Fallback):**
   Strict GBNF grammar (`format=schema`) on every request caused the 3B model to drop `Optional` `sub_total` fields and occasionally loop on numeric tokens. Using `"format": "json"` first preserves the fine-tuned `CORD-v2` token distribution, while automatically falling back to strict JSON-Schema constrained decoding only on `ValidationError` (triggered on just **8%** of `gt_ocr` receipts).
2. **Pydantic Anti-Corruption Layer (`schemas.py`):**
   `CORD-v2` stores single-item receipts as a `dict` instead of a `list`, and sometimes labels prices as `unitprice` or `sub_total_price`. Pre-validation normalizers coerce these into the unified `ReceiptSchema` contract without weakening the output schema.
3. **ChatML Alignment (`Modelfile`):**
   Explicitly defines Qwen2.5 `<|im_start|>...<|im_end|>` templates and stop tokens to eliminate training–serving skew.
4. **Deterministic Arithmetic Guardrails (`reconciliation.py`):**
   Parses both decimal (`13.50`) and thousands-separated (`60.000`, `28,000`) formats into `Decimal` to flag `sum(items) != subtotal` or `subtotal + tax != total` via `warnings`. Warnings are automatically recomputed when a user submits a manual correction via `PATCH /extractions/{id}`.
5. **Bounded Upload Security & Structured Observability (`main.py`, `ocr.py`, `config.py`):**
   Chunked early-abort upload reading (`413` on oversize, `422` on empty), allowed-format verification, decompression-bomb pixel guard, EXIF transpose normalization, `X-Request-ID` propagation, and single-line JSON logs.
6. **Measured OCR Pixel-Bound Tuning (`ocr.py`):**
   Profiling showed `min_side_threshold=1000` inflated already-sharp receipts by ~4x in pixel area. Tuning to `650 / 1600` cut mean image size from **3.89 MP → 1.14 MP** and reduced `p50` OCR latency from **16.59s → 8.98s** on CPU.

---

## Benchmarks (`CORD-v2` Held-Out Test Split)

Full methodology, ablation tables, error attribution, and CPU profiling live in [docs/benchmark_report.md](docs/benchmark_report.md).

### Summary Results

| Pipeline Mode | Samples | Schema Valid | Fallback Rate | `total_price` Acc | `subtotal` Acc | `tax` Acc | Menu F1 | Mean CER | Mean WER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gt_ocr` (`schema` only) | 10 | 90.0% | — | 77.78% | 62.50% | 50.00% | 0.5405 | — | — |
| `gt_ocr` (`json_with_fallback`) | 10 | **100.0%** | 10.0% | **100.0%** | **100.0%** | **100.0%** | **0.7500** | — | — |
| `gt_ocr` (`json_with_fallback`, full) | 100 | **100.0%** | **8.0%** | **96.84%** | **84.62%** | **85.37%** | **0.7971** | — | — |
| `image` (`raw`) | 5 | 80.0% | 20.0% | 60.00% | 50.00% | 0.00% | 0.4000 | 0.1569 | 0.3671 |
| `image` (`upscale_sharpen`, pre-tune) | 10 | **100.0%** | 40.0% | 77.78% | 37.50% | 25.00% | 0.2791 | **0.1067** | **0.3658** |

**OCR vs. Extraction Error Attribution:** Across both real-image runs, receipts with `CER <= 0.10` achieved **100.0%** `total_price` accuracy vs. **50.0%** when `CER > 0.10`.

---

## Project Structure

```text
├── main.py                      # FastAPI app, lifespan, middleware, API routes
├── config.py                    # Typed Pydantic Settings & structured JSON logging
├── schemas.py                   # ReceiptSchema + normalizers + API request/response models
├── extractor.py                 # Ollama client wrapper & two-stage decoding pipeline
├── reconciliation.py            # Decimal amount parser & arithmetic consistency checks
├── ocr.py                       # RapidOCR engine, preprocessing, reading-order clustering
├── db.py                        # SQLAlchemy 2.0 persistence (PostgreSQL/SQLite) & CSV export
├── Modelfile                    # Ollama ChatML template & inference parameters
├── Dockerfile                   # Container image for FastAPI + RapidOCR
├── docker-compose.yml           # Full stack: PostgreSQL 16 + Ollama + FastAPI
├── requirements.txt             # Runtime Python dependencies
├── requirements-dev.txt         # Dev/test/evaluation dependencies
├── static/index.html            # Built-in UI (upload, review/edit, history, export)
├── docs/
│   ├── architecture.svg         # Animated pipeline architecture diagram
│   ├── benchmark_report.md      # Full benchmark, ablation & CPU profiling report
│   └── MODEL_CARD.md            # Hugging Face Hub model card
├── .github/workflows/ci.yml     # GitHub Actions CI (Ruff lint + pytest)
├── eval/
│   ├── metrics.py               # Normalized Levenshtein CER/WER utilities
│   ├── benchmark.py             # CORD-v2 gt_ocr & image evaluation harness
│   ├── ocr_ablation.py          # OCR preprocessing ablation script
│   ├── cpu_profile.py           # CPU latency & thread-count profiler
│   └── results_*.json           # Saved evaluation metrics & per-sample records
├── tests/                       # 41 mocked unit & integration tests (pytest)
│   ├── test_api.py
│   ├── test_db_history.py
│   ├── test_eval_metrics.py
│   ├── test_ocr.py
│   └── test_reconciliation.py
└── notebooks/
    └── finetune_cord_v2.ipynb   # Colab QLoRA fine-tuning & GGUF export notebook
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server base URL |
| `OLLAMA_MODEL` | `json-extractor` | Registered Ollama model tag |
| `OLLAMA_TIMEOUT_SECONDS` | `180.0` | Per-request Ollama read timeout |
| `OLLAMA_NUM_CTX` | `2048` | Context window size |
| `OLLAMA_NUM_PREDICT` | `512` | Max generated tokens per request |
| `OLLAMA_NUM_THREADS` | *(auto)* | Optional CPU thread override (`num_thread`) |
| `OCR_PREPROCESS` | `upscale_sharpen` | OCR mode: `raw`, `upscale`, or `upscale_sharpen` |
| `MAX_IMAGE_BYTES` | `10485760` (10 MB) | Max uploaded image size (`413` if exceeded) |
| `MAX_IMAGE_PIXELS` | `25000000` | Decompression-bomb pixel cap |
| `MAX_BATCH_SIZE` | `20` | Max items accepted by `POST /extract-batch` |
| `DATABASE_URL` | `sqlite:///./extractions.db` | SQLAlchemy DB URL (PostgreSQL in Docker Compose) |
| `LOG_LEVEL` | `INFO` | Logger verbosity |
| `LOG_FORMAT` | `json` | `json` (structured) or `text` |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Built-in Web UI (upload, review/correct, history, export) |
| `GET` | `/health` | Ollama connectivity and model availability check |
| `POST` | `/extract` | Extract structured JSON from raw OCR text & persist |
| `POST` | `/extract-image` | Run RapidOCR on uploaded image, extract JSON & persist |
| `POST` | `/extract-batch` | Batch-extract up to `MAX_BATCH_SIZE` OCR text inputs |
| `GET` | `/extractions` | Paginated extraction history (`?limit=20&offset=0`) |
| `GET` | `/extractions/{id}` | Full record including original output, correction & OCR text |
| `PATCH` | `/extractions/{id}` | Save human-reviewed correction & recompute warnings |
| `GET` | `/extractions/{id}/export` | Download active result as JSON or CSV (`?format=json\|csv`) |

### Example Requests

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"raw_ocr_text": "2x Iced Latte 9.00\n1x Croissant 4.50\nSubtotal 13.50\nTax 1.35\nTotal 14.85"}'

curl -X POST http://127.0.0.1:8000/extract-image \
  -F "file=@receipt.png"
```

---

## Quickstart

### 1. Download Model & Register with Ollama

Download `json_extractor_model-unsloth.Q4_K_M.gguf` from [Hugging Face (`RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf`)](https://huggingface.co/RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf) into the project root:

```bash
pip install huggingface_hub
hf download RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf json_extractor_model-unsloth.Q4_K_M.gguf --local-dir .
ollama create json-extractor -f Modelfile
```

### 2. Run Locally (SQLite default)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -r requirements.txt
python -m uvicorn main:app --reload
```

### 3. Run Full Stack with Docker Compose (PostgreSQL 16 + Ollama + FastAPI)

```bash
docker compose up --build -d
docker compose exec ollama sh -c "cd /models && ollama create json-extractor -f Modelfile"
```

Open **http://127.0.0.1:8000** for the Web UI, or **http://127.0.0.1:8000/docs** for interactive OpenAPI docs.

---

## Running Tests, Lint & Benchmarks

```bash
# Lint (matches GitHub Actions CI)
ruff check --select E,F --ignore E501 --exclude notebooks .

# Unit & integration tests (41 tests, mocked Ollama & OCR)
python -m pytest -v

# Re-run CORD-v2 gt_ocr benchmark (requires live Ollama + datasets)
python eval/benchmark.py --model json-extractor --mode json_with_fallback --limit 0

# Re-run end-to-end image benchmark with CER/WER error attribution
python eval/benchmark.py --model json-extractor --mode json_with_fallback --input-source image --ocr-preprocess upscale_sharpen --limit 10
```
