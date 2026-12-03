# Deterministic Receipt JSON Extractor

A fully local, zero-API-cost receipt extraction service that converts **receipt images or raw OCR text** into strictly validated JSON. Built with a QLoRA fine-tuned `Qwen2.5-3B-Instruct` (`Q4_K_M` GGUF), **Ollama**, **RapidOCR**, and **FastAPI** with deterministic arithmetic reconciliation.

Runs **100% offline on standard CPU-only laptops** (~2.1 GB RAM footprint, no discrete GPU required).

---

## Architecture

![Receipt Extraction & Validation Pipeline](docs/architecture.svg)

### Key Engineering Decisions

1. **Two-Stage Decoding (`"json"` Primary + JSON-Schema Fallback):**
   Strict GBNF grammar (`format=schema`) on every request caused the 3B model to drop `Optional` `sub_total` fields and occasionally loop on numeric tokens. Using `"format": "json"` first preserves the fine-tuned `CORD-v2` token distribution, while automatically falling back to strict JSON-Schema constrained decoding only on `ValidationError` (triggered on just **8%** of receipts).
2. **Pydantic Anti-Corruption Layer (`main.py`):**
   `CORD-v2` stores single-item receipts as a `dict` instead of a `list`, and sometimes labels prices as `unitprice` or `sub_total_price`. Pre-validation normalizers coerce these into the unified `ReceiptSchema` contract without weakening the output schema.
3. **ChatML Alignment (`Modelfile`):**
   Explicitly defines Qwen2.5 `<|im_start|>...<|im_end|>` templates and stop tokens to eliminate training–serving skew.
4. **Deterministic Arithmetic Guardrails (`reconcile_receipt`):**
   Parses both decimal (`13.50`) and thousands-separated (`60.000`, `28,000`) formats into `Decimal` to flag `sum(items) != subtotal` or `subtotal + tax != total` via `warnings`.

---

## Benchmarks (`CORD-v2` Held-Out Test Split)

### Full Test Split (`n = 100`, `json-extractor`, `json_with_fallback`)

| Metric                                    |                        Result |
| ----------------------------------------- | ----------------------------: |
| **Schema Valid Rate**                     |        **100.0%** (`100/100`) |
| **Fallback Trigger Rate**                 |            **8.0%** (`8/100`) |
| **`total_price` Accuracy**                | **96.84%** (`92/95` eligible) |
| **`subtotal_price` Accuracy**             |                    **84.62%** |
| **`tax_price` Accuracy**                  |                    **85.37%** |
| **Menu Item Precision / Recall / F1**     |  **0.8222 / 0.7735 / 0.7971** |
| **CPU Latency (`p50` / `p95`, 100% CPU)** |            **52.4s / 149.3s** |

### Ablation on 10-Receipt Subset (`schema` vs. Two-Stage Fallback + Normalizers)

| Metric                    | Strict `schema` Only | `json_with_fallback` + Normalizers |
| ------------------------- | -------------------: | ---------------------------------: |
| Schema Valid Rate         |                90.0% |                         **100.0%** |
| `total_price` Accuracy    |                77.8% |                         **100.0%** |
| `subtotal_price` Accuracy |                62.5% |                         **100.0%** |
| `tax_price` Accuracy      |                50.0% |                         **100.0%** |
| Menu Item F1              |               0.5405 |                         **0.7500** |
| Latency (`p50` / `p95`)   |        20.8s / 52.5s |                  **16.5s / 25.9s** |

---

## Project Structure

```text
├── main.py                      # FastAPI app (/extract, /extract-image, /health, /)
├── ocr.py                       # RapidOCR engine + reading-order line clustering
├── Modelfile                    # Ollama ChatML template & inference parameters
├── Dockerfile                   # Container image for FastAPI + RapidOCR
├── docker-compose.yml           # Multi-service stack (FastAPI + Ollama)
├── requirements.txt             # Runtime Python dependencies
├── requirements-dev.txt         # Dev/test/evaluation dependencies
├── static/index.html            # Built-in single-page demo UI
├── docs/
│   └── architecture.svg         # Animated pipeline architecture diagram
├── .github/workflows/ci.yml     # GitHub Actions CI workflow
├── eval/
│   ├── benchmark.py             # CORD-v2 test-split evaluation harness
│   └── results_*.json           # Saved evaluation metrics & per-sample records
├── tests/
│   └── test_api.py              # Mocked pytest unit & endpoint tests (14 tests)
└── notebooks/
    └── finetune_cord_v2.ipynb   # Colab QLoRA fine-tuning & GGUF export notebook
```

---

## Quickstart

### 1. Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) installed and running (`http://localhost:11434`)
- Download the quantized GGUF weights (`json_extractor_model-unsloth.Q4_K_M.gguf`) from [Hugging Face (`RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf`)](https://huggingface.co/RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf) into the project root, then register the model with Ollama:

```bash
pip install huggingface_hub
hf download RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf json_extractor_model-unsloth.Q4_K_M.gguf --local-dir .
ollama create json-extractor -f Modelfile
```

### 2. Install Dependencies & Run Server

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Or run the full stack via Docker Compose:

```bash
docker compose up --build -d
docker compose exec ollama sh -c "cd /models && ollama create json-extractor -f Modelfile"
```

Open **http://127.0.0.1:8000** for the Web UI, or **http://127.0.0.1:8000/docs** for interactive OpenAPI docs.

---

## API Usage

### `GET /health`

Verifies Ollama connectivity and confirms `OLLAMA_MODEL` is available.

### `POST /extract`

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"raw_ocr_text": "2x Iced Latte 9.00\n1x Croissant 4.50\nSubtotal 13.50\nTax 1.35\nTotal 14.85"}'
```

### `POST /extract-image`

```bash
curl -X POST http://127.0.0.1:8000/extract-image \
  -F "file=@receipt.png"
```

---

## Running Tests & Benchmarks

```bash
# Unit tests (mocked Ollama & OCR — runs offline in seconds)
python -m pytest -v

# Re-run CORD-v2 test-split benchmark (requires live Ollama + datasets)
python eval/benchmark.py --model json-extractor --mode json_with_fallback --limit 0
```
