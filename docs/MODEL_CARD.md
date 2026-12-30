---
license: apache-2.0
base_model: Qwen/Qwen2.5-3B-Instruct
tags:
  - receipt-extraction
  - structured-output
  - json
  - gguf
  - qwen2.5
  - qlora
  - ollama
  - cord-v2
datasets:
  - naver-clova-ix/cord-v2
language:
  - en
  - id
---

# Qwen2.5-3B Receipt JSON Extractor (GGUF `Q4_K_M`)

*Built with Qwen.* *Improved using Qwen.*

A QLoRA fine-tuned `Qwen/Qwen2.5-3B-Instruct` model quantized to `Q4_K_M` GGUF (~1.93 GB) for deterministic extraction of structured receipt JSON (`menu`, `sub_total`, `total`) from raw OCR text.

Companion FastAPI + RapidOCR + PostgreSQL/SQLite service: [Json-Extractor on GitHub](https://github.com/Rushikesh282006/Json-Extractor).

## Intended Use

Designed for offline, CPU-friendly receipt extraction via Ollama using two-stage decoding:
1. Primary request with `"format": "json"` to preserve the fine-tuned `CORD-v2` distribution.
2. Automatic fallback to strict JSON-Schema constrained decoding only on Pydantic `ValidationError`.

## Training Details

- **Base model:** `Qwen/Qwen2.5-3B-Instruct`
- **Method:** QLoRA fine-tuning via Unsloth (`notebooks/finetune_cord_v2.ipynb`)
- **Dataset:** `naver-clova-ix/cord-v2` (train split)
- **Quantization:** `Q4_K_M` GGUF (`json_extractor_model-unsloth.Q4_K_M.gguf`)
- **Prompt template:** Qwen2.5 ChatML (`<|im_start|>...<|im_end|>`) — see included `Modelfile`.

## Evaluation (`CORD-v2` Held-Out `test` Split, `n = 100`, `gt_ocr`, `json_with_fallback`)

| Metric | Score |
|---|---:|
| Schema Valid Rate | **100.0%** (`100/100`) |
| Fallback Trigger Rate | **8.0%** (`8/100`) |
| `total_price` Accuracy | **96.84%** (`92/95`) |
| `subtotal_price` Accuracy | **84.62%** |
| `tax_price` Accuracy | **85.37%** |
| Menu Item Precision / Recall / F1 | **0.8222 / 0.7735 / 0.7971** |
| CPU Latency (`p50` / `p95`, 100% CPU) | 52.4s / 149.3s |

On real receipt photos (`image` mode with RapidOCR), receipts with `CER <= 0.10` reached **100.0%** `total_price` accuracy vs. **50.0%** when `CER > 0.10`.

## Quickstart with Ollama

```bash
hf download RPJ2806-Jagatap/qwen2.5-3b-receipt-json-gguf json_extractor_model-unsloth.Q4_K_M.gguf Modelfile --local-dir .
ollama create json-extractor -f Modelfile
ollama run json-extractor "2x Iced Latte 9.00\n1x Croissant 4.50\nSubtotal 13.50\nTax 1.35\nTotal 14.85"
```

## Limitations

- Trained on `CORD-v2` (primarily Indonesian and English retail/F&B receipts). Accuracy on other layouts/currencies may vary.
- Real-world image extraction accuracy is strongly coupled to upstream OCR quality (`CER`/`WER`).
- Always pair with deterministic schema validation and arithmetic reconciliation in production.
