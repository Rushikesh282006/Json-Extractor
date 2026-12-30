# Benchmark & Error-Attribution Report

Evaluated on held-out `naver-clova-ix/cord-v2` (`test` split) running 100% locally on CPU (`12` logical cores, Ollama `llamacpp`, `json-extractor` Q4_K_M GGUF).

## 1. End-to-End Extraction (`gt_ocr` vs. `image`)

| Pipeline Mode | Samples | Schema Valid | Fallback Rate | `total_price` Acc | `subtotal` Acc | `tax` Acc | Menu F1 | Mean CER | Mean WER | OCR `p50` | LLM `p50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gt_ocr` (`schema` only) | 10 | 90.0% | — | 77.78% | 62.50% | 50.00% | 0.5405 | — | — | — | 20.8s |
| `gt_ocr` (`json_with_fallback`) | 10 | **100.0%** | 10.0% | **100.0%** | **100.0%** | **100.0%** | **0.7500** | — | — | — | 16.5s |
| `gt_ocr` (`json_with_fallback`, full) | 100 | **100.0%** | **8.0%** | **96.84%** | **84.62%** | **85.37%** | **0.7971** | — | — | — | 52.4s |
| `image` (`raw`, Day 9 baseline) | 5 | 80.0% | 20.0% | 60.00% | 50.00% | 0.00% | 0.4000 | 0.1569 | 0.3671 | 4.5s | 19.0s |
| `image` (`upscale_sharpen`, Days 13–14) | 10 | **100.0%** | 40.0% | 77.78% | 37.50% | 25.00% | 0.2791 | **0.1067** | **0.3658** | 21.3s | 55.4s |

## 2. Error Attribution (`CER <= 0.10` vs. `CER > 0.10`)
Across both real-image runs (`raw` `n=5` and `upscale_sharpen` `n=10`):
- **`low_ocr_err_total_acc` (`CER <= 0.10`):** **100.0%**
- **`high_ocr_err_total_acc` (`CER > 0.10`):** **50.0%**

**Conclusion:** When RapidOCR reads text cleanly (`CER <= 0.10`), the fine-tuned `Qwen2.5-3B` extractor achieves 100% `total_price` accuracy. Degradation on real receipt photos is primarily driven by OCR character errors (merged spaces such as `REDBEANBREAD`, punctuation swaps `.` vs `,`, and misread headers like `SUB TOIA`).

## 3. OCR Preprocessing Ablation (`CORD-v2` `test`, `n = 20`)
Measured via `eval/ocr_ablation.py` (ONNX Runtime CPU, warmed session):

| Variant | Mean CER | Mean WER | `p50` OCR Latency |
|---|---:|---:|---:|
| `raw` | 0.1732 | 0.4634 | 5.85s |
| `clahe` | 0.1845 | 0.4831 | 6.17s |
| `upscale` (2x if min side `< 1000px`) | 0.1650 | **0.4279** | 11.43s |
| `upscale_sharpen` | **0.1607** | 0.4519 | 6.42s |

## 4. CPU Latency Profiling Findings (Baseline for Phase 3)
Profiling a live request and image sizes in `CORD-v2` `[0..4]` revealed why the 10-image run took `17m18s`:
1. **CPU Token Generation Rate:** `~3.22` generated tokens/sec (`eval_duration = 12.1s` for 39 tokens; `prompt_eval_duration = 2.3s` for 51 tokens), so full 120–250 token receipts take ~35–60s per LLM call.
2. **40% Fallback Amplification:** In `image` mode, noisy OCR triggered `ValidationError` → schema fallback on `4/10` receipts, doubling LLM calls on those samples.
3. **4x Pixel Inflation in `upscale_sharpen`:** `min_side_threshold=1000` upscaled already-sharp `864×1296` (~1.1 MP) and `960×1280` (~1.2 MP) images to `1728×2592` (~4.5 MP) and `1920×2560` (~4.9 MP), raising `ocr_p50_ms` from `4.5s` (`raw`) to `21.3s`. Lowering `min_side_threshold` (so only truly low-res `<700px` receipts upscale) is targeted for Phase 3.

## 5. Phase 3 Optimization Results (`eval/cpu_profile_results.json`)
Measured on the same 12-logical-core CPU machine using `eval/cpu_profile.py`:

### OCR Upscale Bound Tuning (`min_side_threshold` / `max_side`)
| Config | Mean Megapixels | `p50` OCR Latency |
|---|---:|---:|
| `raw` | 0.97 MP | 11.12s |
| `old_1000_3000` | 3.89 MP | 16.59s |
| **`tuned_650_1600`** | **1.14 MP** | **8.98s** |

Lowering `min_side_threshold` to `650` and `max_side` to `1600` eliminated the 4x pixel bloat (**3.4x fewer megapixels**, **~1.85x faster** than `old_1000_3000`).

### Ollama CPU Thread & Context Sweep (`prompt_toks=82`, `gen_toks=92`, `Q4_K_M`)
| Config | `load_ms` | `prompt_eval_ms` | `eval_ms` | `wall_ms` | Decode `tok/s` |
|---|---:|---:|---:|---:|---:|
| `ctx2048_auto` | 15.89s | 5.01s | 23.16s | 46.38s | 3.97 |
| `ctx1024_auto` | 10.17s | 3.05s | 22.97s | 36.22s | 4.01 |
| `ctx1024_t6` | 8.81s | 3.86s | 22.02s | 34.77s | 4.18 |
| **`ctx1024_t8`** | **8.82s** | **3.37s** | **20.00s** | **32.24s** | **4.60** |

`OLLAMA_NUM_THREADS` is now configurable via environment variable and `tokens_per_sec` is surfaced directly in API telemetry (`meta.tokens_per_sec`).
