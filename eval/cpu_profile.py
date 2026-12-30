import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
from datasets import load_dataset
from PIL import ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ocr import _sort_boxes_reading_order, get_ocr_engine, preprocess_image  # noqa: E402

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
SAMPLE_OCR = (
    "2x Iced Latte 9.00\n"
    "1x Croissant 4.50\n"
    "Subtotal 13.50\n"
    "Tax 1.35\n"
    "Total 14.85"
)


def profile_ocr(limit: int = 5) -> Dict[str, Any]:
    ds = load_dataset("naver-clova-ix/cord-v2", split="test").select_columns(["image"])
    ds = ds.select(range(min(limit, len(ds))))
    images = [np.array(ImageOps.exif_transpose(r["image"]).convert("RGB")) for r in ds]

    engine = get_ocr_engine()
    if images:
        engine(images[0])  # Warmup ONNX session

    configs = {
        "raw": lambda arr: preprocess_image(arr, mode="raw"),
        "old_1000_3000": lambda arr: preprocess_image(
            arr, mode="upscale_sharpen", min_side_threshold=1000, max_side=3000
        ),
        "tuned_650_1600": lambda arr: preprocess_image(
            arr, mode="upscale_sharpen", min_side_threshold=650, max_side=1600
        ),
    }

    out: Dict[str, Any] = {}
    for name, fn in configs.items():
        latencies: List[float] = []
        pixels_mp: List[float] = []
        for arr in images:
            t0 = time.perf_counter()
            proc = fn(arr)
            detections, _ = engine(proc)
            _sort_boxes_reading_order(detections or [])
            latencies.append((time.perf_counter() - t0) * 1000.0)
            pixels_mp.append((proc.shape[0] * proc.shape[1]) / 1e6)
        out[name] = {
            "p50_ms": round(statistics.median(latencies), 1),
            "mean_megapixels": round(statistics.mean(pixels_mp), 2),
        }
        print(f"[ocr:{name}] {out[name]}", flush=True)
    return out


def profile_ollama(model: str = "json-extractor") -> List[Dict[str, Any]]:
    configs = [
        {"name": "ctx2048_auto", "num_ctx": 2048, "num_predict": 512, "num_thread": None},
        {"name": "ctx1024_auto", "num_ctx": 1024, "num_predict": 384, "num_thread": None},
        {"name": "ctx1024_t6", "num_ctx": 1024, "num_predict": 384, "num_thread": 6},
        {"name": "ctx1024_t8", "num_ctx": 1024, "num_predict": 384, "num_thread": 8},
    ]

    results: List[Dict[str, Any]] = []
    with httpx.Client(timeout=180.0) as client:
        for cfg in configs:
            options: Dict[str, Any] = {
                "temperature": 0.0,
                "num_ctx": cfg["num_ctx"],
                "num_predict": cfg["num_predict"],
            }
            if cfg["num_thread"] is not None:
                options["num_thread"] = cfg["num_thread"]
            payload = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a precise data extraction engine. Extract details into valid, raw JSON only.",
                    },
                    {
                        "role": "user",
                        "content": f"Extract the receipt details into JSON.\n\n{SAMPLE_OCR}",
                    },
                ],
                "format": "json",
                "stream": False,
                "keep_alive": "15m",
                "options": options,
            }
            t0 = time.perf_counter()
            r = client.post(OLLAMA_CHAT_URL, json=payload).json()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            eval_ms = r.get("eval_duration", 0) / 1e6
            gen_toks = r.get("eval_count", 0)
            entry = {
                "config": cfg["name"],
                "load_ms": round(r.get("load_duration", 0) / 1e6, 1),
                "prompt_eval_ms": round(r.get("prompt_eval_duration", 0) / 1e6, 1),
                "eval_ms": round(eval_ms, 1),
                "wall_ms": round(wall_ms, 1),
                "prompt_toks": r.get("prompt_eval_count", 0),
                "gen_toks": gen_toks,
                "tok_per_sec": round(gen_toks / (eval_ms / 1000.0), 2) if eval_ms else 0.0,
            }
            results.append(entry)
            print(f"[llm:{cfg['name']}] {entry}", flush=True)
    return results


def main() -> None:
    report = {
        "cpu_logical_cores": os.cpu_count(),
        "ocr": profile_ocr(limit=5),
        "ollama": profile_ollama(),
    }
    print("\n=== CPU PROFILE SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    out_path = Path(__file__).resolve().parent / "cpu_profile_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved profile to {out_path}", flush=True)


if __name__ == "__main__":
    main()
