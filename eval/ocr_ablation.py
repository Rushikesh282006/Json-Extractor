import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
from datasets import load_dataset
from PIL import ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from eval.benchmark import build_ocr_text  # noqa: E402
from eval.metrics import compute_cer, compute_wer  # noqa: E402
from ocr import _sort_boxes_reading_order, get_ocr_engine  # noqa: E402


def prep_raw(img: np.ndarray) -> np.ndarray:
    """Return EXIF-normalized RGB image unchanged."""
    return img


def prep_upscale(img: np.ndarray, min_side_threshold: int = 1000, max_side: int = 3000) -> np.ndarray:
    """Upscale small receipt images 2x using bicubic interpolation (capped at max_side)."""
    h, w = img.shape[:2]
    if min(h, w) >= min_side_threshold:
        return img
    scale = min(2.0, max_side / max(h, w))
    if scale <= 1.0:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def prep_clahe(img: np.ndarray) -> np.ndarray:
    """Boost local contrast on faded thermal receipts via grayscale CLAHE."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def prep_upscale_sharpen(img: np.ndarray) -> np.ndarray:
    """Upscale small receipts and apply subtle unsharp masking."""
    up = prep_upscale(img)
    blurred = cv2.GaussianBlur(up, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(up, 1.5, blurred, -0.5, 0)


PREPROCESSORS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": prep_raw,
    "upscale": prep_upscale,
    "clahe": prep_clahe,
    "upscale_sharpen": prep_upscale_sharpen,
}


def run_ablation(limit: int = 20) -> Dict[str, Dict[str, float]]:
    """Evaluate OCR preprocessors on CORD-v2 test images using CER, WER, and latency."""
    ds = load_dataset("naver-clova-ix/cord-v2", split="test").select_columns(
        ["ground_truth", "image"]
    )
    if limit > 0:
        ds = ds.select(range(min(limit, len(ds))))

    samples: List[Tuple[np.ndarray, str]] = []
    for row in ds:
        rgb = np.array(ImageOps.exif_transpose(row["image"]).convert("RGB"))
        gt_text = build_ocr_text(json.loads(row["ground_truth"]))
        samples.append((rgb, gt_text))

    engine = get_ocr_engine()
    if samples:
        engine(samples[0][0])  # Warmup ONNX session outside timed loop

    results: Dict[str, Dict[str, float]] = {}
    for name, fn in PREPROCESSORS.items():
        cers: List[float] = []
        wers: List[float] = []
        latencies: List[float] = []

        for idx, (rgb, gt_text) in enumerate(samples):
            t0 = time.perf_counter()
            proc = fn(rgb)
            detections, _ = engine(proc)
            ocr_text = _sort_boxes_reading_order(detections or [])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            cers.append(compute_cer(gt_text, ocr_text))
            wers.append(compute_wer(gt_text, ocr_text))
            latencies.append(elapsed_ms)
            print(
                f"[{name}] {idx + 1}/{len(samples)} cer={cers[-1]:.3f} wer={wers[-1]:.3f} ms={elapsed_ms:.0f}",
                flush=True,
            )

        results[name] = {
            "samples": len(samples),
            "mean_cer": round(statistics.mean(cers), 4) if cers else 0.0,
            "mean_wer": round(statistics.mean(wers), 4) if wers else 0.0,
            "p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        }

    print("\n=== OCR ABLATION SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)

    out_path = Path(__file__).resolve().parent / f"ocr_ablation_n{len(samples)}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved ablation results to {out_path}", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20, help="0 runs all 100 CORD-v2 test images")
    args = parser.parse_args()
    run_ablation(args.limit)
