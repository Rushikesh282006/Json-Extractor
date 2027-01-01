import argparse
import io
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from datasets import load_dataset
from pydantic import ValidationError

# Allow importing project modules from project root
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from eval.metrics import compute_cer, compute_wer  # noqa: E402
from ocr import extract_text_from_image  # noqa: E402
from reconciliation import parse_amount  # noqa: E402
from schemas import ReceiptSchema  # noqa: E402


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
SYSTEM_PROMPT = (
    "You are a precise data extraction engine. Extract details into valid, raw JSON only."
)


def norm_text(value: Optional[str]) -> str:
    """Normalize text for fair string comparison (collapse whitespace, lowercase)."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def norm_price(value: Optional[str]) -> str:
    """Normalize price strings using Decimal parsing so '28.000' matches '28,000'."""
    if not value:
        return ""
    parsed = parse_amount(str(value))
    if parsed is not None:
        return format(parsed.normalize(), "f")
    cleaned = re.sub(r"[^\d.,]", "", str(value))
    return cleaned.strip()


def build_ocr_text(gt: Dict[str, Any]) -> str:
    """Reconstruct raw OCR text identically to Cell 0 of the training notebook."""
    parts: List[str] = []
    for line in gt.get("valid_line", []):
        for word in line.get("words", []):
            text = word.get("text", "").strip()
            if text:
                parts.append(text)
    return " ".join(parts)


def parse_gt_receipt(gt_parse: Dict[str, Any]) -> Dict[str, Any]:
    """Safely extract menu items, subtotal, tax, and total from CORD-v2 gt_parse."""
    raw_menu = gt_parse.get("menu", [])
    if isinstance(raw_menu, dict):
        raw_menu = [raw_menu]

    menu_pairs: List[Tuple[str, str]] = []

    def _append_item(entry: Dict[str, Any]) -> None:
        nm = entry.get("nm")
        if isinstance(nm, list):
            nm = " ".join(str(x) for x in nm)
        price = entry.get("price")
        if isinstance(price, list):
            price = price[0] if price else ""
        if nm or price:
            menu_pairs.append((norm_text(nm), norm_price(price)))

    for item in raw_menu:
        if not isinstance(item, dict):
            continue
        _append_item(item)
        raw_sub_items = item.get("sub")
        if isinstance(raw_sub_items, dict):
            _append_item(raw_sub_items)
        elif isinstance(raw_sub_items, list):
            for sub_item in raw_sub_items:
                if isinstance(sub_item, dict):
                    _append_item(sub_item)

    raw_sub = gt_parse.get("sub_total")
    if isinstance(raw_sub, list):
        raw_sub = raw_sub[0] if raw_sub else {}
    subtotal_price = norm_price(raw_sub.get("subtotal_price")) if isinstance(raw_sub, dict) else ""
    tax_price = norm_price(raw_sub.get("tax_price")) if isinstance(raw_sub, dict) else ""

    raw_total = gt_parse.get("total", {})
    if isinstance(raw_total, list):
        raw_total = raw_total[0] if raw_total else {}
    total_price = norm_price(raw_total.get("total_price")) if isinstance(raw_total, dict) else ""

    return {
        "menu_pairs": menu_pairs,
        "subtotal_price": subtotal_price,
        "tax_price": tax_price,
        "total_price": total_price,
    }


def query_ollama(client: httpx.Client, model: str, ocr_text: str, fmt: Any) -> Tuple[str, float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Extract the receipt details into JSON.\n\n{ocr_text}"},
        ],
        "format": fmt,
        "stream": False,
        "keep_alive": "15m",
        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 512},
    }
    t0 = time.perf_counter()
    resp = client.post(OLLAMA_CHAT_URL, json=payload)
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return resp.json()["message"]["content"].strip(), elapsed_ms


def run_benchmark(
    model: str,
    mode: str,
    limit: int,
    input_source: str = "gt_ocr",
    ocr_preprocess: str = "upscale_sharpen",
) -> None:
    ds = load_dataset("naver-clova-ix/cord-v2", split="test")
    if input_source == "image":
        ds = ds.select_columns(["ground_truth", "image"])
    else:
        ds = ds.select_columns(["ground_truth"])
    if limit > 0:
        ds = ds.select(range(min(limit, len(ds))))

    schema = ReceiptSchema.model_json_schema()
    latencies: List[float] = []
    ocr_latencies: List[float] = []
    cers: List[float] = []
    wers: List[float] = []
    valid_count = 0
    fallback_count = 0

    total_eligible = 0
    total_hits = 0
    low_err_eligible = 0
    low_err_hits = 0
    high_err_eligible = 0
    high_err_hits = 0
    subtotal_eligible = 0
    subtotal_hits = 0
    tax_eligible = 0
    tax_hits = 0

    tp = fp = fn = 0
    records: List[Dict[str, Any]] = []

    with httpx.Client(timeout=300.0) as client:
        # Warmup call so cold model load isn't counted in receipt #0
        client.post(
            OLLAMA_CHAT_URL,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": "15m",
                "options": {"num_ctx": 2048,"num_predict": 1},
            },
        )
        for idx, row in enumerate(ds):
            gt = json.loads(row["ground_truth"])
            gt_ocr_text = build_ocr_text(gt)
            gt_parsed = parse_gt_receipt(gt.get("gt_parse", {}))

            ocr_ms = 0.0
            sample_cer = 0.0
            sample_wer = 0.0
            if input_source == "image":
                buf = io.BytesIO()
                row["image"].save(buf, format="PNG")
                ocr_t0 = time.perf_counter()
                try:
                    ocr_text = extract_text_from_image(
                        buf.getvalue(), preprocess=ocr_preprocess
                    )
                except ValueError:
                    ocr_text = ""
                ocr_ms = (time.perf_counter() - ocr_t0) * 1000.0
                sample_cer = compute_cer(gt_ocr_text, ocr_text)
                sample_wer = compute_wer(gt_ocr_text, ocr_text)
                ocr_latencies.append(ocr_ms)
                cers.append(sample_cer)
                wers.append(sample_wer)
            else:
                ocr_text = gt_ocr_text

            used_fallback = False
            pred: Optional[ReceiptSchema] = None
            raw_out = ""
            ms = 0.0

            if not ocr_text.strip():
                raw_out = "<EMPTY_OCR>"
            else:
                try:
                    if mode == "schema":
                        raw_out, ms = query_ollama(client, model, ocr_text, schema)
                    else:
                        raw_out, ms = query_ollama(client, model, ocr_text, "json")

                    try:
                        pred = ReceiptSchema.model_validate_json(raw_out)
                    except ValidationError:
                        if mode == "json_with_fallback":
                            used_fallback = True
                            fallback_count += 1
                            raw_out, ms2 = query_ollama(client, model, ocr_text, schema)
                            ms += ms2
                            try:
                                pred = ReceiptSchema.model_validate_json(raw_out)
                            except ValidationError:
                                pred = None
                except httpx.TimeoutException:
                    raw_out = "<TIMEOUT>"
                    ms = 300_000.0

            latencies.append(ms)

            if pred is not None:
                valid_count += 1
                pred_total = norm_price(pred.total.total_price)
                pred_sub = norm_price(pred.sub_total.subtotal_price) if pred.sub_total else ""
                pred_tax = norm_price(pred.sub_total.tax_price) if pred.sub_total else ""
                pred_pairs = [(norm_text(m.nm), norm_price(m.price)) for m in pred.menu]
            else:
                pred_total = pred_sub = pred_tax = ""
                pred_pairs = []

            if gt_parsed["total_price"]:
                total_eligible += 1
                hit = pred_total == gt_parsed["total_price"]
                if hit:
                    total_hits += 1
                if sample_cer <= 0.10:
                    low_err_eligible += 1
                    if hit:
                        low_err_hits += 1
                else:
                    high_err_eligible += 1
                    if hit:
                        high_err_hits += 1

            if gt_parsed["subtotal_price"]:
                subtotal_eligible += 1
                if pred_sub == gt_parsed["subtotal_price"]:
                    subtotal_hits += 1

            if gt_parsed["tax_price"]:
                tax_eligible += 1
                if pred_tax == gt_parsed["tax_price"]:
                    tax_hits += 1

            gt_counter = Counter(gt_parsed["menu_pairs"])
            pred_counter = Counter(pred_pairs)
            overlap = sum((gt_counter & pred_counter).values())
            tp += overlap
            fp += sum(pred_counter.values()) - overlap
            fn += sum(gt_counter.values()) - overlap

            records.append(
                {
                    "idx": idx,
                    "valid": pred is not None,
                    "fallback": used_fallback,
                    "latency_ms": round(ms, 1),
                    "ocr_ms": round(ocr_ms, 1),
                    "cer": round(sample_cer, 4),
                    "wer": round(sample_wer, 4),
                    "gt": gt_parsed,
                    "pred": pred.model_dump() if pred else raw_out,
                }
            )
            print(
                f"[{idx + 1}/{len(ds)}] valid={pred is not None} "
                f"cer={sample_cer:.3f} ocr_ms={ocr_ms:.0f} llm_ms={ms:.0f}",
                flush=True,
            )

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    sorted_lat = sorted(latencies)
    p50 = statistics.median(sorted_lat) if sorted_lat else 0.0
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0

    summary = {
        "model": model,
        "mode": mode,
        "input_source": input_source,
        "ocr_preprocess": ocr_preprocess if input_source == "image" else None,
        "samples": len(ds),
        "schema_valid_rate": round(valid_count / len(ds), 4),
        "fallback_rate": round(fallback_count / len(ds), 4),
        "total_price_acc": round(total_hits / total_eligible, 4) if total_eligible else None,
        "subtotal_acc": round(subtotal_hits / subtotal_eligible, 4) if subtotal_eligible else None,
        "tax_acc": round(tax_hits / tax_eligible, 4) if tax_eligible else None,
        "menu_precision": round(precision, 4),
        "menu_recall": round(recall, 4),
        "menu_f1": round(f1, 4),
        "mean_cer": round(statistics.mean(cers), 4) if cers else None,
        "mean_wer": round(statistics.mean(wers), 4) if wers else None,
        "ocr_p50_ms": round(statistics.median(ocr_latencies), 1) if ocr_latencies else 0.0,
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "low_ocr_err_total_acc": (
            round(low_err_hits / low_err_eligible, 4) if low_err_eligible else None
        ),
        "high_ocr_err_total_acc": (
            round(high_err_hits / high_err_eligible, 4) if high_err_eligible else None
        ),
    }

    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))

    suffix = f"{input_source}_{ocr_preprocess}" if input_source == "image" else input_source
    out_path = (
        Path(__file__).resolve().parent
        / f"results_{model.replace(':', '_')}_{mode}_{suffix}_n{len(ds)}.json"
    )
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"Saved detailed results to {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="json-extractor")
    parser.add_argument("--mode", choices=["schema", "json_with_fallback"], default="json_with_fallback")
    parser.add_argument("--input-source", choices=["gt_ocr", "image"], default="gt_ocr")
    parser.add_argument(
        "--ocr-preprocess",
        choices=["raw", "upscale", "upscale_sharpen"],
        default="upscale_sharpen",
    )
    parser.add_argument("--limit", type=int, default=20, help="0 runs all 100 CORD-v2 test receipts")
    args = parser.parse_args()
    run_benchmark(
        args.model, args.mode, args.limit, args.input_source, args.ocr_preprocess
    )