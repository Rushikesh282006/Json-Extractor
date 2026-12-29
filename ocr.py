import io
from functools import lru_cache
from statistics import median
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from rapidocr_onnxruntime import RapidOCR


@lru_cache(maxsize=1)
def get_ocr_engine() -> RapidOCR:
    """Lazily initialize RapidOCR once per process."""
    return RapidOCR()


def _sort_boxes_reading_order(detections: list) -> str:
    """Group OCR bounding boxes into horizontal lines and sort left-to-right."""
    if not detections:
        return ""

    items: List[Tuple[float, float, float, str]] = []
    heights: List[float] = []

    for entry in detections:
        box, text = entry[0], str(entry[1]).strip()
        if not text:
            continue
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        center_y = (min(ys) + max(ys)) / 2.0
        min_x = min(xs)
        height = max(ys) - min(ys)
        heights.append(height)
        items.append((center_y, min_x, height, text))

    if not items:
        return ""

    row_threshold = max(8.0, (median(heights) if heights else 16.0) * 0.5)
    items.sort(key=lambda item: item[0])

    rows: List[List[Tuple[float, float, float, str]]] = []
    for item in items:
        if not rows:
            rows.append([item])
            continue
        row_avg_y = sum(x[0] for x in rows[-1]) / len(rows[-1])
        if abs(item[0] - row_avg_y) <= row_threshold:
            rows[-1].append(item)
        else:
            rows.append([item])

    lines: List[str] = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        lines.append(" ".join(item[3] for item in row))

    return "\n".join(lines)


def preprocess_image(
    rgb_array: np.ndarray,
    mode: str = "upscale_sharpen",
    min_side_threshold: int = 1000,
    max_side: int = 3000,
) -> np.ndarray:
    """Apply configurable preprocessing before RapidOCR inference."""
    if mode == "raw":
        return rgb_array

    if mode not in {"upscale", "upscale_sharpen"}:
        raise ValueError(f"Unsupported OCR preprocessing mode: {mode}")

    h, w = rgb_array.shape[:2]
    processed = rgb_array
    if min(h, w) < min_side_threshold:
        scale = min(2.0, max_side / max(h, w))
        if scale > 1.0:
            processed = cv2.resize(
                rgb_array, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )

    if mode == "upscale":
        return processed

    blurred = cv2.GaussianBlur(processed, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(processed, 1.5, blurred, -0.5, 0)


def extract_text_from_image(
    image_bytes: bytes,
    max_pixels: int = 25_000_000,
    preprocess: str = "upscale_sharpen",
) -> str:
    """Validate image bytes and return OCR text in reading order."""
    if not image_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format not in {"PNG", "JPEG", "WEBP", "BMP", "TIFF"}:
                raise ValueError(f"Unsupported image format: {img.format}")

            if img.width * img.height > max_pixels:
                raise ValueError(f"Image exceeds {max_pixels} pixel limit.")

            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_array = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as err:
        raise ValueError("Uploaded file is not a valid image.") from err

    rgb_array = preprocess_image(rgb_array, mode=preprocess)
    engine = get_ocr_engine()
    detections, _ = engine(rgb_array)
    return _sort_boxes_reading_order(detections or [])