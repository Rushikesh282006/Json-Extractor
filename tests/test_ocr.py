import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import ocr  # noqa: E402


def test_sort_boxes_tilted_same_line():
    detections = [
        [[[148.0, 388.0], [221.0, 386.0], [221.0, 405.0], [149.0, 407.0]], "-TICKET CP", "0.95"],
        [[[43.0, 391.0], [92.0, 390.0], [92.0, 409.0], [44.0, 411.0]], "901016", "0.95"],
    ]
    assert ocr._sort_boxes_reading_order(detections) == "901016 -TICKET CP"


def test_sort_boxes_separates_distinct_rows():
    detections = [
        [[[10.0, 60.0], [80.0, 60.0], [80.0, 80.0], [10.0, 80.0]], "Row2", "0.95"],
        [[[10.0, 10.0], [80.0, 10.0], [80.0, 30.0], [10.0, 30.0]], "Row1", "0.95"],
    ]
    assert ocr._sort_boxes_reading_order(detections) == "Row1\nRow2"


def test_rejects_unsupported_image_format():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color="white").save(buf, format="GIF")

    with pytest.raises(ValueError, match="Unsupported image format"):
        ocr.extract_text_from_image(buf.getvalue())


def test_rejects_decompression_bomb_pixel_limit():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color="white").save(buf, format="PNG")

    with pytest.raises(ValueError, match="pixel limit"):
        ocr.extract_text_from_image(buf.getvalue(), max_pixels=5_000)


def test_applies_exif_transpose_and_rgb_mode(monkeypatch: pytest.MonkeyPatch):
    # Create a 20x10 grayscale JPEG tagged with EXIF Orientation=6 (90 deg CW -> 10x20, shape (20, 10, 3))
    buf = io.BytesIO()
    img = Image.new("L", (20, 10), color=255)
    exif = Image.Exif()
    exif[274] = 6
    img.save(buf, format="JPEG", exif=exif)

    captured = {}

    def fake_engine(arr):
        captured["shape"] = arr.shape
        return [[[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], "Total 5.00", "0.99"]], [0.1]

    monkeypatch.setattr(ocr, "get_ocr_engine", lambda: fake_engine)
    text = ocr.extract_text_from_image(buf.getvalue(), preprocess="raw")

    assert text == "Total 5.00"
    assert captured["shape"] == (20, 10, 3)


def test_preprocess_image_modes_and_bounds():
    small = np.zeros((100, 80, 3), dtype=np.uint8)
    assert ocr.preprocess_image(small, mode="raw").shape == (100, 80, 3)
    assert ocr.preprocess_image(small, mode="upscale").shape == (200, 160, 3)
    assert ocr.preprocess_image(small, mode="upscale_sharpen").shape == (200, 160, 3)

    # Already-sharp 1+ MP receipt (min side >= 650) should not upscale 4x
    medium = np.zeros((1296, 864, 3), dtype=np.uint8)
    assert ocr.preprocess_image(medium, mode="upscale").shape == (1296, 864, 3)
    assert ocr.preprocess_image(medium, mode="upscale_sharpen").shape == (1296, 864, 3)


def test_preprocess_image_rejects_unknown_mode():
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported OCR preprocessing mode"):
        ocr.preprocess_image(img, mode="invalid_mode")
