import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from eval.metrics import (  # noqa: E402
    compute_cer,
    compute_wer,
    levenshtein_distance,
    normalize_ocr_text,
)


def test_levenshtein_distance_known_and_symmetric():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("ab", "abcd") == 2
    assert levenshtein_distance("abcd", "ab") == 2
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance(["a", "b"], ["a", "c"]) == 1


def test_normalize_ocr_text_whitespace_and_case():
    assert normalize_ocr_text("Latte\n  9.00\t") == "latte 9.00"
    assert normalize_ocr_text("Latte\n  9.00", lowercase=False) == "Latte 9.00"


def test_cer_and_wer_exact_and_normalized_match():
    assert compute_cer("Iced Latte 9.00", "Iced Latte 9.00") == 0.0
    assert compute_wer("Iced Latte 9.00", "Iced Latte 9.00") == 0.0
    assert compute_cer("Latte\n9.00", "latte   9.00") == 0.0
    assert compute_wer("Latte\n9.00", "latte   9.00") == 0.0
    assert compute_cer("Latte\n9.00", "latte   9.00", lowercase=False) > 0.0
    assert compute_wer("Latte\n9.00", "latte   9.00", lowercase=False) > 0.0


def test_cer_and_wer_known_edits():
    assert compute_cer("10.00", "10.05") == pytest.approx(0.2)
    assert compute_wer("10.00", "10.05") == pytest.approx(1.0)
    assert compute_wer("iced latte 9.00", "iced coffee 9.00") == pytest.approx(1.0 / 3.0)


def test_cer_and_wer_empty_edges():
    assert compute_cer("", "") == 0.0
    assert compute_wer("", "") == 0.0
    assert compute_cer("", "abc") == 1.0
    assert compute_wer("", "abc") == 1.0
    assert compute_cer("abc", "") == 1.0
    assert compute_wer("abc", "") == 1.0
