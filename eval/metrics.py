
from typing import Any, Sequence


def normalize_ocr_text(text: str, lowercase: bool = True) -> str:

    collapsed = " ".join(text.split())

    return collapsed.lower() if lowercase else collapsed


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """
    Compute Levenshtein distance between two sequences.
    """
    a_len, b_len = len(seq_a), len(seq_b)

    if a_len == 0:
        return b_len
    if b_len == 0:
        return a_len
    if a_len < b_len: 
        seq_a, seq_b = seq_b, seq_a
        a_len, b_len = b_len, a_len

    # Initialize DP table (size (a_len+1) x (b_len+1))
    prev_row = list(range(b_len + 1))

    for i in range(1, a_len + 1):
        curr_row = [i] * (b_len + 1)

        for j in range(1, b_len + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            curr_row[j] = min(
                prev_row[j] + 1,        # Deletion
                curr_row[j - 1] + 1,    # Insertion
                prev_row[j - 1] + cost  # Substitution
            )

        prev_row = curr_row

    return prev_row[b_len]
    
def compute_cer(reference: str, hypothesis: str, lowercase: bool = True) -> float:

    reference = normalize_ocr_text(reference,lowercase=lowercase)
    hypothesis = normalize_ocr_text(hypothesis,lowercase=lowercase)

    if not hypothesis and not reference:
        return 0.0
    elif hypothesis and not reference:
        return 1.0
    else:
        return levenshtein_distance(reference, hypothesis) / len(reference)

def compute_wer(reference: str, hypothesis: str, lowercase: bool = True) -> float:
    reference = normalize_ocr_text(reference,lowercase=lowercase)
    hypothesis = normalize_ocr_text(hypothesis,lowercase=lowercase)

    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    if not ref_words and not hyp_words:
        return 0.0
    elif not ref_words and  hyp_words:
        return 1.0
    else:
        return levenshtein_distance(ref_words,hyp_words) / len(ref_words)