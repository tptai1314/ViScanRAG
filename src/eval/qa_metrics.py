"""QA and Vietnamese-specific OCR error metrics (ANLS, CER, WER, Diacritic-Free CER, DER)."""

from __future__ import annotations

import re
import unicodedata


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def levenshtein_distance(s1: str | list[str], s2: str | list[str]) -> int:
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            ins = prev[j] + 1
            dele = curr[j - 1] + 1
            sub = prev[j - 1] + (0 if c1 == c2 else 1)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def anls_score(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA standard, Biten et al. 2019)."""
    pred = _normalize_text(prediction)
    gt = _normalize_text(ground_truth)
    if not gt and not pred:
        return 1.0
    max_len = max(len(pred), len(gt))
    if max_len == 0:
        return 0.0
    nl = levenshtein_distance(pred, gt) / float(max_len)
    sim = 1.0 - nl
    return sim if sim >= threshold else 0.0


def strip_vietnamese_diacritics(text: str) -> str:
    """Remove Vietnamese tone & vowel marks while preserving base Latin letters."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def cer_score(reference: str, hypothesis: str) -> float:
    """Character Error Rate (Unicode NFC normalized, lowercased, collapsed whitespace)."""
    ref = _normalize_text(reference)
    hyp = _normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return min(1.0, levenshtein_distance(ref, hyp) / float(len(ref)))


def wer_score(reference: str, hypothesis: str) -> float:
    """Word Error Rate (Unicode NFC normalized, whitespace-tokenized)."""
    ref_w = _normalize_text(reference).split()
    hyp_w = _normalize_text(hypothesis).split()
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    return min(1.0, levenshtein_distance(ref_w, hyp_w) / float(len(ref_w)))


def diacritic_free_cer_score(reference: str, hypothesis: str) -> float:
    """CER computed after stripping Vietnamese diacritics from both reference and hypothesis."""
    return cer_score(
        strip_vietnamese_diacritics(reference),
        strip_vietnamese_diacritics(hypothesis),
    )


def vietnamese_diacritic_error_rate(reference: str, hypothesis: str) -> float:
    """Vietnamese Diacritic Error Rate (DER) at word level (Unicode NFC normalized).

    Counts diacritic-bearing words in `reference` whose base (diacritic-stripped)
    form appears in `hypothesis` with wrong/missing diacritics, divided by total
    diacritic-bearing words in `reference`.
    """
    ref_words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", reference).lower())
    hyp_words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", hypothesis).lower())

    hyp_by_base: dict[str, set[str]] = {}
    for w in hyp_words:
        base = strip_vietnamese_diacritics(w)
        hyp_by_base.setdefault(base, set()).add(w)

    diacritic_ref_words = [
        w for w in ref_words if strip_vietnamese_diacritics(w) != w
    ]
    if not diacritic_ref_words:
        return 0.0

    diacritic_errors = 0
    for w in diacritic_ref_words:
        base = strip_vietnamese_diacritics(w)
        candidates = hyp_by_base.get(base, set())
        if w not in candidates and candidates:
            diacritic_errors += 1

    return diacritic_errors / float(len(diacritic_ref_words))


def ocr_quality_metrics(reference: str, hypothesis: str) -> dict[str, float]:
    """Return full OCR degradation suite: CER, WER, Diacritic-Free CER, and DER."""
    return {
        "cer": round(cer_score(reference, hypothesis), 4),
        "wer": round(wer_score(reference, hypothesis), 4),
        "cer_no_diacritics": round(diacritic_free_cer_score(reference, hypothesis), 4),
        "der": round(vietnamese_diacritic_error_rate(reference, hypothesis), 4),
    }
