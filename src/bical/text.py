from __future__ import annotations

import re
from collections import Counter

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def rouge_n_recall(reference: str, candidate: str, n: int = 2) -> float:
    ref = tokens(reference.lower())
    cand = tokens(candidate.lower())
    if len(ref) < n:
        return 1.0 if ref == cand else 0.0
    ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
    cand_ngrams = Counter(tuple(cand[i : i + n]) for i in range(max(0, len(cand) - n + 1)))
    overlap = sum((ref_ngrams & cand_ngrams).values())
    return overlap / max(1, sum(ref_ngrams.values()))


def replace_spans(text: str, replacements: list[tuple[int, int, str]]) -> str:
    output = text
    for start, end, value in sorted(replacements, reverse=True):
        if not 0 <= start <= end <= len(output):
            raise ValueError("Replacement span is outside the text.")
        output = output[:start] + value + output[end:]
    return output
