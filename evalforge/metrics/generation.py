"""Text generation metrics: BLEU, ROUGE-L."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from evalforge.core.registry import metric


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


@metric("bleu")
def bleu_score(
    references: np.ndarray,
    hypotheses: np.ndarray,
    max_n: int = 4,
) -> float:
    """Corpus-level BLEU score (simplified, no brevity penalty smoothing).

    Expects arrays of whitespace-tokenized strings.
    """
    precisions: list[float] = []
    total_hyp_len = 0
    total_ref_len = 0

    for n in range(1, max_n + 1):
        clipped_count = 0
        total_count = 0

        for ref_str, hyp_str in zip(references, hypotheses):
            ref_tokens = str(ref_str).split()
            hyp_tokens = str(hyp_str).split()

            if n == 1:
                total_hyp_len += len(hyp_tokens)
                total_ref_len += len(ref_tokens)

            ref_ngrams = _ngrams(ref_tokens, n)
            hyp_ngrams = _ngrams(hyp_tokens, n)

            for ng, count in hyp_ngrams.items():
                clipped_count += min(count, ref_ngrams.get(ng, 0))
                total_count += count

        if total_count == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped_count / total_count)

    if any(p == 0 for p in precisions):
        return 0.0

    log_avg = sum(np.log(p) for p in precisions) / max_n

    bp = 1.0
    if total_hyp_len < total_ref_len and total_ref_len > 0:
        bp = np.exp(1 - total_ref_len / total_hyp_len)

    return float(bp * np.exp(log_avg))


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Longest common subsequence length via dynamic programming."""
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]


@metric("rouge_l")
def rouge_l(references: np.ndarray, hypotheses: np.ndarray) -> float:
    """ROUGE-L F1 score averaged across the corpus."""
    scores: list[float] = []
    for ref_str, hyp_str in zip(references, hypotheses):
        ref_tokens = str(ref_str).split()
        hyp_tokens = str(hyp_str).split()

        if not ref_tokens or not hyp_tokens:
            scores.append(0.0)
            continue

        lcs = _lcs_length(ref_tokens, hyp_tokens)
        p = lcs / len(hyp_tokens) if hyp_tokens else 0.0
        r = lcs / len(ref_tokens) if ref_tokens else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        scores.append(f1)

    return float(np.mean(scores)) if scores else 0.0
