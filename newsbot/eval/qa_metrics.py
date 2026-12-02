"""Answer metrics (exact match, token F1) and ranking metrics (Recall@k, MRR, nDCG)."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Iterable, Sequence

from newsbot.text import nfc

_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_answer(text: str) -> list[str]:
    """Lowercase NFC syllables without punctuation or citation marks ("[1]")."""
    text = _CITATION.sub(" ", nfc(text).casefold())
    return _PUNCT.sub(" ", text).split()


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def contains_answer(prediction: str, gold: str) -> float:
    """1 when the gold answer's syllables appear contiguously in the prediction."""
    pred, ref = " ".join(normalize_answer(prediction)), " ".join(normalize_answer(gold))
    return float(bool(ref) and f" {ref} " in f" {pred} ")


def cited_numbers(text: str) -> list[int]:
    return [int(n) for group in _CITATION.findall(text) for n in re.findall(r"\d+", group)]


def first_rank(ranked: Sequence[str], relevant: str | Iterable[str]) -> int | None:
    """1-based rank of the first relevant item, or None."""
    targets = {relevant} if isinstance(relevant, str) else set(relevant)
    for rank, item in enumerate(ranked, start=1):
        if item in targets:
            return rank
    return None


def recall_at_k(rank: int | None, k: int) -> float:
    return float(rank is not None and rank <= k)


def reciprocal_rank(rank: int | None, k: int = 10) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def ndcg_at_k(rank: int | None, k: int = 10) -> float:
    """nDCG with one relevant item: 1 / log2(rank + 1)."""
    return 1.0 / math.log2(rank + 1) if rank is not None and rank <= k else 0.0
