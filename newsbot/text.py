"""Vietnamese text helpers: normalisation, tokenisation, sentence-aware chunking."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from newsbot.sentences import split_sentences

_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def fold(text: str) -> str:
    """Lowercase and strip diacritics ("Đà Nẵng" -> "da nang")."""
    folded = nfc(text).casefold().replace("đ", "d")
    folded = unicodedata.normalize("NFD", folded)
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")


def syllables(text: str) -> list[str]:
    """Lowercase syllable tokens; word-segmentation underscores are split."""
    return _TOKEN.findall(nfc(text).casefold())


@lru_cache(maxsize=1)
def _pyvi():
    from pyvi import ViTokenizer

    return ViTokenizer


def bm25_tokens(text: str, *, tokenizer: str = "syllable", bigrams: bool = True) -> list[str]:
    """Tokens for lexical search. Syllable bigrams approximate two-syllable words."""
    if tokenizer == "pyvi":
        words = [w.casefold() for w in _pyvi().tokenize(nfc(text)).split() if _TOKEN.search(w)]
        return words
    tokens = syllables(text)
    if bigrams:
        tokens = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    return tokens


def overlap_ratio(a: str, b: str) -> float:
    """Share of ``a``'s syllables (with multiplicity) that also occur in ``b``."""
    ca, cb = Counter(syllables(a)), Counter(syllables(b))
    total = sum(ca.values())
    return sum((ca & cb).values()) / total if total else 0.0


def bigram_overlap(a: str, b: str) -> float:
    """Share of ``a``'s syllable bigrams that also occur in ``b``: how much wording a question copies from a
    passage. High values make retrieval easy for lexical matching, so evaluation reports results by this."""
    sa, sb = syllables(a), syllables(b)
    pairs_a = list(zip(sa, sa[1:]))
    pairs_b = set(zip(sb, sb[1:]))
    return sum(p in pairs_b for p in pairs_a) / len(pairs_a) if pairs_a else 0.0


@dataclass
class Chunk:
    chunk_id: int
    text: str
    word_start: int


def chunk_text(text: str, *, max_words: int = 180, overlap_sentences: int = 1, min_words: int = 25) -> list[Chunk]:
    """Split text into passages of whole sentences, about ``max_words`` long.

    Neighbouring passages share ``overlap_sentences`` sentences so a fact on a
    boundary is complete in at least one passage. A sentence longer than
    ``max_words`` becomes its own passage.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    lengths = [len(s.split()) for s in sentences]
    starts = [0]
    for length in lengths[:-1]:
        starts.append(starts[-1] + length)

    chunks: list[tuple[int, int]] = []  # [start, end) sentence ranges
    i = 0
    while i < len(sentences):
        j, words = i, 0
        while j < len(sentences) and (words == 0 or words + lengths[j] <= max_words):
            words += lengths[j]
            j += 1
        chunks.append((i, j))
        if j >= len(sentences):
            break
        i = max(j - overlap_sentences, i + 1)

    if len(chunks) > 1:
        last_start, last_end = chunks[-1]
        if sum(lengths[last_start:last_end]) < min_words:
            prev_start, _ = chunks[-2]
            chunks[-2:] = [(prev_start, last_end)]

    return [
        Chunk(chunk_id=n, text=" ".join(sentences[a:b]), word_start=starts[a])
        for n, (a, b) in enumerate(chunks)
    ]
