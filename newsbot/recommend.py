"""Recommendations from article embeddings: similar articles and a reader profile with MMR diversity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from newsbot.config import get_settings
from newsbot.corpus import Filters


@dataclass
class Profile:
    """Articles the reader opened, with a weight per interaction (newest last)."""

    events: list[tuple[str, float]] = field(default_factory=list)

    def add(self, article_id: str, weight: float = 1.0) -> None:
        self.events.append((str(article_id), float(weight)))
        self.events = self.events[-get_settings().recommender.history_size:]

    @property
    def read_ids(self) -> set[str]:
        return {aid for aid, _ in self.events}


def mmr(candidates: np.ndarray, relevance: np.ndarray, vectors: np.ndarray, k: int, diversity: float) -> list[int]:
    chosen: list[int] = []
    pool = list(range(len(candidates)))
    while pool and len(chosen) < k:
        if chosen:
            redundancy = (vectors[pool] @ vectors[chosen].T).max(axis=1)
        else:
            redundancy = np.zeros(len(pool))
        scores = (1 - diversity) * relevance[pool] - diversity * redundancy
        best = pool[int(np.argmax(scores))]
        chosen.append(best)
        pool.remove(best)
    return [int(candidates[i]) for i in chosen]


class Recommender:
    def __init__(self, corpus, index) -> None:
        self.corpus = corpus
        self.vectors = index.article_vectors

    def _rank(self, query_vec: np.ndarray, filters: Filters | None, exclude: set[str], limit: int) -> list[dict[str, Any]]:
        cfg = get_settings().recommender
        allowed = self.corpus.mask(filters).to_numpy() & ~self.corpus.df["id"].isin(exclude).to_numpy()
        candidates = np.flatnonzero(allowed)
        if candidates.size == 0:
            return []
        sims = self.vectors[candidates] @ query_vec
        top = np.argsort(-sims)[: cfg.candidate_pool]
        picked = mmr(candidates[top], sims[top], self.vectors[candidates[top]], limit, cfg.diversity)
        return [self.corpus.card(p) for p in picked]

    def similar(self, article_id: str, limit: int = 5, filters: Filters | None = None) -> list[dict[str, Any]]:
        pos = self.corpus.position(article_id)
        if pos is None:
            return []
        return self._rank(self.vectors[pos], filters, {article_id}, limit)

    def for_profile(self, profile: Profile | None, limit: int = 5, filters: Filters | None = None) -> tuple[list[dict[str, Any]], str]:
        positions = [(self.corpus.position(aid), w) for aid, w in (profile.events if profile else [])]
        positions = [(p, w) for p, w in positions if p is not None]
        if not positions:
            return self._cold_start(limit, filters), "Tin mới nổi bật"
        # Newer interactions count more (exponential decay over the history).
        n = len(positions)
        weights = np.asarray([w * 0.85 ** (n - 1 - i) for i, (_, w) in enumerate(positions)], dtype=np.float32)
        vec = (self.vectors[[p for p, _ in positions]] * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return self._cold_start(limit, filters), "Tin mới nổi bật"
        return self._rank(vec / norm, filters, profile.read_ids, limit), "Gợi ý theo các bài bạn đã đọc"

    def _cold_start(self, limit: int, filters: Filters | None) -> list[dict[str, Any]]:
        """Newest articles, taken round-robin across categories for variety."""
        buckets = [self.corpus.latest(Filters(categories=(c,)) if not filters else
                                      Filters(**{**filters.__dict__, "categories": (c,)}), limit)
                   for c in (filters.categories if filters and filters.categories else self.corpus.categories())]
        out: list[dict[str, Any]] = []
        for round_ in range(limit):
            for bucket in buckets:
                if round_ < len(bucket) and len(out) < limit:
                    out.append(bucket[round_])
        return out
