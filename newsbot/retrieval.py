"""Hybrid passage retrieval: BM25 + dense (FAISS), fused with RRF, re-ranked by a cross-encoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from newsbot.config import Settings, get_settings
from newsbot.corpus import Corpus, Filters
from newsbot.index import IndexFiles
from newsbot.text import bm25_tokens

SYSTEMS = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    passage: int
    article_pos: int
    article_id: str
    chunk_id: int
    text: str
    score: float
    parts: dict[str, float] = field(default_factory=dict)


def top_k(scores: np.ndarray, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
    """Indices of the ``k`` highest finite scores (only where ``allowed``), best first."""
    scores = np.asarray(scores, dtype=np.float32).copy()
    if allowed is not None:
        scores[~allowed] = -np.inf
    k = min(k, int(np.isfinite(scores).sum()))
    if k <= 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score = sum over rankings of 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(self, corpus: Corpus, index: IndexFiles, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.corpus = corpus
        self.index = index

    # --- components ----------------------------------------------------------------

    def _allowed(self, filters: Filters | None) -> np.ndarray | None:
        if not filters or filters.is_empty():
            return None
        article_mask = self.corpus.mask(filters).to_numpy()
        return article_mask[self.index.article_pos]

    def bm25(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        cfg = self.settings.bm25
        scores = self.index.bm25.scores(bm25_tokens(query, tokenizer=cfg.tokenizer, bigrams=cfg.bigrams))
        return [(i, s) for i, s in top_k(scores, k, allowed) if s > 0]

    def dense(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        from newsbot.models import get_embedder

        q = get_embedder().encode_queries([query])
        if allowed is None:
            scores, ids = self.index.faiss.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        subset = np.flatnonzero(allowed)
        if subset.size == 0:
            return []
        sub_scores = np.asarray(self.index.vectors[subset]) @ q[0]
        return [(int(subset[i]), s) for i, s in top_k(sub_scores, k)]

    def rerank(self, query: str, candidates: list[int]) -> list[tuple[int, float]]:
        from newsbot.models import get_reranker

        texts = [self._rerank_text(p) for p in candidates]
        scores = get_reranker().score(query, texts)
        order = np.argsort(-scores, kind="stable")
        return [(candidates[i], float(scores[i])) for i in order]

    def _rerank_text(self, passage: int) -> str:
        row = self.index.passages.iloc[passage]
        title = self.corpus.df.at[int(row["article_pos"]), "title"]
        return f"{title}\n{row['text']}"

    # --- search -------------------------------------------------------------------

    def search(self, query: str, *, filters: Filters | None = None, k: int | None = None,
               system: str | None = None, per_article: int | None = None) -> list[Hit]:
        cfg = self.settings.retrieval
        k = k or cfg.final_k
        per_article = cfg.max_chunks_per_article if per_article is None else per_article
        if system is None:
            system = {"rrf": "hybrid_rerank" if cfg.rerank else "hybrid", "dense": "dense", "bm25": "bm25"}[cfg.fusion]
        if system not in SYSTEMS:
            raise ValueError(f"Unknown retrieval system {system!r}; choose from {SYSTEMS}")
        if not query.strip():
            return []
        allowed = self._allowed(filters)
        parts: dict[int, dict[str, float]] = {}

        def note(name: str, ranked: list[tuple[int, float]]) -> list[int]:
            for p, s in ranked:
                parts.setdefault(p, {})[name] = s
            return [p for p, _ in ranked]

        if system == "bm25":
            ranked = self.bm25(query, max(cfg.bm25_k, k * 4), allowed)
            note("bm25", ranked)
        elif system == "dense":
            ranked = self.dense(query, max(cfg.dense_k, k * 4), allowed)
            note("dense", ranked)
        else:
            lexical = note("bm25", self.bm25(query, cfg.bm25_k, allowed))
            semantic = note("dense", self.dense(query, cfg.dense_k, allowed))
            ranked = rrf([lexical, semantic], cfg.rrf_k)
            for p, s in ranked:
                parts[p]["rrf"] = s
            if system == "hybrid_rerank" and ranked:
                ranked = self.rerank(query, [p for p, _ in ranked[: cfg.rerank_k]])
                for p, s in ranked:
                    parts[p]["rerank"] = s

        hits: list[Hit] = []
        per: dict[int, int] = {}
        for p, score in ranked:
            row = self.index.passages.iloc[p]
            apos = int(row["article_pos"])
            if per.get(apos, 0) >= per_article:
                continue
            per[apos] = per.get(apos, 0) + 1
            hits.append(Hit(p, apos, str(row["article_id"]), int(row["chunk_id"]), str(row["text"]),
                            float(score), parts.get(p, {})))
            if len(hits) >= k:
                break
        return hits

    def search_articles(self, query: str, *, filters: Filters | None = None, limit: int = 10,
                        system: str | None = None) -> list[dict[str, Any]]:
        """Articles ranked by their best passage, each with its matching passages."""
        hits = self.search(query, filters=filters, k=limit * 3, system=system, per_article=3)
        articles: dict[int, dict[str, Any]] = {}
        for hit in hits:
            if hit.article_pos not in articles:
                if len(articles) >= limit:
                    continue
                card = self.corpus.card(hit.article_pos)
                card["score"] = hit.score
                card["passages"] = []
                articles[hit.article_pos] = card
            articles[hit.article_pos]["passages"].append(hit.text)
        return list(articles.values())

    def passages_of(self, article_pos: int) -> list[str]:
        rows = self.index.passages[self.index.article_pos == article_pos]
        return rows.sort_values("chunk_id")["text"].tolist()

    def best_passages(self, article_pos: int, query: str, n: int = 3) -> list[str]:
        """The passages of one article most relevant to ``query``, in article order."""
        from newsbot.models import get_embedder

        rows = self.index.passages[self.index.article_pos == article_pos].sort_values("chunk_id")
        if len(rows) <= n:
            return rows["text"].tolist()
        q = get_embedder().encode_queries([query])[0]
        sims = np.asarray(self.index.vectors[rows.index.to_numpy()]) @ q
        keep = sorted(np.argsort(-sims)[:n])
        return rows["text"].iloc[keep].tolist()
