"""Okapi BM25 over a sparse document-term weight matrix (no external search engine)."""

from __future__ import annotations

from collections import Counter
import json

from pathlib import Path

import numpy as np
from scipy import sparse


class BM25Index:
    def __init__(self, vocab: dict[str, int], weights: sparse.csc_matrix) -> None:
        self.vocab = vocab
        self.weights = weights  # documents x terms, precomputed BM25 term weights

    @classmethod
    def build(cls, documents: list[list[str]], *, k1: float = 1.2, b: float = 0.75) -> "BM25Index":
        vocab: dict[str, int] = {}
        rows, cols, tfs = [], [], []
        lengths = np.zeros(len(documents), dtype=np.float32)
        for doc_id, tokens in enumerate(documents):
            lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                rows.append(doc_id)
                cols.append(vocab.setdefault(term, len(vocab)))
                tfs.append(tf)
        n_docs = len(documents)
        rows_a = np.asarray(rows, dtype=np.int32)
        cols_a = np.asarray(cols, dtype=np.int32)
        tf_a = np.asarray(tfs, dtype=np.float32)
        df = np.bincount(cols_a, minlength=len(vocab)).astype(np.float32)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        avg_len = float(lengths.mean()) if n_docs else 0.0
        norm = k1 * (1 - b + b * lengths[rows_a] / max(avg_len, 1e-9))
        values = idf[cols_a] * tf_a * (k1 + 1) / (tf_a + norm)
        matrix = sparse.csc_matrix((values, (rows_a, cols_a)), shape=(n_docs, len(vocab)), dtype=np.float32)
        return cls(vocab, matrix)

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        term_ids = [self.vocab[t] for t in set(query_tokens) if t in self.vocab]
        if not term_ids:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, term_ids].sum(axis=1)).ravel()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25_weights.npz", self.weights)
        (directory / "bm25_vocab.json").write_text(json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        weights = sparse.load_npz(directory / "bm25_weights.npz").tocsc()
        vocab = json.loads((directory / "bm25_vocab.json").read_text(encoding="utf-8"))
        return cls(vocab, weights)


