"""Lazily loaded neural models (embedder, reranker), named only in the settings."""

from __future__ import annotations

from functools import lru_cache
import gc

import numpy as np

from newsbot.config import get_settings


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _dtype_kwargs(name: str) -> dict:
    """``{"dtype": ...}`` for transformers >= 4.56 (``torch_dtype`` before)."""
    import torch
    import transformers

    dtype = torch.float32 if device() == "cpu" else {
        "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


class Embedder:
    """Sentence-transformers encoder with configurable query/passage prefixes."""

    def __init__(self, model_name: str, *, max_length: int, batch_size: int, query_prefix: str = "",
                 passage_prefix: str = "", dtype: str = "float16", trust_remote_code: bool = False) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.model = SentenceTransformer(
            model_name,
            device=device(),
            trust_remote_code=trust_remote_code,
            model_kwargs=_dtype_kwargs(dtype),
        )
        self.model.max_seq_length = max_length

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], prefix: str, show_progress: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix, False)

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        return self._encode(texts, self.passage_prefix, show_progress)


class Reranker:
    def __init__(self, model_name: str, *, max_length: int, batch_size: int, dtype: str = "float16") -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(
            model_name, max_length=max_length, device=device(), model_kwargs=_dtype_kwargs(dtype)
        )

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        scores = self.model.predict(
            [(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False
        )
        return np.asarray(scores, dtype=np.float32)


@lru_cache(maxsize=2)
def get_embedder(model_name: str = "") -> Embedder:
    cfg = get_settings().embedding
    return Embedder(
        model_name or cfg.model,
        max_length=cfg.max_length,
        batch_size=cfg.batch_size,
        query_prefix=cfg.query_prefix,
        passage_prefix=cfg.passage_prefix,
        dtype=cfg.dtype,
        trust_remote_code=cfg.trust_remote_code,
    )


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    cfg = get_settings().reranker
    return Reranker(cfg.model, max_length=cfg.max_length, batch_size=cfg.batch_size, dtype=cfg.dtype)


def release_gpu() -> None:
    """Drop cached models so another large model (e.g. the eval-set generator) fits."""
    get_embedder.cache_clear()
    get_reranker.cache_clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
