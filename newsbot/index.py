"""Build and load the search index: passages, BM25, dense vectors (FAISS), article vectors.

    python -m newsbot.cli build-index
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from newsbot.bm25 import BM25Index
from newsbot.config import Settings, get_settings
from newsbot.corpus import Corpus
from newsbot.text import bm25_tokens, chunk_text

MANIFEST = "manifest.json"


def index_signature(settings: Settings, corpus: Corpus) -> dict[str, Any]:
    """Everything that changes the index; a mismatch means it must be rebuilt."""
    ids = corpus.df["id"].tolist()
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]
    return {
        "articles": len(ids),
        "article_ids_sha": digest,
        "embedding_model": settings.embedding.model,
        "passage_prefix": settings.embedding.passage_prefix,
        "max_length": settings.embedding.max_length,
        "chunking": settings.chunking.model_dump(),
        "bm25": settings.bm25.model_dump(),
        "strip_sapo_from_body": settings.data.strip_sapo_from_body,
    }


def make_passages(corpus: Corpus, settings: Settings) -> pd.DataFrame:
    cfg = settings.chunking
    rows = []
    for pos, row in corpus.df.iterrows():
        header = cfg.header.format(title=row["title"], sapo=row["sapo"]).strip()
        body = row["body"] or row["sapo"]
        for chunk in chunk_text(body, max_words=cfg.max_words, overlap_sentences=cfg.overlap_sentences,
                                min_words=cfg.min_words):
            rows.append({
                "article_pos": int(pos),
                "article_id": row["id"],
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "indexed_text": f"{header}\n{chunk.text}" if header else chunk.text,
            })
    return pd.DataFrame(rows)


def build_index(settings: Settings | None = None, corpus: Corpus | None = None, *, force: bool = False) -> Path:
    import faiss

    from newsbot.models import get_embedder

    settings = settings or get_settings()
    corpus = corpus or Corpus.load(settings=settings)
    out = settings.paths.index
    signature = index_signature(settings, corpus)
    manifest_path = out / MANIFEST
    if not force and manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")).get("signature") == signature:
            print(f"Index is up to date: {out}")
            return out
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    passages = make_passages(corpus, settings)
    print(f"{len(corpus)} articles -> {len(passages)} passages")

    tokens = [bm25_tokens(t, tokenizer=settings.bm25.tokenizer, bigrams=settings.bm25.bigrams)
              for t in passages["indexed_text"]]
    BM25Index.build(tokens, k1=settings.bm25.k1, b=settings.bm25.b).save(out)
    print(f"BM25 ready ({time.perf_counter() - started:.0f}s)")

    embedder = get_embedder()
    vectors = embedder.encode_passages(passages["indexed_text"].tolist(), show_progress=True)
    np.save(out / "passage_vectors.npy", vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(out / "passages.faiss"))

    # Article vector: normalised mean of its passage vectors.
    article_vectors = np.zeros((len(corpus), vectors.shape[1]), dtype=np.float32)
    np.add.at(article_vectors, passages["article_pos"].to_numpy(), vectors)
    norms = np.linalg.norm(article_vectors, axis=1, keepdims=True)
    article_vectors = np.divide(article_vectors, norms, out=np.zeros_like(article_vectors), where=norms > 0)
    np.save(out / "article_vectors.npy", article_vectors)

    passages.drop(columns=["indexed_text"]).to_parquet(out / "passages.parquet", index=False)
    manifest = {
        "signature": signature,
        "passages": len(passages),
        "dim": int(vectors.shape[1]),
        "built_seconds": round(time.perf_counter() - started, 1),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Index written to {out} in {manifest['built_seconds']}s")
    return out


class IndexFiles:
    """The built index in memory."""

    def __init__(self, directory: Path, settings: Settings, corpus: Corpus) -> None:
        import faiss

        manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        expected = index_signature(settings, corpus)
        if manifest.get("signature") != expected:
            changed = sorted(k for k in expected if manifest.get("signature", {}).get(k) != expected[k])
            raise RuntimeError(
                f"The index in {directory} was built with different settings or data ({', '.join(changed)}). "
                "Run: python -m newsbot.cli build-index"
            )
        self.manifest = manifest
        self.passages = pd.read_parquet(directory / "passages.parquet")
        self.bm25 = BM25Index.load(directory)
        self.vectors = np.load(directory / "passage_vectors.npy", mmap_mode="r")
        self.faiss = faiss.read_index(str(directory / "passages.faiss"))
        self.article_vectors = np.load(directory / "article_vectors.npy")
        self.article_pos = self.passages["article_pos"].to_numpy()

    @classmethod
    def load(cls, settings: Settings | None = None, corpus: Corpus | None = None) -> "IndexFiles":
        settings = settings or get_settings()
        corpus = corpus or Corpus.load(settings=settings)
        directory = settings.paths.index
        if not (directory / MANIFEST).exists():
            raise FileNotFoundError(f"No index in {directory}. Run: python -m newsbot.cli build-index")
        return cls(directory, settings, corpus)
