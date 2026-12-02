"""Topic classification: logistic regression on the article embeddings of the index.

Trained on the shared 70/15/15 split (``newsbot.data_split``): C is chosen on
validation by macro-F1, the test part is scored once, then the model is refit
on train + validation and saved to ``paths.models_dir``.

    python -m newsbot.cli train-classifier
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from newsbot.config import Settings, get_settings
from newsbot.data_split import split_indices, split_summary

MODEL_FILE = "topic_classifier.joblib"


def _model_path(settings: Settings) -> Path:
    return settings.paths.models / MODEL_FILE


def train(corpus, index, settings: Settings | None = None) -> dict[str, Any]:
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    settings = settings or get_settings()
    labels = corpus.df["category"].tolist()
    keep = [i for i, label in enumerate(labels) if label]
    X = index.article_vectors[keep]
    y = np.asarray([labels[i] for i in keep])
    train_idx, val_idx, test_idx = split_indices(y.tolist())
    print("Split:", split_summary(train_idx, val_idx, test_idx))

    def fit(c: float, rows: list[int]):
        model = LogisticRegression(C=c, max_iter=settings.classifier.max_iter)
        return model.fit(X[rows], y[rows])

    best_c, best_f1 = None, -1.0
    for c in settings.classifier.c_grid:
        score = f1_score(y[val_idx], fit(c, train_idx).predict(X[val_idx]), average="macro")
        print(f"  C={c:<6} validation macro-F1={score:.4f}")
        if score > best_f1:
            best_c, best_f1 = c, score
    model = fit(best_c, train_idx)
    pred = model.predict(X[test_idx])
    classes = sorted(set(y))
    metrics = {
        "method": settings.classifier.method,
        "embedding_model": settings.embedding.model,
        "C": best_c,
        "validation_macro_f1": best_f1,
        "test": {
            "samples": len(test_idx),
            "accuracy": float(accuracy_score(y[test_idx], pred)),
            "macro_f1": float(f1_score(y[test_idx], pred, average="macro")),
            "report": classification_report(y[test_idx], pred, labels=classes, output_dict=True, zero_division=0),
            "confusion_matrix": {"labels": classes, "matrix": confusion_matrix(y[test_idx], pred, labels=classes).tolist()},
        },
    }
    final = fit(best_c, sorted(train_idx + val_idx))
    path = _model_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "embedding_model": settings.embedding.model}, path)
    path.with_suffix(".metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test accuracy {metrics['test']['accuracy']:.4f} | macro-F1 {metrics['test']['macro_f1']:.4f} -> {path}")
    _load.cache_clear()
    return metrics


@lru_cache(maxsize=1)
def _load():
    import joblib

    settings = get_settings()
    path = _model_path(settings)
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if bundle.get("embedding_model") != settings.embedding.model:
        return None  # trained on other vectors
    return bundle["model"]


def _result(model, vector: np.ndarray) -> dict[str, Any]:
    probs = model.predict_proba(vector.reshape(1, -1))[0]
    best = int(np.argmax(probs))
    label = str(model.classes_[best])
    return {
        "category": label,
        "category_label": get_settings().data.category_label(label),
        "confidence": float(probs[best]),
        "probabilities": {str(c): float(p) for c, p in zip(model.classes_, probs)},
        "method": "embedding_logreg",
    }


def predict_vector(vector: np.ndarray) -> dict[str, Any] | None:
    model = _load()
    return _result(model, vector) if model is not None else None


def predict_text(text: str, categories: list[str]) -> dict[str, Any]:
    """Category of free text; uses the trained model, otherwise the LLM (zero-shot)."""
    model = _load()
    if model is not None:
        from newsbot.models import get_embedder

        return _result(model, get_embedder().encode_passages([text])[0])
    return zero_shot(text, categories)


def zero_shot(text: str, categories: list[str]) -> dict[str, Any]:
    from typing import Literal

    from pydantic import create_model

    from newsbot.llm import get_llm

    data = get_settings().data
    if not categories:
        raise ValueError("No categories known")
    schema = create_model("Topic", category=(Literal[tuple(categories)], ...))
    options = "\n".join(f"- {c}: {data.category_label(c)}" for c in categories)
    reply = get_llm().structured(
        [{"role": "system", "content": f"Phân loại văn bản tin tức vào đúng một chuyên mục:\n{options}"},
         {"role": "user", "content": text[:4000]}],
        schema,
        temperature=0.0,
    )
    return {"category": reply.category, "category_label": data.category_label(reply.category),
            "confidence": None, "probabilities": {}, "method": "llm_zero_shot"}
