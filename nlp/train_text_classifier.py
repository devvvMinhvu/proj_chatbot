"""Training pipeline for the news article category classifier.

The data is split 70/15/15 (``nlp.data_split``, the same split as
``nlp.train_phobert_classifier``): the regularization strength ``C`` is chosen
by macro-F1 on the validation part, the test part is scored once with that
``C``, and the saved model is then refit on all articles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from config import NEWS_JSONL_PATH, TEXT_CLASSIFIER_MODEL_PATH
from nlp.data_split import RANDOM_STATE, split_indices, split_summary
from nlp.text_classifier import format_article_text

#: Regularization strengths tried on the validation part (larger = weaker).
C_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def load_dataset(data_path: Path = NEWS_JSONL_PATH) -> tuple[list[str], list[str]]:
    """Read labeled article records from JSONL for topic classification."""
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {data_path}")

    texts: list[str] = []
    labels: list[str] = []

    with data_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi JSON tại dòng {line_number}: {exc}") from exc

            category = (item.get("category") or "").strip()
            title = (item.get("title") or "").strip()
            sapo = (item.get("sapo") or "").strip()
            body = (item.get("body") or "").strip()

            if not category or not (title or sapo or body):
                continue

            texts.append(format_article_text(title=title, sapo=sapo, body=body))
            labels.append(category)

    if not texts:
        raise RuntimeError("Không có dữ liệu hợp lệ để huấn luyện.")

    return texts, labels


def create_classifier(random_state: int = RANDOM_STATE, C: float = 1.0) -> Pipeline:
    """Combine word and character TF-IDF n-grams with Logistic Regression."""
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
    )
    features = FeatureUnion(
        [
            ("word_tfidf", word_vectorizer),
            ("char_tfidf", char_vectorizer),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def choose_c(features, X_train, y_train, X_val, y_val, random_state: int = RANDOM_STATE, grid=C_GRID) -> float:
    """The ``C`` with the best validation macro-F1 (the smaller one on ties).

    ``features`` is the TF-IDF union already fitted on the training part, so the
    vectorizers are fitted once instead of once per candidate.
    """
    train_matrix = features.transform(X_train)
    val_matrix = features.transform(X_val)
    template = create_classifier(random_state=random_state).named_steps["classifier"]
    best_c, best_f1 = grid[0], -1.0
    print("\nChọn C trên tập validation (macro-F1):")
    for c in grid:
        classifier = clone(template).set_params(C=c).fit(train_matrix, y_train)
        score = f1_score(y_val, classifier.predict(val_matrix), average="macro", zero_division=0)
        print(f"  C={c:<4} macro-F1={score:.4f}", flush=True)
        if score > best_f1:
            best_c, best_f1 = c, score
    print(f"=> C = {best_c}")
    return best_c


def train_classifier(
    data_path: Path = NEWS_JSONL_PATH,
    model_path: Path = TEXT_CLASSIFIER_MODEL_PATH,
    random_state: int = RANDOM_STATE,
    C: float | None = None,
) -> None:
    """Pick ``C`` on validation (unless given), score on test, refit on all data and persist."""
    texts, labels = load_dataset(data_path=data_path)

    print("========== DỮ LIỆU PHÂN LOẠI ==========")
    print("Tổng số bài:", len(texts))

    categories = sorted(set(labels))
    print("Các nhãn:", categories)
    for category in categories:
        print(f"{category}: {sum(label == category for label in labels)} bài")

    train_idx, val_idx, test_idx = split_indices(labels, random_state=random_state)
    X_train, y_train = [texts[i] for i in train_idx], [labels[i] for i in train_idx]
    X_val, y_val = [texts[i] for i in val_idx], [labels[i] for i in val_idx]
    X_test, y_test = [texts[i] for i in test_idx], [labels[i] for i in test_idx]

    print("\n========== HUẤN LUYỆN ==========")
    print("Chia dữ liệu:", split_summary(train_idx, val_idx, test_idx))

    model = create_classifier(random_state=random_state)
    if C is None:
        print("Đang tạo đặc trưng TF-IDF từ tập train...", flush=True)
        features = clone(model.named_steps["features"]).fit(X_train)
        C = choose_c(features, X_train, y_train, X_val, y_val, random_state=random_state)
    model.set_params(classifier__C=C)
    print("Đang huấn luyện Logistic Regression...", flush=True)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\n========== KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ ==========")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=categories,
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print("Thứ tự nhãn:", categories)
    print(confusion_matrix(y_test, predictions, labels=categories))

    print("\nĐang huấn luyện lại trên toàn bộ dữ liệu...", flush=True)
    model.fit(texts, labels)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    print("\n========== HOÀN THÀNH ==========")
    print("Đã lưu mô hình:", model_path)
    print("Mô hình dùng để dự đoán:", categories)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện bộ phân loại chủ đề bài báo (TF-IDF + Logistic Regression).")
    parser.add_argument("--data", type=Path, default=NEWS_JSONL_PATH, help="Đường dẫn file JSONL bài báo.")
    parser.add_argument("--output", type=Path, default=TEXT_CLASSIFIER_MODEL_PATH, help="Đường dẫn file .joblib đầu ra.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help=f"Random seed (mặc định: {RANDOM_STATE}).")
    parser.add_argument(
        "--C",
        type=float,
        default=None,
        help="Độ mạnh regularization C của Logistic Regression (mặc định: chọn trên tập validation).",
    )
    args = parser.parse_args(argv)
    train_classifier(
        data_path=args.data,
        model_path=args.output,
        random_state=args.seed,
        C=args.C,
    )


if __name__ == "__main__":
    main()
