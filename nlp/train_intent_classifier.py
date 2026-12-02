"""Training pipeline for the TF-IDF + MultinomialNB intent classifier.

The data is split 70/15/15 (``nlp.data_split``): the smoothing ``alpha`` is
chosen by macro-F1 on the validation part, the test part is scored once with
that ``alpha``, and the saved model is then refit on all samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import INTENT_DATASET_PATH, INTENT_MODEL_PATH
from nlp.data_split import RANDOM_STATE, split_indices, split_summary

#: Smoothing values tried on the validation part.
ALPHA_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
#: Fewest samples per intent that still leaves one in each of train/validation/test.
MIN_SAMPLES_PER_INTENT = 7


def load_dataset(data_path: Path = INTENT_DATASET_PATH):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {data_path}")

    df = pd.read_csv(data_path, encoding="utf-8")
    required_columns = {"text", "intent"}
    if not required_columns.issubset(df.columns):
        raise ValueError("CSV phải có hai cột: text và intent.")

    df = df.dropna(subset=["text", "intent"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["intent"] = df["intent"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["intent"] != "")]
    df = df.drop_duplicates(subset=["text", "intent"])

    if df["intent"].nunique() < 2:
        raise ValueError("Cần ít nhất hai nhãn ý định để huấn luyện.")

    counts = df["intent"].value_counts()
    if counts.min() < MIN_SAMPLES_PER_INTENT:
        raise ValueError(
            f"Mỗi nhãn cần ít nhất {MIN_SAMPLES_PER_INTENT} mẫu để chia train/validation/test."
        )

    return df.reset_index(drop=True)


def create_model(alpha: float = 0.3):
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "naive_bayes",
                MultinomialNB(alpha=alpha),
            ),
        ]
    )


def choose_alpha(X_train, y_train, X_val, y_val, grid=ALPHA_GRID) -> float:
    """The smoothing value with the best validation macro-F1 (the smaller one on ties)."""
    best_alpha, best_f1 = grid[0], -1.0
    print("\nChọn alpha trên tập validation (macro-F1):")
    for alpha in grid:
        model = create_model(alpha=alpha).fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)
        print(f"  alpha={alpha:<5} macro-F1={score:.4f}")
        if score > best_f1:
            best_alpha, best_f1 = alpha, score
    print(f"=> alpha = {best_alpha}")
    return best_alpha


def train_intent_classifier(
    data_path: Path = INTENT_DATASET_PATH,
    model_path: Path = INTENT_MODEL_PATH,
    *,
    random_state: int = RANDOM_STATE,
    alpha: float | None = None,
) -> Path:
    """Pick ``alpha`` on validation (unless given), score on test, refit on all data and save."""
    df = load_dataset(data_path=data_path)

    print("Số mẫu:", len(df))
    print("\nSố mẫu mỗi ý định:")
    print(df["intent"].value_counts().sort_index())

    X = df["text"]
    y = df["intent"]
    train_idx, val_idx, test_idx = split_indices(y.tolist(), random_state=random_state)
    print("\nChia dữ liệu:", split_summary(train_idx, val_idx, test_idx))
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    if alpha is None:
        alpha = choose_alpha(X_train, y_train, X_val, y_val)

    evaluation_model = create_model(alpha=alpha)
    evaluation_model.fit(X_train, y_train)
    y_pred = evaluation_model.predict(X_test)

    print("\n" + "=" * 60)
    print("KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM THỬ")
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=sorted(y.unique()),
            zero_division=0,
        )
    )

    print("\nMột số dự đoán trên tập kiểm thử:")
    for text, actual, predicted in zip(X_test.tolist()[:10], y_test.tolist()[:10], y_pred[:10]):
        status = "ĐÚNG" if actual == predicted else "SAI"
        print(f"\nCâu: {text}")
        print(f"Nhãn thật: {actual}")
        print(f"Dự đoán:   {predicted} [{status}]")

    final_model = create_model(alpha=alpha)
    final_model.fit(X, y)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    print("\n" + "=" * 60)
    print("ĐÃ LƯU MÔ HÌNH")
    print(model_path)
    print("=" * 60)
    return model_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại ý định (TF-IDF + Naive Bayes).")
    parser.add_argument("--data", type=Path, default=INTENT_DATASET_PATH, help="Đường dẫn file CSV huấn luyện.")
    parser.add_argument("--output", type=Path, default=INTENT_MODEL_PATH, help="Đường dẫn file .joblib đầu ra.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help=f"Random seed chia dữ liệu (mặc định: {RANDOM_STATE}).")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Tham số smoothing alpha của MultinomialNB (mặc định: chọn trên tập validation).",
    )
    args = parser.parse_args(argv)
    train_intent_classifier(
        data_path=args.data,
        model_path=args.output,
        random_state=args.seed,
        alpha=args.alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
