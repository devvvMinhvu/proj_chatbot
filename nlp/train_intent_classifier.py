"""Training pipeline for the TF-IDF + MultinomialNB intent classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import INTENT_DATASET_PATH, INTENT_MODEL_PATH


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
    if counts.min() < 2:
        raise ValueError("Mỗi nhãn cần ít nhất hai mẫu để chia dữ liệu.")

    return df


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


def train_intent_classifier(
    data_path: Path = INTENT_DATASET_PATH,
    model_path: Path = INTENT_MODEL_PATH,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    alpha: float = 0.3,
) -> Path:
    df = load_dataset(data_path=data_path)

    print("Số mẫu:", len(df))
    print("\nSố mẫu mỗi ý định:")
    print(df["intent"].value_counts().sort_index())

    X = df["text"]
    y = df["intent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    evaluation_model = create_model(alpha=alpha)
    evaluation_model.fit(X_train, y_train)
    y_pred = evaluation_model.predict(X_test)

    print("\n" + "=" * 60)
    print("KẾT QUẢ ĐÁNH GIÁ")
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
    parser.add_argument("--test-size", type=float, default=0.2, help="Tỷ lệ tập kiểm thử (mặc định: 0.2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed chia dữ liệu (mặc định: 42).")
    parser.add_argument("--alpha", type=float, default=0.3, help="Tham số smoothing alpha của MultinomialNB.")
    args = parser.parse_args(argv)
    train_intent_classifier(
        data_path=args.data,
        model_path=args.output,
        test_size=args.test_size,
        random_state=args.seed,
        alpha=args.alpha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
