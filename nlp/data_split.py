"""The train / validation / test split shared by every classifier.

All classifiers use a stratified 70/15/15 split with a fixed seed, so the
TF-IDF and PhoBERT topic classifiers are scored on the same test articles and
the training scripts and ``evaluate_all_models.py`` report the same numbers.

- train (70%): fits the model;
- validation (15%): picks hyperparameters (smoothing, regularization, best epoch);
- test (15%): scored once, after the choices are made.
"""

from __future__ import annotations

from typing import Sequence

TRAIN_SHARE = 0.70
VALIDATION_SHARE = 0.15
TEST_SHARE = 0.15
RANDOM_STATE = 42


def split_indices(
    labels: Sequence[str],
    *,
    random_state: int = RANDOM_STATE,
) -> tuple[list[int], list[int], list[int]]:
    """Stratified (train, validation, test) indices for ``labels`` in a 70/15/15 ratio."""
    from sklearn.model_selection import train_test_split

    labels = list(labels)
    indices = list(range(len(labels)))
    train_val, test = train_test_split(
        indices,
        test_size=TEST_SHARE,
        random_state=random_state,
        stratify=labels,
    )
    train, validation = train_test_split(
        train_val,
        test_size=VALIDATION_SHARE / (TRAIN_SHARE + VALIDATION_SHARE),
        random_state=random_state,
        stratify=[labels[i] for i in train_val],
    )
    return train, validation, test


def split_summary(train: Sequence[int], validation: Sequence[int], test: Sequence[int]) -> str:
    """One line with the size and share of each part, for training logs."""
    total = len(train) + len(validation) + len(test)
    parts = (("train", train), ("validation", validation), ("test", test))
    return " | ".join(f"{name} {len(part)} ({len(part) / max(total, 1):.0%})" for name, part in parts)
