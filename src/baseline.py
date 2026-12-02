"""
Baseline model: TF-IDF (1-2 n-grams) + L2-regularized Logistic Regression.
Fits TfidfVectorizer strictly on the training split to prevent data leakage,
tunes regularization strength C on the validation split, and evaluates on test.
"""

import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_and_evaluate_baseline(
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    max_features: int = 20000,
    c_values: Tuple[float, ...] = (0.01, 0.1, 1.0, 5.0, 10.0),
    seed: int = 42,
) -> Dict:
    """Fit TF-IDF + Logistic Regression, tune C on validation, and predict on test."""
    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)

    best_c = c_values[0]
    best_val_acc = -1.0
    best_model = None
    val_history = []

    for c in c_values:
        clf = LogisticRegression(C=c, max_iter=1000, random_state=seed)
        clf.fit(X_train, train_labels)
        val_acc = accuracy_score(val_labels, clf.predict(X_val))
        val_history.append((c, val_acc))
        print(f"  [Baseline] C={c:<5} | Val Accuracy: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c
            best_model = clf

    train_time = time.perf_counter() - t0
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    # Extract top positive and negative features for interpretability
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = best_model.coef_[0]
    top_pos_idx = np.argsort(coefs)[-10:][::-1]
    top_neg_idx = np.argsort(coefs)[:10]

    return {
        "model": best_model,
        "vectorizer": vectorizer,
        "best_c": best_c,
        "best_val_acc": best_val_acc,
        "val_history": val_history,
        "train_time_sec": train_time,
        "test_probs": test_probs,
        "test_preds": test_preds,
        "top_pos_features": list(zip(feature_names[top_pos_idx], coefs[top_pos_idx])),
        "top_neg_features": list(zip(feature_names[top_neg_idx], coefs[top_neg_idx])),
    }
