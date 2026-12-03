"""
Baseline model: TF-IDF (1-2 n-grams, 20,000 features) + multinomial
L2-regularized Logistic Regression.

Fits TfidfVectorizer strictly on the training split to prevent data leakage,
tunes regularization strength C on the validation split, and evaluates on test.
"""

import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def _top_class_features(
    coef: np.ndarray,
    feature_names: np.ndarray,
    class_names: List[str],
    k: int = 8,
) -> Dict[str, List[Tuple[str, float]]]:
    """Highest-weight n-grams for each genre."""
    tops = {}
    for class_idx, name in enumerate(class_names):
        order = np.argsort(coef[class_idx])[-k:][::-1]
        tops[name] = list(zip(feature_names[order], coef[class_idx, order]))
    return tops


def train_and_evaluate_baseline(
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    class_names: List[str],
    max_features: int = 20000,
    c_values: Tuple[float, ...] = (0.01, 0.1, 1.0, 5.0, 10.0),
    seed: int = 42,
) -> Dict:
    """Fit 20k-feature TF-IDF + multinomial logistic regression and predict on test."""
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
        clf = LogisticRegression(
            C=c,
            max_iter=1000,
            solver="saga",
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_train, train_labels)
        val_acc = accuracy_score(val_labels, clf.predict(X_val))
        val_history.append((c, val_acc))
        print(f"  [Baseline] C={c:<5} | Val Accuracy: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c
            best_model = clf

    train_time = time.perf_counter() - t0
    test_probs = best_model.predict_proba(X_test)
    test_preds = best_model.predict(X_test)

    feature_names = np.array(vectorizer.get_feature_names_out())
    # coef_ rows follow clf.classes_, which are the integer label ids.
    class_index = {label: row for row, label in enumerate(best_model.classes_)}
    ordered_coef = np.vstack([best_model.coef_[class_index[i]] for i in range(len(class_names))])

    return {
        "model": best_model,
        "vectorizer": vectorizer,
        "best_c": best_c,
        "best_val_acc": best_val_acc,
        "val_history": val_history,
        "train_time_sec": train_time,
        "test_probs": test_probs,
        "test_preds": test_preds,
        "top_features": _top_class_features(ordered_coef, feature_names, class_names),
    }
