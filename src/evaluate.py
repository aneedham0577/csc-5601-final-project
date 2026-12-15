"""
Evaluation, visualization, and qualitative error analysis utilities
for multi-class genre classification.
"""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: List[int],
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """Compute multi-class metrics. Probabilities are class-aligned."""
    labels = list(range(len(class_names)))
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (macro)": precision_score(
            y_true, y_pred, average="macro", zero_division=0, labels=labels
        ),
        "Recall (macro)": recall_score(
            y_true, y_pred, average="macro", zero_division=0, labels=labels
        ),
        "F1 (macro)": f1_score(
            y_true, y_pred, average="macro", zero_division=0, labels=labels
        ),
        "F1 (weighted)": f1_score(
            y_true, y_pred, average="weighted", zero_division=0, labels=labels
        ),
        "ROC-AUC (OvR macro)": roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="macro",
            labels=labels,
        ),
    }


def save_transformer_results(
    y_test: List[int],
    transformer_res: Dict,
    class_names: List[str],
    results_dir: str = "./results",
) -> pd.DataFrame:
    """Compute test metrics and plots for a transformer-only run."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))

    trans_metrics = compute_metrics(
        y_test, transformer_res["test_preds"], transformer_res["test_probs"], class_names
    )
    df = pd.DataFrame(
        [
            {
                "Model": f"Transformer Encoder (L={transformer_res['max_len']})",
                **trans_metrics,
                "Train Time (s)": transformer_res["train_time_sec"],
                "Best Val Acc": transformer_res["best_val_acc"],
                "Epochs": transformer_res.get("epochs"),
            }
        ]
    )
    df.to_csv(out_dir / "metrics_summary.csv", index=False)

    per_class = pd.DataFrame(
        {
            "genre": class_names,
            "transformer_f1": f1_score(
                y_test,
                transformer_res["test_preds"],
                average=None,
                labels=labels,
                zero_division=0,
            ),
        }
    )
    per_class.to_csv(out_dir / "per_class_f1.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 9))
    cm = confusion_matrix(
        y_test, transformer_res["test_preds"], labels=labels, normalize="true"
    )
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_title("Transformer Encoder\nNormalized Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(class_names))
    ax.bar(x, per_class["transformer_f1"], label="Transformer Encoder")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title("Per-genre F1 (Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "per_class_f1.png", dpi=200)
    plt.close(fig)

    return df


def save_comparison_results(
    y_test: List[int],
    baseline_res: Dict,
    transformer_res: Dict,
    class_names: List[str],
    results_dir: str = "./results",
) -> pd.DataFrame:
    """Compute test metrics, save summary CSV, and generate comparison plots."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))

    base_metrics = compute_metrics(
        y_test, baseline_res["test_preds"], baseline_res["test_probs"], class_names
    )
    trans_metrics = compute_metrics(
        y_test, transformer_res["test_preds"], transformer_res["test_probs"], class_names
    )

    df = pd.DataFrame(
        [
            {
                "Model": f"TF-IDF + LogReg (C={baseline_res['best_c']})",
                **base_metrics,
                "Train Time (s)": baseline_res["train_time_sec"],
            },
            {
                "Model": f"Transformer Encoder (L={transformer_res['max_len']})",
                **trans_metrics,
                "Train Time (s)": transformer_res["train_time_sec"],
            },
        ]
    )
    df.to_csv(out_dir / "metrics_summary.csv", index=False)

    per_class = pd.DataFrame(
        {
            "genre": class_names,
            "logreg_f1": f1_score(
                y_test,
                baseline_res["test_preds"],
                average=None,
                labels=labels,
                zero_division=0,
            ),
            "transformer_f1": f1_score(
                y_test,
                transformer_res["test_preds"],
                average=None,
                labels=labels,
                zero_division=0,
            ),
        }
    )
    per_class.to_csv(out_dir / "per_class_f1.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, title, preds in [
        (axes[0], "TF-IDF + LogReg", baseline_res["test_preds"]),
        (axes[1], "Transformer Encoder", transformer_res["test_preds"]),
    ]:
        cm = confusion_matrix(y_test, preds, labels=labels, normalize="true")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{title}\nNormalized Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(labels)
        ax.set_yticks(labels)
        ax.set_xticklabels(class_names, rotation=90, fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(class_names))
    width = 0.4
    ax.bar(x - width / 2, per_class["logreg_f1"], width, label="TF-IDF + LogReg")
    ax.bar(x + width / 2, per_class["transformer_f1"], width, label="Transformer Encoder")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title("Per-genre F1 (Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "per_class_f1.png", dpi=200)
    plt.close(fig)

    return df


def save_sensitivity_plot(
    sensitivity_records: List[Dict], results_dir: str = "./results"
) -> None:
    """Plot validation accuracy and training time vs. max sequence length L."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(sensitivity_records)
    df.to_csv(out_dir / "sensitivity_seq_len.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    color1 = "tab:blue"
    ax1.set_xlabel("Max Sequence Length (L)")
    ax1.set_ylabel("Validation Accuracy", color=color1)
    ax1.plot(df["max_len"], df["best_val_acc"], marker="o", color=color1, label="Val Accuracy")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_xticks(df["max_len"])
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    color2 = "tab:red"
    ax2.set_ylabel("Training Time (s)", color=color2)
    ax2.plot(df["max_len"], df["train_time_sec"], marker="s", linestyle="--", color=color2, label="Train Time (s)")
    ax2.tick_params(axis="y", labelcolor=color2)

    plt.title("Transformer Sensitivity Study: Sequence Length L")
    fig.tight_layout()
    plt.savefig(out_dir / "sensitivity_seq_len.png", dpi=200)
    plt.close(fig)


def save_transformer_errors(
    test_texts: List[str],
    y_test: List[int],
    transformer_res: Dict,
    class_names: List[str],
    results_dir: str = "./results",
    num_examples: int = 10,
) -> None:
    """Save high-confidence transformer misclassifications."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_arr = np.array(y_test)
    t_preds = np.asarray(transformer_res["test_preds"])
    t_probs = np.asarray(transformer_res["test_probs"])
    wrong = np.where(t_preds != y_arr)[0]
    conf = t_probs[wrong, t_preds[wrong]]
    order = wrong[np.argsort(-conf)]

    with open(out_dir / "qualitative_errors.txt", "w", encoding="utf-8") as f:
        f.write("=== High-confidence Transformer misclassifications ===\n\n")
        for idx in order[:num_examples]:
            true_name = class_names[int(y_arr[idx])]
            pred_name = class_names[int(t_preds[idx])]
            pred_conf = float(t_probs[idx, int(t_preds[idx])])
            f.write(
                f"[Test #{idx}] True: {true_name} | "
                f"Transformer: {pred_name} ({pred_conf:.3f})\n"
                f"Summary: {test_texts[idx][:500]}...\n\n"
            )


def save_qualitative_errors(
    test_texts: List[str],
    y_test: List[int],
    baseline_res: Dict,
    transformer_res: Dict,
    class_names: List[str],
    results_dir: str = "./results",
    num_examples: int = 5,
) -> None:
    """Save examples where LogReg fails and Transformer succeeds (and vice versa)."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_arr = np.array(y_test)
    b_preds = np.asarray(baseline_res["test_preds"])
    t_preds = np.asarray(transformer_res["test_preds"])

    trans_wins = np.where((t_preds == y_arr) & (b_preds != y_arr))[0]
    base_wins = np.where((b_preds == y_arr) & (t_preds != y_arr))[0]

    def _line(idx: int) -> str:
        true_name = class_names[int(y_arr[idx])]
        b_name = class_names[int(b_preds[idx])]
        t_name = class_names[int(t_preds[idx])]
        b_conf = baseline_res["test_probs"][idx, int(b_preds[idx])]
        t_conf = transformer_res["test_probs"][idx, int(t_preds[idx])]
        return (
            f"[Test #{idx}] True: {true_name} | "
            f"LogReg: {b_name} ({b_conf:.3f}) | "
            f"Transformer: {t_name} ({t_conf:.3f})\n"
            f"Summary: {test_texts[idx][:500]}...\n\n"
        )

    with open(out_dir / "qualitative_errors.txt", "w", encoding="utf-8") as f:
        f.write("=== Cases where Transformer SUCCEEDS and LogReg FAILS ===\n\n")
        for idx in trans_wins[:num_examples]:
            f.write(_line(int(idx)))

        f.write("\n=== Cases where LogReg SUCCEEDS and Transformer FAILS ===\n\n")
        for idx in base_wins[:num_examples]:
            f.write(_line(int(idx)))
