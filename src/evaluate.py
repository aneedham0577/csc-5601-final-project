"""
Evaluation, visualization, and qualitative error analysis utilities.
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
    roc_curve,
)


def compute_metrics(
    y_true: List[int], y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Compute standard binary classification metrics."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
    }


def save_comparison_results(
    y_test: List[int],
    baseline_res: Dict,
    transformer_res: Dict,
    results_dir: str = "./results",
) -> pd.DataFrame:
    """Compute test metrics, save summary CSV, and generate comparison plots."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_metrics = compute_metrics(
        y_test, baseline_res["test_preds"], baseline_res["test_probs"]
    )
    trans_metrics = compute_metrics(
        y_test, transformer_res["test_preds"], transformer_res["test_probs"]
    )

    df = pd.DataFrame(
        [
            {"Model": f"TF-IDF + LogReg (C={baseline_res['best_c']})", **base_metrics, "Train Time (s)": baseline_res["train_time_sec"]},
            {"Model": f"Transformer Encoder (L={transformer_res['max_len']})", **trans_metrics, "Train Time (s)": transformer_res["train_time_sec"]},
        ]
    )
    df.to_csv(out_dir / "metrics_summary.csv", index=False)

    # Plot Confusion Matrices & ROC Curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for ax, title, preds in [
        (axes[0], "TF-IDF + LogReg", baseline_res["test_preds"]),
        (axes[1], "Transformer Encoder", transformer_res["test_preds"]),
    ]:
        cm = confusion_matrix(y_test, preds)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{title}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"])
        ax.set_yticklabels(["Neg", "Pos"])
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )

    # ROC Curve
    for name, probs in [
        ("TF-IDF + LogReg", baseline_res["test_probs"]),
        ("Transformer Encoder", transformer_res["test_probs"]),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        axes[2].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.4f})")
    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[2].set_title("ROC Curve (Test Set)")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].legend(loc="lower right")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200)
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


def save_qualitative_errors(
    test_texts: List[str],
    y_test: List[int],
    baseline_res: Dict,
    transformer_res: Dict,
    results_dir: str = "./results",
    num_examples: int = 5,
) -> None:
    """Save examples where LogReg fails and Transformer succeeds (and vice versa)."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_arr = np.array(y_test)
    b_preds = baseline_res["test_preds"]
    t_preds = transformer_res["test_preds"]

    trans_wins = np.where((t_preds == y_arr) & (b_preds != y_arr))[0]
    base_wins = np.where((b_preds == y_arr) & (t_preds != y_arr))[0]

    with open(out_dir / "qualitative_errors.txt", "w", encoding="utf-8") as f:
        f.write("=== Cases where Transformer SUCCEEDS and LogReg FAILS ===\n\n")
        for idx in trans_wins[:num_examples]:
            label_str = "POS" if y_arr[idx] == 1 else "NEG"
            f.write(
                f"[Test #{idx}] True: {label_str} | "
                f"LogReg Prob: {baseline_res['test_probs'][idx]:.3f} | "
                f"Transformer Prob: {transformer_res['test_probs'][idx]:.3f}\n"
            )
            f.write(f"Review: {test_texts[idx][:500]}...\n\n")

        f.write("\n=== Cases where LogReg SUCCEEDS and Transformer FAILS ===\n\n")
        for idx in base_wins[:num_examples]:
            label_str = "POS" if y_arr[idx] == 1 else "NEG"
            f.write(
                f"[Test #{idx}] True: {label_str} | "
                f"LogReg Prob: {baseline_res['test_probs'][idx]:.3f} | "
                f"Transformer Prob: {transformer_res['test_probs'][idx]:.3f}\n"
            )
            f.write(f"Review: {test_texts[idx][:500]}...\n\n")
