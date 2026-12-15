"""Generate comparison figures across all evaluated datasets for presentation slides."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = ["IMDb\n(n=20k)", "QQP\n(n=327.5k)", "PAWS\n(n=49.4k)", "Amazon\n(n=3.42M)"]

    # Observed test-set results from Slurm logs
    tfidf_acc = [0.8982, 0.7747, 0.5616, 0.9298]
    trans_acc = [0.8250, 0.7426, 0.5580, 0.9150]

    tfidf_f1 = [0.8984, 0.6762, 0.1440, 0.9299]
    trans_f1 = [0.8340, 0.6201, 0.1093, 0.9154]

    tfidf_auc = [0.9629, 0.8457, 0.5497, 0.9792]
    trans_auc = [0.9101, 0.8028, 0.5301, 0.9727]

    tfidf_time = [27.61, 87.71, 40.09, 576.54]
    trans_time = [59.28, 534.77, 73.63, 13376.67]

    x = np.arange(len(datasets))
    width = 0.35

    # 1. Metrics comparison (Accuracy, F1, ROC-AUC)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    panels = [
        ("Accuracy", tfidf_acc, trans_acc),
        ("F1 Score", tfidf_f1, trans_f1),
        ("ROC-AUC", tfidf_auc, trans_auc),
    ]

    for ax, (title, b_vals, t_vals) in zip(axes, panels):
        b1 = ax.bar(x - width / 2, b_vals, width, label="TF-IDF + LogReg", color="#4C72B0")
        b2 = ax.bar(x + width / 2, t_vals, width, label="Transformer (from scratch)", color="#DD8452")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=10)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    axes[0].set_ylabel("Score", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.93),
    )
    fig.suptitle("Test Set Performance: TF-IDF + LogReg vs. From-Scratch Transformer", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(out_dir / "all_datasets_metrics.png", dpi=200)
    plt.close(fig)

    # 2. Training Time comparison
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    b1 = ax.bar(x - width / 2, tfidf_time, width, label="TF-IDF + LogReg (CPU)", color="#4C72B0")
    b2 = ax.bar(x + width / 2, trans_time, width, label="Transformer (GPU, 5 epochs)", color="#DD8452")
    ax.set_title("Training Time Comparison", fontsize=12, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylabel("Time (seconds, log scale)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    plt.tight_layout()
    plt.savefig(out_dir / "all_datasets_time.png", dpi=200)
    plt.close(fig)

    print("Saved results/all_datasets_metrics.png and results/all_datasets_time.png")


if __name__ == "__main__":
    main()
