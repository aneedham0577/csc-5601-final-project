"""
Worker script for CSC 5601 Final Project:
Compares TF-IDF + Logistic Regression (baseline) against a PyTorch
Encoder-Only Transformer trained from scratch on IMDb plot-summary genre labels.
"""

import argparse

from baseline import train_and_evaluate_baseline
from data_loader import load_genre_data
from evaluate import (
    save_comparison_results,
    save_qualitative_errors,
    save_sensitivity_plot,
)
from transformer_model import train_and_evaluate_transformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IMDb genre classification: Transformer Encoder vs. TF-IDF + Logistic Regression"
    )
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--run-sensitivity",
        action="store_true",
        help="Run sequence length sensitivity study over L in {64, 128, 256, 512}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("1. Loading IMDb genre dataset (kagglehub download if needed)...")
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels, class_names = (
        load_genre_data(val_size=0.1, test_size=0.1, seed=args.seed)
    )
    print(
        f"   Classes: {len(class_names)} | "
        f"Split sizes -> Train: {len(train_texts):,}, "
        f"Val: {len(val_texts):,}, Test: {len(test_texts):,}"
    )

    print("\n2. Training & tuning Baseline (20k TF-IDF + Logistic Regression)...")
    baseline_res = train_and_evaluate_baseline(
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        test_texts,
        test_labels,
        class_names=class_names,
        seed=args.seed,
    )
    print(
        f"   Best Baseline C={baseline_res['best_c']} | "
        f"Val Acc: {baseline_res['best_val_acc']:.4f}"
    )
    for genre in class_names[:3]:
        top = [word for word, _ in baseline_res["top_features"][genre][:5]]
        print(f"   Top n-grams [{genre}]: {top}")

    print(f"\n3. Training Transformer Encoder from scratch (L={args.max_len}, {len(class_names)}-way)...")
    transformer_res = train_and_evaluate_transformer(
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        test_texts,
        test_labels,
        num_classes=len(class_names),
        max_len=args.max_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        eval_test=True,
    )
    print(
        f"   Transformer Params: {transformer_res['num_params']:,} | "
        f"Device: {transformer_res['device']} | "
        f"Peak VRAM: {transformer_res['peak_vram_mb']:.1f} MB"
    )

    print("\n4. Evaluating on held-out Test Set & saving results...")
    summary_df = save_comparison_results(
        test_labels,
        baseline_res,
        transformer_res,
        class_names=class_names,
        results_dir=args.results_dir,
    )
    print("\n" + summary_df.to_string(index=False))

    save_qualitative_errors(
        test_texts,
        test_labels,
        baseline_res,
        transformer_res,
        class_names=class_names,
        results_dir=args.results_dir,
    )
    print(f"\nSaved plots, metrics, and qualitative error analysis to {args.results_dir}/")

    if args.run_sensitivity:
        print("\n5. Running Sequence Length Sensitivity Study (L in {64, 128, 256, 512})...")
        records = []
        for seq_len in [64, 128, 256, 512]:
            res = train_and_evaluate_transformer(
                train_texts,
                train_labels,
                val_texts,
                val_labels,
                test_texts,
                test_labels,
                num_classes=len(class_names),
                max_len=seq_len,
                d_model=args.d_model,
                nhead=args.nhead,
                num_layers=args.num_layers,
                dropout=args.dropout,
                batch_size=args.batch_size,
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
                eval_test=False,
            )
            records.append(
                {
                    "max_len": seq_len,
                    "best_val_acc": res["best_val_acc"],
                    "train_time_sec": res["train_time_sec"],
                    "peak_vram_mb": res["peak_vram_mb"],
                }
            )
        save_sensitivity_plot(records, results_dir=args.results_dir)
        print(f"Saved sensitivity study results to {args.results_dir}/sensitivity_seq_len.png")


if __name__ == "__main__":
    main()
