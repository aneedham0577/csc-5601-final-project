# CSC 5601 Final Project

This repository contains the codebase, experiments, and reproduction instructions for the CSC 5601 Theory of Machine Learning final project: comparing a **PyTorch Encoder-Only Transformer** (trained from scratch) against a **TF-IDF + Logistic Regression** baseline on the **IMDb Large Movie Review Dataset** (Maas et al., 2011).

---

## Environment Setup (Windows with `uv`)

### 1. Create the Virtual Environment

```powershell
uv venv
```

### 2. Activate the Environment

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
uv pip install -r requirements.txt
```

---

## Running Experiments

The pipeline automatically downloads and extracts the IMDb dataset (`aclImdb_v1.tar.gz`) into `./data/` (gitignored) on the first run.

- **Run the standard comparison (TF-IDF + LogReg vs. Transformer Encoder):**
  ```powershell
  uv run python src/main.py
  ```

- **Run with the sequence length sensitivity study ($L \in \{64, 128, 256, 512\}$):**
  ```powershell
  uv run python src/main.py --run-sensitivity
  ```

- **View all CLI options:**
  ```powershell
  uv run python src/main.py --help
  ```

- **Launch Jupyter Lab:**
  ```powershell
  uv run jupyter lab
  ```

---

## Outputs (`results/`)

Running `src/main.py` generates:
- `results/metrics_summary.csv` — Test Accuracy, Precision, Recall, F1, ROC-AUC, and training time.
- `results/model_comparison.png` — Side-by-side confusion matrices and ROC curves.
- `results/qualitative_errors.txt` — Test review examples where the two models disagree.
- `results/sensitivity_seq_len.csv` & `results/sensitivity_seq_len.png` — Validation accuracy and training time across $L \in \{64, 128, 256, 512\}$ (when `--run-sensitivity` is passed).

---

## Project Structure

```text
├── docs/
│   ├── CSC 4601_5601 Final Project Instructions.pdf
│   └── CSC 5601 Final Project Instructions.md
├── src/
│   ├── data_loader.py          # IMDb auto-download, cleaning, and 80/20 train/val split
│   ├── baseline.py             # TF-IDF + Logistic Regression baseline with C tuning
│   ├── transformer_model.py    # PyTorch Encoder-Only Transformer trained from scratch
│   ├── evaluate.py             # Metrics, plots, and qualitative error analysis
│   └── main.py                 # CLI entrypoint
├── README.md                   # Setup and reproduction instructions
├── requirements.txt            # Project dependencies
├── data/                       # Auto-downloaded IMDb dataset (gitignored)
└── results/                    # Generated metrics, plots, and error analysis (gitignored)
```
