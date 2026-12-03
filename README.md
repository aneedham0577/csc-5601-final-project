# CSC 5601 Final Project

This repository contains the codebase, experiments, and reproduction instructions for the CSC 5601 Theory of Machine Learning final project: comparing a **PyTorch Encoder-Only Transformer** (trained from scratch, 27-way classification head) against a **20,000-feature TF-IDF + multinomial Logistic Regression** baseline on movie **genre** labels from plot summaries.

**Dataset:** [IMDb Movies Genre Classification](https://www.kaggle.com/datasets/abanoubyounanh/imdb-movies-genre-classification) (`abanoubyounanh/imdb-movies-genre-classification`). The loader uses the `GENRE` and `DESCRIPTION` columns (exposed as `genre` and `summary`) and drops the first-row genre `Oscar et la dame rose`, which is a movie title rather than a genre. That leaves 27 genres. `kagglehub` downloads the CSV on first use.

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

The pipeline downloads the Kaggle CSV with `kagglehub` on the first run (cached by `kagglehub`, not written into `./data/`).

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
- `results/metrics_summary.csv` — Test accuracy, macro precision/recall/F1, weighted F1, one-vs-rest ROC-AUC, and training time.
- `results/model_comparison.png` — Normalized confusion matrices for both models.
- `results/per_class_f1.csv` and `results/per_class_f1.png` — Per-genre F1.
- `results/qualitative_errors.txt` — Test summaries where the two models disagree.
- `results/sensitivity_seq_len.csv` & `results/sensitivity_seq_len.png` — Validation accuracy and training time across $L \in \{64, 128, 256, 512\}$ (when `--run-sensitivity` is passed).

---

## Project Structure

```text
├── docs/
│   ├── CSC 4601_5601 Final Project Instructions.pdf
│   └── CSC 5601 Final Project Instructions.md
├── src/
│   ├── data_loader.py          # Kaggle genre CSV, drop the invalid first-row genre, 80/10/10 split
│   ├── baseline.py             # 20k TF-IDF + multinomial Logistic Regression with C tuning
│   ├── transformer_model.py    # PyTorch Encoder-Only Transformer, 27-way genre head
│   ├── evaluate.py             # Multi-class metrics, plots, and qualitative error analysis
│   ├── worker.py               # Experiment workflow
│   └── main.py                 # CLI entrypoint (Slurm if available, otherwise local)
├── README.md                   # Setup and reproduction instructions
├── requirements.txt            # Project dependencies
└── results/                    # Generated metrics, plots, and error analysis (gitignored)
```
