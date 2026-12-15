# CSC 5601 Final Project: Encoder-Only Transformer vs. TF-IDF + Logistic Regression

**Group:** Andrew Needham, Xander Ede  
**Course:** CSC 5601: Theory of Machine Learning  
**Repository:** https://github.com/aneedham0577/csc-5601-final-project

This repository contains runnable code, setup instructions, and experimental results for our CSC 5601 final project: comparing a **PyTorch Encoder-Only Transformer** (trained from scratch, 27-way classification head) against a **20,000-feature TF-IDF + multinomial Logistic Regression** baseline on movie **genre** labels from plot summaries.

Slides should be submitted separately on Canvas. Slide-ready figures from our runs live in `figures/`.

---

## 1. Environment Setup

Create a virtual environment and install dependencies from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All experiments use a fixed random seed (`--seed 42` by default) for reproducible data splits, weight initialization, and shuffling.

**Optional (cluster):** if you use Slurm, `python src/main.py` submits `scripts/submit_job.sh` when `sbatch` is available. Edit `#SBATCH --account=...` to an account you can use (`students`, `ai_club`, or `sdp` on the MSOE teaching cluster).

---

## 2. Dataset Source & Access

**Primary dataset (this project):** [IMDb Movies Genre Classification](https://www.kaggle.com/datasets/abanoubyounanh/imdb-movies-genre-classification) on Kaggle (`abanoubyounanh/imdb-movies-genre-classification`).

| Item | Detail |
| :--- | :--- |
| File | `Movies_Genre_Description.csv` |
| Inputs | Plot `DESCRIPTION` (used as `summary`) |
| Labels | `GENRE` (used as `genre`) |
| Cleaning | Drop the first-row genre `Oscar et la dame rose` (movie title, not a genre) → **27 classes** |
| Split | Stratified **80 / 10 / 10** train / val / test (`seed=42`) |
| Size | ~108k rows after cleaning (~86.7k / 10.8k / 10.8k) |

**How the data is downloaded:** `kagglehub` downloads and caches the dataset on first run (typically under `~/.cache/kagglehub/`). Nothing is committed under `./data/`.

- Public Kaggle datasets usually need no API token for `kagglehub`.
- If download fails, create a free Kaggle account, accept the dataset terms on the Kaggle page, and place API credentials at `~/.kaggle/kaggle.json` ([Kaggle API docs](https://www.kaggle.com/docs/api)).

**Supplemental binary-text experiments** (IMDb sentiment, QQP, PAWS, Amazon Polarity) were explored earlier; recorded cross-dataset figures can be regenerated with `python scripts/plot_all_results.py`. Those loaders are not required to reproduce the 27-way genre results below.

---

## 3. Running Experiments

`src/main.py` submits a Slurm job when `sbatch` exists; otherwise it runs `src/worker.py` in the current shell.

### Local (recommended for a quick check)

```bash
source .venv/bin/activate
# Full comparison: TF-IDF + LogReg vs Transformer (default 5 epochs)
python -u src/worker.py --results-dir ./results

# Transformer only, longer training (matches our 30-epoch re-eval)
python -u src/worker.py --skip-baseline --epochs 30 --results-dir ./results_transformer

# Sequence-length sensitivity: L in {64, 128, 256, 512}
python -u src/worker.py --run-sensitivity --results-dir ./results

# All CLI options
python src/worker.py --help
```

### Slurm

```bash
# Uses scripts/submit_job.sh (edit account/partition if needed)
python src/main.py
# or:
sbatch scripts/submit_job.sh
# forward extra flags after the script name, e.g.:
sbatch scripts/submit_job.sh -- --epochs 10
```

### Jupyter

```bash
jupyter lab
# or: jupyter notebook
```

---

## 4. Key Results (27-genre test set)

Same stratified split (`seed=42`). LogReg metrics are from the joint comparison run; Transformer (30 ep) is the longer re-evaluation (best val checkpoint).

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Train time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LogReg (`C=10`) | 0.545 | 0.383 | 0.562 | 0.903 | ~2797 s |
| Transformer (`L=256`, 5 ep) | 0.570 | 0.297 | 0.537 | 0.892 | ~224 s |
| Transformer (`L=256`, 30 ep) | **0.605** | 0.368 | **0.583** | **0.912** | ~1343 s |

Slide figures: `figures/slide_comparison.png`, `figures/slide_overall.png`, `figures/slide_per_genre.png`.

---

## 5. Outputs

| Path | Contents |
| :--- | :--- |
| `results/` | Full comparison metrics, confusion matrices, per-genre F1, qualitative errors (generated; gitignored) |
| `results_transformer/` | Transformer-only longer run outputs (generated; gitignored) |
| `figures/` | Checked-in slide figures and summary CSVs for the report/slides |
| `slurm_logs/` | Slurm stdout/stderr (gitignored) |

---

## 6. Project Structure

```text
├── docs/                         # Course instructions / rubric
├── figures/                      # Slide-ready plots and summary CSVs
├── scripts/
│   ├── submit_job.sh             # Slurm batch script
│   └── plot_all_results.py       # Supplemental cross-dataset slide figures
├── src/
│   ├── data_loader.py            # Kaggle genre download, clean, 80/10/10 split
│   ├── baseline.py               # 20k TF-IDF + multinomial LogReg (C tuning)
│   ├── transformer_model.py      # Encoder-only Transformer, 27-way head
│   ├── evaluate.py               # Metrics, plots, error analysis
│   ├── worker.py                 # Experiment runner
│   └── main.py                   # CLI (Slurm or local)
├── requirements.txt
└── README.md
```

---

## 7. Reproducibility Notes

- Fit the TF-IDF vectorizer **only on the training split** (no leakage into val/test).
- Hyperparameter `C` for LogReg is selected on **validation** accuracy; the test set is used once for final metrics.
- Transformer uses validation accuracy for checkpoint selection; report test metrics from the best validation epoch.
- Default architecture: `d_model=128`, `nhead=4`, `num_layers=2`, `dropout=0.2`, `max_len=256`, `batch_size=64`, `lr=1e-3`.
