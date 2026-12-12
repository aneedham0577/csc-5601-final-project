# CSC 5601 Final Project: Encoder-Only Transformer vs. TF-IDF + Logistic Regression

**Group:** Andrew Needham, Xander Ede  
**Course:** CSC 5601: Theory of Machine Learning  
**Repository:** https://github.com/aneedham0577/csc-5601-final-project

This repository contains the codebase, experiments, and reproduction instructions for our CSC 5601 final project: comparing a **PyTorch Encoder-Only Transformer** (trained from scratch) against a **TF-IDF + Logistic Regression** baseline across four binary text classification benchmarks (**IMDb**, **QQP**, **PAWS**, and **Amazon Polarity**).

---

## 1. Environment Setup

Create a virtual environment and install dependencies from `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All experiments use a fixed random seed (`--seed 42` by default) for reproducible data splits, weight initialization, and shuffling.

---

## 2. Datasets & Access

All four datasets are automatically downloaded and cached into `./data/` on first run:

| Dataset | Source | Task | Train / Val / Test | Default `L` |
| :--- | :--- | :--- | :---: | :---: |
| **IMDb** | [Maas et al. (2011)](https://ai.stanford.edu/~amaas/data/sentiment/) (`aclImdb_v1.tar.gz`) | Movie Review Sentiment | 20k / 5k / 25k | 256 |
| **QQP** | [GLUE / Quora](https://huggingface.co/datasets/glue) (`glue/qqp`) | Duplicate Question Detection | 327.5k / 36.4k / 40.4k | 128 |
| **PAWS** | [Zhang et al. (2019)](https://huggingface.co/datasets/paws) (`paws/labeled_final`) | Adversarial Paraphrase Detection | 49.4k / 8k / 8k | 128 |
| **Amazon Polarity** | [Zhang et al. (2015)](https://huggingface.co/datasets/amazon_polarity) (`amazon_polarity`) | Product Review Sentiment | 3.42M / 180k / 400k | 128 |

---

## 3. Running Experiments

`src/main.py` automatically submits a Slurm job via `scripts/submit_job.sh` if `sbatch` is available, or runs `src/worker.py` directly in the current shell otherwise.

- **Run a single dataset:**
  ```bash
  python src/main.py --dataset imdb
  python src/main.py --dataset qqp
  python src/main.py --dataset paws
  python src/main.py --dataset amazon --max-len 256 --epochs 8
  ```

- **Run the sequence length sensitivity study ($L \in \{64, 128, 256, 512\}$) on IMDb:**
  ```bash
  python src/main.py --dataset imdb --run-sensitivity
  ```

- **Regenerate combined cross-dataset figures:**
  ```bash
  python scripts/plot_all_results.py
  ```

- **View all CLI options:**
  ```bash
  python src/worker.py --help
  ```

---

## 4. Key Results

| Dataset | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **IMDb** | TF-IDF + LogReg (`C=5.0`) | 0.898 | 0.896 | 0.900 | 0.898 | 0.963 | 27.6s |
| **IMDb** | Transformer (`L=256`) | 0.825 | 0.793 | 0.879 | 0.834 | 0.910 | 59.3s |
| **QQP** | TF-IDF + LogReg (`C=10.0`) | 0.775 | 0.718 | 0.639 | 0.676 | 0.846 | 87.7s |
| **QQP** | Transformer (`L=128`) | 0.743 | 0.679 | 0.571 | 0.620 | 0.803 | 534.8s |
| **PAWS** | TF-IDF + LogReg (`C=0.1`) | 0.562 | 0.526 | 0.083 | 0.144 | 0.550 | 40.1s |
| **PAWS** | Transformer (`L=128`) | 0.558 | 0.500 | 0.061 | 0.109 | 0.530 | 73.6s |
| **Amazon** | TF-IDF + LogReg (`C=1.0`) | 0.930 | 0.929 | 0.931 | 0.930 | 0.979 | 576.5s |
| **Amazon** | Transformer (`L=256`) | 0.915 | 0.912 | 0.919 | 0.915 | 0.973 | 13376.7s |

---

## 5. Project Structure

```text
├── docs/                           # Project instructions and rubric
├── scripts/
│   ├── submit_job.sh               # Slurm batch script
│   └── plot_all_results.py         # Cross-dataset comparison figures
├── src/
│   ├── data_loader.py              # Dataset download, cleaning, and stratified splits
│   ├── baseline.py                 # TF-IDF + Logistic Regression with validation C tuning
│   ├── transformer_model.py        # PyTorch Encoder-Only Transformer trained from scratch
│   ├── evaluate.py                 # Metrics, plots, and qualitative error analysis
│   ├── worker.py                   # Experiment runner
│   └── main.py                     # CLI entrypoint (Slurm or local)
├── results/                        # Generated metrics, plots, and error analysis
├── requirements.txt                # Project dependencies
└── README.md                       # Setup and reproduction instructions
```
