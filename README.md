# CSC 5601 Final Project

This repository contains the codebase, experiments, and reproduction instructions for the CSC 5601 Theory of Machine Learning final project.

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

- **Run scripts directly with `uv run`:**
  ```powershell
  uv run python src/main.py
  ```

- **Launch Jupyter Lab:**
  ```powershell
  uv run jupyter lab
  ```

---

## Project Structure

```text
├── CSC 5601 Final Project Instructions.md   # Tailored CSC 5601 instructions & rubric
├── README.md                                # Setup and reproduction instructions
├── requirements.txt                         # Project dependencies
├── data/                                    # Datasets or access instructions
├── notebooks/                               # Jupyter notebooks and analysis
└── src/                                     # Source code and experiment scripts
```
