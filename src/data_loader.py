"""
Dataset loaders for CSC 5601 Final Project:
- IMDb Large Movie Review Dataset (Maas et al., 2011)
- Quora Question Pairs (QQP, GLUE)
"""

import html
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import List, Tuple

from datasets import load_dataset
from sklearn.model_selection import train_test_split

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def _clean_imdb_text(text: str) -> str:
    """Unescape HTML entities and replace <br /> tags with spaces."""
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clean_whitespace(text: str) -> str:
    """Normalize whitespace in a string."""
    return re.sub(r"\s+", " ", text).strip()


def _format_pair(q1: str, q2: str) -> str:
    """Format a question pair with an explicit separator token."""
    return f"{_clean_whitespace(q1)} [SEP] {_clean_whitespace(q2)}"


def download_and_extract_imdb(data_dir: str = "./data") -> Path:
    """Download and extract the IMDb dataset into data_dir if not already present."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    extracted_dir = data_path / "aclImdb"
    tar_path = data_path / "aclImdb_v1.tar.gz"

    if (
        extracted_dir.exists()
        and (extracted_dir / "train").exists()
        and (extracted_dir / "test").exists()
    ):
        return extracted_dir

    if not tar_path.exists():
        print(f"Downloading IMDb dataset from {IMDB_URL} to {tar_path}...")
        urllib.request.urlretrieve(IMDB_URL, tar_path)
        print("Download complete.")

    print(f"Extracting {tar_path} to {data_path}...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=data_path)
    print("Extraction complete.")
    return extracted_dir


def _load_imdb_split_dir(split_dir: Path) -> Tuple[List[str], List[int]]:
    """Load positive (label=1) and negative (label=0) reviews from a split directory."""
    texts: List[str] = []
    labels: List[int] = []
    for label_name, label_val in [("pos", 1), ("neg", 0)]:
        folder = split_dir / label_name
        for file_path in sorted(folder.glob("*.txt")):
            with open(file_path, "r", encoding="utf-8") as f:
                texts.append(_clean_imdb_text(f.read()))
                labels.append(label_val)
    return texts, labels


def load_imdb_data(
    data_dir: str = "./data",
    val_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load IMDb dataset into (train, val, test) texts and labels."""
    imdb_dir = download_and_extract_imdb(data_dir)
    full_train_texts, full_train_labels = _load_imdb_split_dir(imdb_dir / "train")
    test_texts, test_labels = _load_imdb_split_dir(imdb_dir / "test")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        full_train_texts,
        full_train_labels,
        test_size=val_size,
        random_state=seed,
        stratify=full_train_labels,
    )
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_amazon_data(
    data_dir: str = "./data",
    val_size: float = 0.05,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load Amazon Polarity dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("fancyzhx/amazon_polarity", cache_dir=cache_dir)

    full_train_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["train"]
    ]
    full_train_labels = [int(ex["label"]) for ex in ds["train"]]

    test_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["test"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["test"]]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        full_train_texts,
        full_train_labels,
        test_size=val_size,
        random_state=seed,
        stratify=full_train_labels,
    )
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_paws_data(
    data_dir: str = "./data",
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load PAWS (labeled_final) dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("google-research-datasets/paws", "labeled_final", cache_dir=cache_dir)

    train_texts = [
        _format_pair(ex["sentence1"], ex["sentence2"]) for ex in ds["train"]
    ]
    train_labels = [int(ex["label"]) for ex in ds["train"]]

    val_texts = [
        _format_pair(ex["sentence1"], ex["sentence2"]) for ex in ds["validation"]
    ]
    val_labels = [int(ex["label"]) for ex in ds["validation"]]

    test_texts = [
        _format_pair(ex["sentence1"], ex["sentence2"]) for ex in ds["test"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["test"]]

    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_amazon_data(
    data_dir: str = "./data",
    val_size: float = 0.05,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load Amazon Polarity dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("fancyzhx/amazon_polarity", cache_dir=cache_dir)

    full_train_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["train"]
    ]
    full_train_labels = [int(ex["label"]) for ex in ds["train"]]

    test_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["test"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["test"]]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        full_train_texts,
        full_train_labels,
        test_size=val_size,
        random_state=seed,
        stratify=full_train_labels,
    )
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_qqp_data(
    data_dir: str = "./data",
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load QQP dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("nyu-mll/glue", "qqp", cache_dir=cache_dir)

    full_train_texts = [
        _format_pair(ex["question1"], ex["question2"]) for ex in ds["train"]
    ]
    full_train_labels = [int(ex["label"]) for ex in ds["train"]]

    test_texts = [
        _format_pair(ex["question1"], ex["question2"]) for ex in ds["validation"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["validation"]]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        full_train_texts,
        full_train_labels,
        test_size=val_size,
        random_state=seed,
        stratify=full_train_labels,
    )
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_amazon_data(
    data_dir: str = "./data",
    val_size: float = 0.05,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load Amazon Polarity dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("fancyzhx/amazon_polarity", cache_dir=cache_dir)

    full_train_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["train"]
    ]
    full_train_labels = [int(ex["label"]) for ex in ds["train"]]

    test_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["test"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["test"]]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        full_train_texts,
        full_train_labels,
        test_size=val_size,
        random_state=seed,
        stratify=full_train_labels,
    )
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_paws_data(
    data_dir: str = "./data",
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load PAWS (labeled_final) dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("google-research-datasets/paws", "labeled_final", cache_dir=cache_dir)

    train_texts = [
        _format_pair(ex["sentence1"], ex["sentence2"]) for ex in ds["train"]
    ]
    train_labels = [int(ex["label"]) for ex in ds["train"]]

    val_texts = [
        _format_pair(ex["sentence1"], ex["sentence2"]) for ex in ds["validation"]
    ]
    val_labels = [int(ex["label"]) for ex in ds["validation"]]

    test_texts = [
        _format_pair(ex["sentence1"], ex["sentence2"]) for ex in ds["test"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["test"]]

    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_amazon_data(
    data_dir: str = "./data",
    val_size: float = 0.05,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load Amazon Polarity dataset into (train, val, test) texts and labels."""
    cache_dir = str(Path(data_dir) / "hf_cache")
    ds = load_dataset("fancyzhx/amazon_polarity", cache_dir=cache_dir)

    full_train_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["train"]
    ]
    full_train_labels = [int(ex["label"]) for ex in ds["train"]]

    test_texts = [
        _clean_whitespace(f"{ex['title']} {ex['content']}") for ex in ds["test"]
    ]
    test_labels = [int(ex["label"]) for ex in ds["test"]]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        full_train_texts,
        full_train_labels,
        test_size=val_size,
        random_state=seed,
        stratify=full_train_labels,
    )
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels
