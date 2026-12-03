"""
IMDb movie genre dataset (Kaggle: abanoubyounanh/imdb-movies-genre-classification).

Downloads the CSV with kagglehub, keeps the plot summary and genre, and drops
the genre on the first row ("Oscar et la dame rose"). That value is the movie
title, not a genre, and it is the only row with that label. The remaining
labels are a 27-way classification problem. A stratified 80/10/10
train/validation/test split is created from the cleaned table.
"""

from pathlib import Path
from typing import List, Tuple

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_HANDLE = "abanoubyounanh/imdb-movies-genre-classification"
CSV_NAME = "Movies_Genre_Description.csv"
# First row of the raw file. GENRE is a copy of the title, not a genre.
BAD_GENRE = "Oscar et la dame rose"


def load_genre_dataframe() -> pd.DataFrame:
    """Download the dataset and return columns genre and summary."""
    dataset_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
    raw = pd.read_csv(dataset_dir / CSV_NAME)
    df = pd.DataFrame(
        {
            "genre": raw["GENRE"].astype(str).str.strip(),
            "summary": raw["DESCRIPTION"].astype(str).str.strip(),
        }
    )
    df = df[(df["genre"] != BAD_GENRE) & (df["genre"] != "") & (df["summary"] != "")]
    return df.reset_index(drop=True)


def load_genre_data(
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int], List[str]]:
    """
    Load the genre dataset and return:
        (train_texts, train_labels, val_texts, val_labels,
         test_texts, test_labels, class_names)

    Labels are integer ids into class_names. class_names is sorted so ids
    stay stable across runs.
    """
    df = load_genre_dataframe()
    class_names = sorted(df["genre"].unique())
    label_to_id = {name: idx for idx, name in enumerate(class_names)}

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["genre"],
    )
    relative_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val,
        random_state=seed,
        stratify=train_val_df["genre"],
    )

    def _pack(split_df: pd.DataFrame) -> Tuple[List[str], List[int]]:
        texts = split_df["summary"].tolist()
        labels = [label_to_id[genre] for genre in split_df["genre"].tolist()]
        return texts, labels

    train_texts, train_labels = _pack(train_df)
    val_texts, val_labels = _pack(val_df)
    test_texts, test_labels = _pack(test_df)
    return (
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        test_texts,
        test_labels,
        class_names,
    )


if __name__ == "__main__":
    frame = load_genre_dataframe()
    pd.set_option("display.max_colwidth", 120)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 30)
    print(f"shape: {frame.shape}")
    print(f"classes ({frame['genre'].nunique()}):")
    print(frame["genre"].value_counts().to_string())
    print()
    print(frame.head(12).to_string())
