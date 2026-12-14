"""Load the training data.

Uses the Kaggle "Fake and Real News" files (data/Fake.csv and data/True.csv)
when they exist. Otherwise it falls back to the small sample file so the
project still runs out of the box.
"""
import pandas as pd

from .config import DATA_DIR


def load_dataset(data_dir=DATA_DIR):
    """Return a DataFrame with columns `text` and `label` (0 = real, 1 = fake)."""
    fake_path = data_dir / "Fake.csv"
    true_path = data_dir / "True.csv"

    if fake_path.exists() and true_path.exists():
        fake = pd.read_csv(fake_path)
        true = pd.read_csv(true_path)
        fake["label"] = 1
        true["label"] = 0
        df = pd.concat([fake, true], ignore_index=True)
        df["text"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
        df = df[["text", "label"]]
        source = "Kaggle dataset"
    else:
        df = pd.read_csv(data_dir / "sample_news.csv")[["text", "label"]]
        source = "small sample dataset (toy data, results are not meaningful)"

    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""].drop_duplicates(subset="text")
    df = df.reset_index(drop=True)
    df.attrs["source"] = source
    return df


if __name__ == "__main__":
    data = load_dataset()
    print("Source:", data.attrs["source"])
    print("Shape:", data.shape)
    print(data["label"].value_counts().rename({0: "real", 1: "fake"}))
