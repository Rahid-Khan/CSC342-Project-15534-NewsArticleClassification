"""AG News loading and leakage-safe splitting.

Primary source: TensorFlow Datasets ``ag_news_subset``
(https://www.tensorflow.org/datasets/catalog/ag_news_subset) --
120,000 training and 7,600 test articles, 4 balanced classes.
If ``tensorflow_datasets`` is not installed, the identical AG News
CSV release (class index 1-4, title, description) is downloaded
instead; counts and label balance are asserted either way.

Splitting (university recommendation 70/15/15, seed 42, stratified):
the official 120,000-record training partition is deduplicated,
records duplicated in the official test set are removed, and the
remainder is split into train / validation / internal test.
The official 7,600-record test set is kept untouched as an
additional external benchmark and is never used for training,
vocabulary adaptation, checkpoint or model selection.
"""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CLASS_NAMES, DATASET_DIR, SEED
from .preprocessing import combine_title_description, normalized_key

_CSV_URLS = {
    "train": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "test": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
}


def _load_tfds():
    import tensorflow_datasets as tfds
    datasets, info = tfds.load("ag_news_subset", with_info=True,
                               as_supervised=False)
    names = list(info.features["label"].names)
    assert names == ["World", "Sports", "Business", "Sci/Tech"], names
    frames = {}
    for split in ("train", "test"):
        rows = []
        for ex in tfds.as_numpy(datasets[split]):
            rows.append({
                "label": int(ex["label"]),
                "title": ex["title"].decode("utf-8", "ignore"),
                "description": ex["description"].decode("utf-8", "ignore"),
            })
        frames[split] = pd.DataFrame(rows)
    return frames["train"], frames["test"], "tensorflow_datasets:ag_news_subset"


def _load_csv():
    raw_dir = DATASET_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for split, url in _CSV_URLS.items():
        path = raw_dir / f"ag_news_{split}.csv"
        if not path.exists() or path.stat().st_size < 100000:
            urllib.request.urlretrieve(url, path)
        df = pd.read_csv(path, header=None,
                         names=["label", "title", "description"])
        df["label"] = df["label"].astype(int) - 1   # CSV 1-4 -> TFDS 0-3
        frames[split] = df
    return frames["train"], frames["test"], "ag_news_csv (identical AG News release)"


def load_ag_news():
    """Return (official_train_df, official_test_df, source_note)."""
    try:
        train_df, test_df, source = _load_tfds()
    except Exception:
        train_df, test_df, source = _load_csv()
    assert len(train_df) == 120000, len(train_df)
    assert len(test_df) == 7600, len(test_df)
    for df in (train_df, test_df):
        counts = df["label"].value_counts().sort_index()
        assert len(counts) == 4 and counts.nunique() == 1, counts
        df["text"] = [combine_title_description(t, d)
                      for t, d in zip(df["title"], df["description"])]
    return train_df, test_df, source


def prepare_splits(train_df, test_df):
    """Deduplicate, remove test overlap, stratified 70/15/15 split."""
    stats = {}
    df = train_df.copy()
    df["key"] = [normalized_key(t) for t in df["text"]]
    stats["official_train_records"] = int(len(df))
    stats["empty_after_cleaning"] = int((df["text"].str.len() == 0).sum())
    df = df[df["text"].str.len() > 0]

    # Conflicting-label duplicates: same normalized text, different labels.
    label_counts = df.groupby("key")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    stats["conflicting_label_keys_removed"] = int(len(conflicting))
    df = df[~df["key"].isin(conflicting)]

    before = len(df)
    df = df.drop_duplicates(subset="key", keep="first")
    stats["duplicate_records_removed"] = int(before - len(df))

    test_keys = {normalized_key(t) for t in test_df["text"]}
    before = len(df)
    df = df[~df["key"].isin(test_keys)]
    stats["official_test_overlap_removed"] = int(before - len(df))
    stats["development_pool_records"] = int(len(df))

    # 70% train, then 50/50 of the remaining 30% -> 15% val, 15% test.
    train_part, rest = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["label"])
    val_part, test_part = train_test_split(
        rest, test_size=0.50, random_state=SEED, stratify=rest["label"])

    splits = {"train": train_part, "validation": val_part,
              "internal_test": test_part, "official_test": test_df}
    # Assert no normalized article crosses partitions.
    key_sets = {}
    for name, part in splits.items():
        keys = ({normalized_key(t) for t in part["text"]}
                if name == "official_test" else set(part["key"]))
        key_sets[name] = keys
    names = list(key_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = key_sets[names[i]] & key_sets[names[j]]
            assert not overlap, (names[i], names[j], len(overlap))
    stats["split_records"] = {k: int(len(v)) for k, v in splits.items()}
    stats["split_class_counts"] = {
        k: {CLASS_NAMES[int(c)]: int(n) for c, n in
            v["label"].value_counts().sort_index().items()}
        for k, v in splits.items()}
    return splits, stats
