import sys
import json
import pickle
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.logging.logger import logging
from src.exception.exception import FLIDSException
from src.configs.paths import RAW_DIR, PREPROCESSED_DIR, ensure_dirs
from src.configs.config import CONFIG
from src.components.data.data_loader import WRITERS
from src.components.data.data_preprocessor import variance_filter, correlation_filter
from src.components.data.data_partitioner import run_partitioning

SAMPLE_ROWS = 1_000_000
CLIP_SD = 10.0           # scaled values are limited to +-10 standard deviations: a few huge flows
                         # (byte/packet counters) would otherwise reach several hundred
MAX_CATEGORIES = 20      # text columns with more distinct values are free text: dropped


def build_dataset(get_col, columns, labels, seed: int = 42, max_rows_per_class=None) -> dict:
    """
    Turn raw columns into leak-free train / val / test arrays (70 / 10 / 20).

    get_col(name) returns one raw column as an array, so a huge dataset is
    processed one column at a time and never has to fit in memory at once.
    Number columns are used as they are; short text columns (like "tcp"/"udp")
    become one 0/1 column per value.

    Order matters for avoiding leakage:
      1. remove duplicate rows, so the same row cannot sit in train AND test
      2. split
      3. fit the median, categories, feature filters and scaler on the TRAINING rows only
    """
    labels = np.asarray(labels, dtype=object)

    @lru_cache(maxsize=1)
    def raw(name):
        return np.asarray(get_col(name))

    def is_text(name):
        return raw(name).dtype.kind in "OUS"

    def clean(name):
        x = np.array(raw(name), dtype=np.float64)
        x[~np.isfinite(x)] = np.nan
        return x

    # 1. One hash per row over every numeric column.
    rng = np.random.default_rng(0)
    row_hash = np.zeros(len(labels), dtype=np.uint64)
    for name in columns:
        values = pd.factorize(raw(name))[0] if is_text(name) else clean(name)
        bits = (values.astype(np.float32) + 0.0).view(np.uint32).astype(np.uint64)
        row_hash += bits * np.uint64(rng.integers(1, 2**62) * 2 + 1)

    rows = pd.DataFrame({"hash": row_hash, "label": labels})
    rows = rows[rows["label"] != "Label"]            # header rows repeated inside the CSVs
    labels_per_hash = rows.groupby("hash")["label"].transform("nunique")
    rows = rows[labels_per_hash == 1]                # same features, different labels: unlearnable
    rows = rows.drop_duplicates("hash")
    logging.info(f"Rows: {len(labels):,} raw -> {len(rows):,} unique. Per class: {rows['label'].value_counts().to_dict()}")
    if max_rows_per_class:
        rows = rows.sample(frac=1, random_state=seed).groupby("label").head(max_rows_per_class).sort_index()
    keep = rows.index.to_numpy()
    logging.info(f"Rows kept: {len(keep):,}")

    le = LabelEncoder()
    y = le.fit_transform(labels[keep]).astype(np.int64)

    # 2. Split 70 / 10 / 20, stratified by class.
    pos = np.arange(len(keep))
    rest, test = train_test_split(pos, test_size=0.2, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=0.125, stratify=y[rest], random_state=seed)

    # 3a. Training medians, and a training sample for choosing features.
    # shortcut: feature filters use a 1M-row training sample, the full matrix does not fit in RAM.
    sample = np.random.default_rng(seed).permutation(train)[:SAMPLE_ROWS]
    # A feature is (source column, category): category is None for number columns.
    medians, sample_df, source = {}, {}, {}
    for name in columns:
        if is_text(name):
            x = raw(name)[keep]
            categories = sorted(pd.unique(x[train]).tolist(), key=str)
            if len(categories) <= MAX_CATEGORIES:
                for cat in categories:
                    source[f"{name}={cat}"] = (name, cat)
                    sample_df[f"{name}={cat}"] = (x[sample] == cat).astype(np.float64)
            continue
        x = clean(name)[keep]
        if np.isnan(x[train]).all():
            continue                                 # column is empty
        medians[name] = np.nanmedian(x[train])
        source[name] = (name, None)
        sample_df[name] = np.nan_to_num(x[sample], nan=medians[name])
    sample_df = pd.DataFrame(sample_df)
    feature_cols = variance_filter(sample_df, list(sample_df.columns))
    feature_cols = correlation_filter(sample_df, feature_cols)

    # 3b. Fill, scale with training statistics, and build the final arrays.
    parts = {"train": train, "val": val, "test": test}
    X = {k: np.empty((len(idx), len(feature_cols)), dtype=np.float32) for k, idx in parts.items()}
    scaler = StandardScaler()
    scaler.mean_ = np.zeros(len(feature_cols))
    scaler.scale_ = np.ones(len(feature_cols))
    for j, feature in enumerate(feature_cols):
        name, cat = source[feature]
        if cat is None:
            x = np.nan_to_num(clean(name)[keep], nan=medians[name])
        else:
            x = (raw(name)[keep] == cat).astype(np.float64)
        scaler.mean_[j] = x[train].mean()
        scaler.scale_[j] = x[train].std() or 1.0
        for k, idx in parts.items():
            X[k][:, j] = np.clip((x[idx] - scaler.mean_[j]) / scaler.scale_[j], -CLIP_SD, CLIP_SD)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(feature_cols)

    # 4. Rows that differed only in a dropped column are identical now.
    #    Remove such rows from val/test if train has them (and from test if val has them).
    mult = rng.integers(1, 2**62, size=len(feature_cols)) * 2 + 1

    def row_keys(a):
        key = np.zeros(len(a), dtype=np.uint64)
        for j in range(a.shape[1]):
            key += a[:, j].view(np.uint32).astype(np.uint64) * np.uint64(mult[j])
        return key

    y_parts = {k: y[idx] for k, idx in parts.items()}
    for later, earlier in (("val", "train"), ("test", "train"), ("test", "val")):
        fresh = ~np.isin(row_keys(X[later]), row_keys(X[earlier]))
        X[later], y_parts[later] = X[later][fresh], y_parts[later][fresh]

    return {
        "train": (X["train"], y_parts["train"]),
        "val": (X["val"], y_parts["val"]),
        "test": (X["test"], y_parts["test"]),
        "feature_cols": feature_cols,
        "label_encoder": le,
        "scaler": scaler,
    }


def run_data_pipeline():
    try:
        dataset = CONFIG["data"]["dataset"]
        settings = CONFIG["datasets"][dataset]
        logging.info(f"Data pipeline started ({dataset})")
        ensure_dirs()

        raw_path = RAW_DIR / f"{dataset}_raw.parquet"
        if not raw_path.exists():
            WRITERS[dataset](raw_path)

        def get_col(name):
            return pq.read_table(raw_path, columns=[name])[name].to_numpy(zero_copy_only=False)

        columns = [c for c in pq.ParquetFile(raw_path).schema_arrow.names if c != "Label"]
        d = build_dataset(
            get_col, columns, get_col("Label"),
            seed=CONFIG["data"]["random_seed"],
            max_rows_per_class=settings.get("max_rows_per_class"),
        )

        with open(PREPROCESSED_DIR / "label_encoder.pkl", "wb") as f:
            pickle.dump(d["label_encoder"], f)
        with open(PREPROCESSED_DIR / "feature_cols.pkl", "wb") as f:
            pickle.dump(d["feature_cols"], f)
        with open(PREPROCESSED_DIR / "scaler.pkl", "wb") as f:
            pickle.dump(d["scaler"], f)

        # Model size and attack classes for this dataset; config.py reads this file.
        classes = list(d["label_encoder"].classes_)
        meta = {
            "input_dim": len(d["feature_cols"]),
            "num_classes": len(classes),
            "classes": classes,
            "source_class": classes.index(settings["flip_source_class"]),
            "target_class": classes.index(settings["benign_class"]),
        }
        (PREPROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

        np.savez_compressed(PREPROCESSED_DIR / "test_set.npz", X_test=d["test"][0], y_test=d["test"][1])
        np.savez_compressed(PREPROCESSED_DIR / "val_set.npz", X_val=d["val"][0], y_val=d["val"][1])

        run_partitioning(*d["train"])

        logging.info(f"Data pipeline completed: {meta}")
        return d

    except Exception as e:
        raise FLIDSException(e, sys)


if __name__ == "__main__":
    run_data_pipeline()
