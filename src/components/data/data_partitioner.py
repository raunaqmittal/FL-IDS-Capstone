# data_partitioner.py — Dirichlet-based Non-IID data partitioning for CSE-CIC-IDS2018.
#
# Splits the preprocessed CSE-CIC-IDS2018 dataset across N simulated IoT clients
# in IID or Dirichlet-based Non-IID fashion.

import sys
from pathlib import Path
from typing import List, Tuple, Optional, Union

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from src.logging.logger import logging
from src.exception.exception import FLIDSException
from src.configs.config import CONFIG
from src.configs.paths import DATA_DIR


PathLike = Union[str, Path]


def partition_iid(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    try:
        indices = np.random.permutation(len(X))
        splits = np.array_split(indices, num_clients)
        return [(X[s], y[s]) for s in splits]
    except Exception as e:
        raise FLIDSException(e, sys)


def partition_non_iid(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    try:
        if alpha <= 0:
            raise ValueError("Dirichlet alpha must be > 0.")

        classes = np.unique(y)
        client_indices = [[] for _ in range(num_clients)]

        for c in classes:
            class_idx = np.where(y == c)[0]
            np.random.shuffle(class_idx)

            proportions = np.random.dirichlet(
                [alpha] * num_clients
            )
            proportions = (
                proportions * len(class_idx)
            ).astype(int)

            proportions[-1] = (
                len(class_idx)
                - proportions[:-1].sum()
            )

            splits = np.split(
                class_idx,
                np.cumsum(proportions)[:-1],
            )

            for i, split in enumerate(splits):
                client_indices[i].extend(
                    split.tolist()
                )

        partitions = []

        for idx in client_indices:
            idx = np.asarray(idx, dtype=np.int64)
            np.random.shuffle(idx)
            partitions.append((X[idx], y[idx]))

        logging.info(
            "Non-IID partitioning done: "
            f"{num_clients} clients, alpha={alpha}"
        )

        return partitions

    except Exception as e:
        raise FLIDSException(e, sys)


def save_partitions(
    partitions: List[Tuple[np.ndarray, np.ndarray]],
    output_dir: Optional[PathLike] = None,
) -> None:
    try:
        output_dir = (
            DATA_DIR
            if output_dir is None
            else Path(output_dir)
        )
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        val_split_ratio = CONFIG["data"].get(
            "val_split_ratio",
            0.2,
        )

        for i, (X, y) in enumerate(partitions):
            indices = np.random.permutation(len(X))
            val_size = int(
                len(X) * val_split_ratio
            )

            val_idx = indices[:val_size]
            train_idx = indices[val_size:]

            np.savez_compressed(
                output_dir / f"client_{i:04d}.npz",
                X_train=X[train_idx],
                y_train=y[train_idx],
                X_val=X[val_idx],
                y_val=y[val_idx],
            )

        logging.info(
            f"Saved {len(partitions)} train/val "
            f"partitions to {output_dir}"
        )

    except Exception as e:
        raise FLIDSException(e, sys)


def load_partition(
    client_id: int,
    data_dir: Optional[PathLike] = None,
):
    try:
        data_dir = (
            DATA_DIR
            if data_dir is None
            else Path(data_dir)
        )

        data = np.load(
            data_dir / f"client_{client_id:04d}.npz"
        )
        keys = list(data.keys())

        if "X_train" in keys:
            return (
                data["X_train"],
                data["y_train"],
                data["X_val"],
                data["y_val"],
            )

        # Backward compatibility for old shards containing only X/y.
        X = data["X"]
        y = data["y"]

        val_ratio = CONFIG["data"].get(
            "val_split_ratio",
            0.2,
        )

        indices = np.random.permutation(len(X))
        val_size = int(
            len(X) * val_ratio
        )

        val_idx = indices[:val_size]
        train_idx = indices[val_size:]

        return (
            X[train_idx],
            y[train_idx],
            X[val_idx],
            y[val_idx],
        )

    except Exception as e:
        raise FLIDSException(e, sys)


def load_partition_dataloaders(
    client_id: int,
    batch_size: int = 64,
    data_dir: Optional[PathLike] = None,
):
    try:
        X_train, y_train, X_val, y_val = (
            load_partition(
                client_id,
                data_dir=data_dir,
            )
        )

        train_dataset = TensorDataset(
            torch.tensor(
                X_train,
                dtype=torch.float32,
            ),
            torch.tensor(
                y_train,
                dtype=torch.long,
            ),
        )

        val_dataset = TensorDataset(
            torch.tensor(
                X_val,
                dtype=torch.float32,
            ),
            torch.tensor(
                y_val,
                dtype=torch.long,
            ),
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )

        return train_loader, val_loader

    except Exception as e:
        raise FLIDSException(e, sys)


def run_partitioning(
    X: np.ndarray,
    y: np.ndarray,
    output_dir: Optional[PathLike] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
    mode: Optional[str] = None,
) -> None:
    try:
        cfg_data = CONFIG["data"]
        cfg_fl = CONFIG["federated"]

        num_clients = int(
            cfg_fl["num_clients"]
        )

        if mode is None:
            mode = str(
                cfg_data["partition_mode"]
            ).lower()
        else:
            mode = str(mode).lower()

        if alpha is None:
            alpha = float(
                cfg_data["alpha_dirichlet"]
            )

        if seed is None:
            seed = int(
                cfg_data["random_seed"]
            )

        output_dir = (
            DATA_DIR
            if output_dir is None
            else Path(output_dir)
        )

        np.random.seed(seed)

        if mode == "iid":
            partitions = partition_iid(
                X,
                y,
                num_clients,
            )
        elif mode == "non_iid":
            partitions = partition_non_iid(
                X,
                y,
                num_clients,
                alpha,
            )
        else:
            raise ValueError(
                "partition mode must be 'iid' "
                "or 'non_iid'."
            )

        save_partitions(
            partitions,
            output_dir,
        )

        logging.info(
            "Partition generation complete: "
            f"mode={mode}, alpha={alpha}, "
            f"seed={seed}, output={output_dir}"
        )

    except Exception as e:
        raise FLIDSException(e, sys)


# CONFIG KEYS USED (from config.yaml):
#   federated.num_clients
#   data.alpha_dirichlet
#   data.partition_mode   (iid | non_iid)
#   data.val_split_ratio
#   data.random_seed
