import argparse
from pathlib import Path

import numpy as np

from src.configs.paths import DATA_DIR, DATASET_DIR


def parse_args():
    p = argparse.ArgumentParser(description="Prepare alternate Dirichlet partitions for non-IID sensitivity runs.")
    p.add_argument("--source-dir", default=str(DATA_DIR))
    p.add_argument("--output-root", default=str(DATASET_DIR / "data_sweeps"))
    p.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.3, 1.0])
    p.add_argument("--num-clients", type=int, default=50)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def alpha_tag(alpha: float) -> str:
    return str(alpha).replace(".", "p")


def load_training_pool(source_dir: Path, num_clients: int):
    paths = [source_dir / f"client_{cid:04d}.npz" for cid in range(num_clients)]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

    total_rows = 0
    feature_dim = None
    for path in paths:
        with np.load(path) as data:
            if "X_train" in data.files:
                rows = len(data["X_train"]) + len(data["X_val"])
                dim = data["X_train"].shape[1]
            else:
                rows = len(data["X"])
                dim = data["X"].shape[1]
            total_rows += rows
            feature_dim = dim if feature_dim is None else feature_dim

    X_all = np.empty((total_rows, feature_dim), dtype=np.float32)
    y_all = np.empty(total_rows, dtype=np.int64)
    cursor = 0

    for path in paths:
        with np.load(path) as data:
            if "X_train" in data.files:
                X = np.concatenate([data["X_train"], data["X_val"]], axis=0)
                y = np.concatenate([data["y_train"], data["y_val"]], axis=0)
            else:
                X = data["X"]
                y = data["y"]
            n = len(X)
            X_all[cursor:cursor+n] = X
            y_all[cursor:cursor+n] = y
            cursor += n
            print(f"Loaded {path.name}: {cursor:,}/{total_rows:,}")

    return X_all, y_all


def build_client_indices(y: np.ndarray, num_clients: int, alpha: float, seed: int):
    rng = np.random.default_rng(seed)
    client_parts = [[] for _ in range(num_clients)]

    for cls in np.unique(y):
        class_idx = np.where(y == cls)[0]
        rng.shuffle(class_idx)
        proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
        raw = proportions * len(class_idx)
        counts = np.floor(raw).astype(np.int64)
        remainder = len(class_idx) - int(counts.sum())
        if remainder > 0:
            order = np.argsort(-(raw - counts))
            counts[order[:remainder]] += 1

        split_points = np.cumsum(counts)[:-1]
        splits = np.split(class_idx, split_points)
        for cid, split in enumerate(splits):
            if len(split):
                client_parts[cid].append(split)

    result = []
    for cid, parts in enumerate(client_parts):
        idx = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        rng.shuffle(idx)
        result.append(idx)
    return result


def save_partition_set(X, y, client_indices, out_dir: Path, val_ratio: float, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    for cid, idx in enumerate(client_indices):
        idx = idx.copy()
        rng.shuffle(idx)
        val_size = int(len(idx) * val_ratio)
        val_idx = idx[:val_size]
        train_idx = idx[val_size:]
        np.savez_compressed(
            out_dir / f"client_{cid:04d}.npz",
            X_train=X[train_idx],
            y_train=y[train_idx],
            X_val=X[val_idx],
            y_val=y[val_idx],
        )
        print(f"Saved {out_dir.name}/client_{cid:04d}.npz ({len(idx):,} rows)")


def main():
    args = parse_args()
    source_dir = Path(args.source_dir)
    output_root = Path(args.output_root)

    pending = []
    for alpha in args.alphas:
        out_dir = output_root / f"alpha_{alpha_tag(alpha)}"
        complete = all((out_dir / f"client_{cid:04d}.npz").exists() for cid in range(args.num_clients))
        if complete and not args.force:
            print(f"SKIP alpha={alpha}: already prepared at {out_dir}")
        else:
            pending.append((alpha, out_dir))

    if not pending:
        return

    print("Reconstructing the original training pool from current client shards...")
    X, y = load_training_pool(source_dir, args.num_clients)
    print(f"Training pool: X={X.shape}, y={y.shape}")

    for alpha, out_dir in pending:
        print(f"Preparing Dirichlet alpha={alpha} -> {out_dir}")
        indices = build_client_indices(y, args.num_clients, alpha, args.seed)
        save_partition_set(X, y, indices, out_dir, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
