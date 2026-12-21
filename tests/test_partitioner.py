import numpy as np

from src.components.data import data_partitioner as dp


def test_partition_save_and_load(tmp_path, monkeypatch):
    # Point the partitioner at a temp folder so the real client shards are never touched.
    monkeypatch.setattr(dp, "DATA_DIR", tmp_path)

    X = np.random.randn(1000, 78).astype(np.float32)
    y = np.random.randint(0, 2, size=1000).astype(np.int64)

    partitions = dp.partition_non_iid(X, y, num_clients=3, alpha=0.5)
    assert sum(len(px) for px, _ in partitions) == 1000

    dp.save_partitions(partitions, output_dir=tmp_path)
    assert len(list(tmp_path.glob("client_*.npz"))) == 3

    X_train, y_train, X_val, y_val = dp.load_partition(0)
    assert X_train.shape[1] == 78
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)
    assert len(X_train) + len(X_val) == len(partitions[0][0])

    train_loader, _ = dp.load_partition_dataloaders(0, batch_size=8)
    xb, yb = next(iter(train_loader))
    assert xb.shape == (8, 78)
    assert yb.shape == (8,)
