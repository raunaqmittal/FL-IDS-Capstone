import numpy as np
import pytest

from src.configs.config import CONFIG
from src.configs.paths import DATA_DIR


def test_real_shard_labels_and_features_match_config():
    path = DATA_DIR / "client_0000.npz"
    if not path.exists():
        pytest.skip("client shards not built (run the data pipeline)")

    data = np.load(path)  # read-only
    assert data["X_train"].shape[1] == CONFIG["model"]["input_dim"]
    assert data["y_train"].min() >= 0
    assert data["y_train"].max() < CONFIG["model"]["num_classes"]
