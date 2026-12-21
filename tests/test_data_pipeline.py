import numpy as np
import pytest
import torch

from src.pipelines.data_pipeline import build_dataset


def _raw(n=3000, seed=0):
    """Small fake raw dataset as {column: array} plus labels."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    cols = {
        "a": a,
        "b": rng.normal(size=n),
        "copy_of_a": a * 2.0,          # perfectly correlated with "a"
        "constant": np.full(n, 7.0),   # zero variance
        "shifted": rng.normal(loc=100.0, scale=5.0, size=n),
    }
    labels = np.where(a > 0, "Attack", "Benign").astype(object)
    return cols, labels


def _rows(X):
    return {row.tobytes() for row in X}


def test_duplicate_rows_do_not_cross_the_splits():
    cols, labels = _raw()
    # Repeat the first 500 rows three times: without de-duplication they land in several splits.
    cols = {k: np.concatenate([v, v[:500], v[:500]]) for k, v in cols.items()}
    labels = np.concatenate([labels, labels[:500], labels[:500]])

    d = build_dataset(cols.__getitem__, list(cols), labels)

    train, val, test = (_rows(d[k][0]) for k in ("train", "val", "test"))
    assert not (train & test) and not (train & val) and not (val & test)
    assert len(d["train"][0]) + len(d["val"][0]) + len(d["test"][0]) == 3000


def test_rows_with_conflicting_labels_are_removed():
    cols, labels = _raw()
    # Row 0 appears again with the opposite label: nobody can learn it, so both copies go.
    cols = {k: np.concatenate([v, v[:1]]) for k, v in cols.items()}
    labels = np.concatenate([labels, ["Benign" if labels[0] == "Attack" else "Attack"]])

    d = build_dataset(cols.__getitem__, list(cols), labels)

    assert sum(len(d[k][0]) for k in ("train", "val", "test")) == 2999


def test_repeated_header_rows_are_dropped():
    cols, labels = _raw()
    labels[5] = "Label"
    d = build_dataset(cols.__getitem__, list(cols), labels)
    assert list(d["label_encoder"].classes_) == ["Attack", "Benign"]


def test_constant_and_correlated_columns_are_removed():
    cols, labels = _raw()
    d = build_dataset(cols.__getitem__, list(cols), labels)
    assert d["feature_cols"] == ["a", "b", "shifted"]


def test_scaler_is_fitted_on_training_rows_only():
    cols, labels = _raw()
    d = build_dataset(cols.__getitem__, list(cols), labels)

    X_train, X_test = d["train"][0], d["test"][0]
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-4)
    # The test split was not used for fitting, so it is close to, but not exactly, standardised.
    assert not np.allclose(X_test.mean(axis=0), 0.0, atol=1e-6)


def test_missing_and_infinite_values_are_filled():
    cols, labels = _raw()
    cols["b"] = cols["b"].copy()
    cols["b"][::7] = np.inf
    cols["b"][::11] = np.nan
    d = build_dataset(cols.__getitem__, list(cols), labels)
    assert all(np.isfinite(d[k][0]).all() for k in ("train", "val", "test"))


def test_split_sizes_are_70_10_20():
    cols, labels = _raw(n=10000)
    d = build_dataset(cols.__getitem__, list(cols), labels)
    sizes = [len(d[k][0]) for k in ("train", "val", "test")]
    assert sizes == pytest.approx([7000, 1000, 2000], abs=2)


def test_fl_starts_from_seeded_random_weights():
    from flwr.common import parameters_to_ndarrays
    from src.components.model.model import MLPClassifier, get_model_parameters
    from src.components.server import server

    cfg = server.CONFIG["model"]
    torch.manual_seed(server.CONFIG["data"]["random_seed"])
    expected = get_model_parameters(
        MLPClassifier(cfg["input_dim"], cfg["hidden_dims"], cfg["num_classes"], cfg["dropout_rate"])
    )

    first = parameters_to_ndarrays(server.get_initial_parameters())

    assert all(np.array_equal(a, b) for a, b in zip(first, expected))


def test_rows_that_differ_only_in_a_dropped_column_do_not_cross_the_splits():
    cols, labels = _raw()
    # "copy_of_a" gets tiny noise: still dropped as correlated, but it makes repeated rows look unique.
    rng = np.random.default_rng(1)
    cols = {k: np.concatenate([v, v[:500], v[:500]]) for k, v in cols.items()}
    cols["copy_of_a"] = cols["copy_of_a"] + rng.normal(scale=1e-3, size=4000)
    labels = np.concatenate([labels, labels[:500], labels[:500]])

    d = build_dataset(cols.__getitem__, list(cols), labels)

    assert d["feature_cols"] == ["a", "b", "shifted"]
    train, val, test = (_rows(d[k][0]) for k in ("train", "val", "test"))
    assert not (train & test) and not (train & val) and not (val & test)


def test_text_columns_become_one_column_per_training_category():
    cols, labels = _raw()
    rng = np.random.default_rng(2)
    cols["proto"] = rng.choice(np.array(["tcp", "udp", "icmp"], dtype=object), size=3000)

    d = build_dataset(cols.__getitem__, list(cols), labels)

    assert d["feature_cols"] == ["a", "b", "shifted", "proto=icmp", "proto=tcp", "proto=udp"]
    assert np.isfinite(d["train"][0]).all()


def test_free_text_columns_with_many_values_are_dropped():
    cols, labels = _raw()
    cols["url"] = np.array([f"/page/{i % 500}" for i in range(3000)], dtype=object)
    d = build_dataset(cols.__getitem__, list(cols), labels)
    assert d["feature_cols"] == ["a", "b", "shifted"]


def test_max_rows_per_class_caps_big_classes():
    cols, labels = _raw()
    d = build_dataset(cols.__getitem__, list(cols), labels, max_rows_per_class=400)
    total = np.concatenate([d[k][1] for k in ("train", "val", "test")])
    assert np.bincount(total).tolist() == [400, 400]


@pytest.mark.parametrize("fine, coarse", [
    ("DDoS-ICMP_Flood", "DDoS"),
    ("DoS-SYN_Flood", "DoS"),
    ("Mirai-greeth_flood", "Mirai"),
    ("Recon-PortScan", "Recon"),
    ("VulnerabilityScan", "Recon"),
    ("MITM-ArpSpoofing", "Spoofing"),
    ("DNS_Spoofing", "Spoofing"),
    ("DictionaryBruteForce", "BruteForce"),
    ("SqlInjection", "Web"),
    ("Uploading_Attack", "Web"),
    ("BenignTraffic", "Benign"),
])
def test_ciciot2023_fine_labels_map_to_8_families(fine, coarse):
    from src.components.data.data_loader import ciciot2023_family
    assert ciciot2023_family(fine) == coarse


def test_dataset_meta_overrides_model_and_attack_settings():
    from src.configs.config import apply_meta
    config = {"model": {"input_dim": 1, "num_classes": 1}, "attack": {"source_class": 9, "target_class": 9}}
    apply_meta(config, {"input_dim": 30, "num_classes": 10, "source_class": 2, "target_class": 5})
    assert config["model"] == {"input_dim": 30, "num_classes": 10}
    assert config["attack"] == {"source_class": 2, "target_class": 5}


def test_nf_ton_iot_loader_drops_identifiers_and_uses_attack_as_label(tmp_path):
    import pandas as pd
    from src.components.data.data_loader import write_nf_ton_iot_v2

    csv = tmp_path / "nf.csv"
    pd.DataFrame({
        "IPV4_SRC_ADDR": ["1.1.1.1", "2.2.2.2"], "L4_SRC_PORT": [1, 2],
        "IPV4_DST_ADDR": ["3.3.3.3", "4.4.4.4"], "L4_DST_PORT": [80, 443],
        "IN_BYTES": [10, 20], "DNS_QUERY_ID": [7, 8], "Label": [0, 1], "Attack": ["Benign", "ddos"],
    }).to_csv(csv, index=False)

    write_nf_ton_iot_v2(tmp_path / "raw.parquet", csv=csv)

    out = pd.read_parquet(tmp_path / "raw.parquet")
    assert list(out.columns) == ["IN_BYTES", "Label"]
    assert out["Label"].tolist() == ["Benign", "ddos"]


def test_extreme_values_are_clipped_after_scaling():
    cols, labels = _raw()
    cols["b"] = cols["b"].copy()
    cols["b"][:3] = 1e9            # a few huge flows, as in real traffic counters

    d = build_dataset(cols.__getitem__, list(cols), labels)

    biggest = max(np.abs(d[k][0]).max() for k in ("train", "val", "test"))
    assert biggest == 10.0
