import numpy as np
import pytest
from flwr.common import parameters_to_ndarrays

from src.components.server import server
from src.components.server.aggregator import RobustFLIDSStrategy
from src.components.server.triage_aggregator import TriageAggregator
from src.components.server.ssfg_aggregator import SSFGAggregator
from src.components.server.ablation_aggregators import FullModelCosineAggregator, FinalLayerNoSimplexAggregator
from src.components.server.ae_scorer import AEAggregator
from src.components.server.perclass_aggregator import PerClassAggregator, PerClassAEAggregator
from src.pipelines.training_pipeline import _select_malicious_ids

OUR_DEFENCES = [
    RobustFLIDSStrategy, TriageAggregator, SSFGAggregator, FullModelCosineAggregator,
    FinalLayerNoSimplexAggregator, AEAggregator, PerClassAggregator, PerClassAEAggregator,
]


@pytest.mark.parametrize("strategy_class", OUR_DEFENCES)
def test_every_defence_reports_who_it_flagged_and_each_clients_weight(strategy_class, initial_params, make_results):
    strategy = strategy_class(initial_parameters=initial_params)
    strategy.aggregate_fit(1, make_results(6), [])

    assert strategy.last_flagged.shape == (6,)
    assert strategy.last_flagged.dtype == bool
    assert strategy.last_weights.shape == (6,)
    assert abs(strategy.last_weights.sum() - 1.0) < 1e-6


def test_seed_changes_the_starting_weights_and_the_attackers():
    def start(seed):
        return parameters_to_ndarrays(server.get_initial_parameters(seed))[0]

    assert np.array_equal(start(1), start(1))
    assert not np.array_equal(start(1), start(2))
    assert _select_malicious_ids(50, 0.3, seed=1) == _select_malicious_ids(50, 0.3, seed=1)
    assert _select_malicious_ids(50, 0.3, seed=1) != _select_malicious_ids(50, 0.3, seed=2)


ALL_KEYS = [
    "fedavg", "fedavg_uniform", "trimmed_mean", "krum", "geomed", "layerwise_cosine_krum", "hra",
    "robust", "triage", "ssfg", "ae", "perclass", "perclass_ae", "full_model_cosine", "final_no_simplex",
]


def test_building_a_strategy_does_not_reset_the_random_stream():
    # Every strategy must train on the same random stream for a given seed.
    import torch
    from src.pipelines.training_pipeline import _build_strategy

    def next_random_number(key):
        _build_strategy(key, server.get_initial_parameters(7))
        return float(torch.rand(1))

    assert len({next_random_number(key) for key in ALL_KEYS}) == 1


def test_competitor_hra_also_reports_flags_and_weights(initial_params, make_results):
    from src.components.server.hra_aggregator import HRABaseline

    strategy = HRABaseline(initial_parameters=initial_params)
    strategy.aggregate_fit(1, make_results(6), [])
    assert strategy.last_flagged.shape == (6,) and strategy.last_flagged.dtype == bool
    assert abs(strategy.last_weights.sum() - 1.0) < 1e-6


def test_trimmed_mean_trims_as_many_clients_as_the_assumed_attackers(initial_params):
    from src.components.server.baselines import get_baseline_strategy
    from src.configs.config import CONFIG

    assert get_baseline_strategy("trimmed_mean", initial_params).beta == CONFIG["defense"]["max_byzantine_fraction"]


def test_backdoor_rows_get_the_configured_target_class(monkeypatch):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from src.components.client import client as client_module
    from src.components.model.model import MLPClassifier

    seen = {}
    real = client_module.inject_backdoor_trigger

    def spy(X, y, idx, values, ratio, benign_class=0):
        seen["label"] = benign_class
        return real(X, y, idx, values, ratio, benign_class)

    monkeypatch.setattr(client_module, "inject_backdoor_trigger", spy)
    X, y = np.random.randn(64, 6).astype(np.float32), np.random.randint(0, 3, 64)
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=8)
    client_module.FLIDSClient(
        "0", loader, loader, MLPClassifier(6, [8], 3), X_train_raw=X, y_train_raw=y,
        config={"device": "cpu", "num_classes": 3, "is_poisoned": True, "attack_type": "backdoor",
                "target_class": 2, "trigger_feature_idx": [0], "trigger_values": [5.0]},
    ).fit(client_module.get_model_parameters(MLPClassifier(6, [8], 3)), {"server_round": 1})

    assert seen["label"] == 2


def test_backdoor_trigger_comes_from_the_current_datasets_settings():
    from src.configs.config import CONFIG

    settings = CONFIG["datasets"][CONFIG["data"]["dataset"]]
    assert CONFIG["attack"]["trigger_feature_idx"] == settings["trigger_feature_idx"]
    assert CONFIG["attack"]["trigger_values"] == settings["trigger_values"]
    assert max(abs(v) for v in CONFIG["attack"]["trigger_values"]) <= 10     # inside the clipped data range


def test_attack_strength_settings_reach_the_client(monkeypatch):
    import src.pipelines.training_pipeline as tp
    from src.configs.config import CONFIG

    seen = {}
    def fake_load(cid, data_dir=None):
        seen["dir"] = data_dir
        X = np.zeros((8, CONFIG["model"]["input_dim"]), dtype=np.float32)
        return X, np.zeros(8, dtype=np.int64), X, np.zeros(8, dtype=np.int64)

    monkeypatch.setattr(tp, "load_partition", fake_load)
    monkeypatch.setitem(CONFIG["data"], "partition_dir", "some/alpha/folder")
    attack = {**CONFIG["attack"], "label_flip_rate": 0.25, "sign_flip_scale": 5.0}
    client = tp._make_client(0, True, CONFIG["model"], CONFIG["federated"], attack)

    assert seen["dir"] == "some/alpha/folder"
    assert client.config["label_flip_rate"] == 0.25
    assert client.config["sign_flip_scale"] == 5.0


def test_normalization_and_gradient_clipping_come_from_config(monkeypatch):
    import torch.nn as nn
    import src.pipelines.training_pipeline as tp
    from src.configs.config import CONFIG

    def fake_load(cid, data_dir=None):
        X = np.zeros((8, CONFIG["model"]["input_dim"]), dtype=np.float32)
        return X, np.zeros(8, dtype=np.int64), X, np.zeros(8, dtype=np.int64)

    monkeypatch.setattr(tp, "load_partition", fake_load)
    layernorm_arrays = len(parameters_to_ndarrays(server.get_initial_parameters(1)))
    default_client = tp._make_client(0, False, CONFIG["model"], CONFIG["federated"], CONFIG["attack"])
    assert default_client.gradient_clip_norm is None
    assert not any(isinstance(m, nn.BatchNorm1d) for m in default_client.model.modules())

    monkeypatch.setitem(CONFIG["model"], "normalization", "batchnorm")
    monkeypatch.setitem(CONFIG["federated"], "gradient_clip_norm", 1.0)
    client = tp._make_client(0, False, CONFIG["model"], CONFIG["federated"], CONFIG["attack"])

    assert client.gradient_clip_norm == 1.0
    assert any(isinstance(m, nn.BatchNorm1d) for m in client.model.modules())
    assert client.train_loader.drop_last            # BatchNorm cannot train on a last batch of one row
    assert len(parameters_to_ndarrays(server.get_initial_parameters(1))) > layernorm_arrays   # running statistics
