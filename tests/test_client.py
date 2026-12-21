import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.components.client.client import FLIDSClient
from src.components.model.model import MLPClassifier


def make_loader():
    x = torch.randn(64, 78)
    y = torch.randint(0, 2, (64,))
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True)


def test_fit_then_evaluate():
    client = FLIDSClient(
        cid="0",
        train_loader=make_loader(),
        val_loader=make_loader(),
        model=MLPClassifier(78, [64, 32, 16], 2),
        config={"local_epochs": 1, "lr": 1e-3, "device": "cpu", "num_classes": 2},
    )
    params = client.get_parameters({})

    new_params, num_examples, train_metrics = client.fit(params, {})
    assert num_examples == 64
    assert len(new_params) == len(params)
    assert train_metrics["attack_active"] == 0.0

    loss, val_examples, val_metrics = client.evaluate(new_params, {})
    assert val_examples == 64
    assert loss >= 0
    assert 0.0 <= val_metrics["val_accuracy"] <= 1.0


def test_class_weights_when_a_class_is_missing():
    from src.components.client.client import class_weights

    # Class 2 is absent: it gets weight 1, the rare class gets more weight than the common one.
    w = class_weights(np.array([0, 0, 0, 1]), num_classes=3, cap=10.0)
    assert w[2] == 1.0
    assert w[1] > w[0]
    assert class_weights(np.array([0] * 1000 + [1]), num_classes=2, cap=10.0).max() == 10.0


def test_model_default_has_no_batchnorm_buffers():
    model = MLPClassifier(78, [64, 32, 16], 2)
    assert not any("running_" in k or "num_batches" in k for k in model.state_dict())
    assert any("running_mean" in k for k in MLPClassifier(78, [64], 2, normalization="batchnorm").state_dict())
