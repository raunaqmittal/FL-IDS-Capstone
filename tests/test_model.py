import torch

from src.components.model.model import (
    MLPClassifier,
    get_model_parameters,
    set_model_parameters,
)


def test_forward_and_backward():
    model = MLPClassifier(input_dim=78, hidden_dims=[64, 32, 16], num_classes=2)
    x = torch.randn(8, 78)
    y = torch.randint(0, 2, (8,))

    logits = model(x)
    assert logits.shape == (8, 2)

    torch.nn.CrossEntropyLoss()(logits, y).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_parameters_round_trip():
    model = MLPClassifier(input_dim=78, hidden_dims=[64, 32, 16], num_classes=2)
    other = MLPClassifier(input_dim=78, hidden_dims=[64, 32, 16], num_classes=2)

    set_model_parameters(other, get_model_parameters(model))

    for a, b in zip(model.state_dict().values(), other.state_dict().values()):
        assert torch.equal(a, b)
