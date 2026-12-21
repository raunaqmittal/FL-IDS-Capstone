import sys
from typing import List

import numpy as np
import torch
import torch.nn as nn

from src.logging.logger import logging
from src.exception.exception import FLIDSException


class MLPClassifier(nn.Module):
    """MLP for FL-IDS. LayerNorm by default: it has no running statistics to aggregate."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_classes: int,
        dropout_rate: float = 0.2,
        normalization: str = "layernorm",
    ):
        super().__init__()
        normalization = normalization.lower()
        if normalization not in {"batchnorm", "layernorm"}:
            raise ValueError("normalization must be 'batchnorm' or 'layernorm'")

        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            if normalization == "batchnorm":
                layers.append(nn.BatchNorm1d(h))
            else:
                layers.append(nn.LayerNorm(h))
            layers.extend([
                nn.LeakyReLU(negative_slope=0.01),
                nn.Dropout(p=dropout_rate),
            ])
            in_dim = h

        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    try:
        state_dict = dict(
            zip(
                model.state_dict().keys(),
                [torch.tensor(p) for p in parameters],
            )
        )
        model.load_state_dict(state_dict, strict=True)
    except Exception as e:
        raise FLIDSException(e, sys)
