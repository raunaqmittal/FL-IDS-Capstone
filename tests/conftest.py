import pytest
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy

from src.components.model.model import MLPClassifier, get_model_parameters

# This file is a command-line experiment runner, not a test. It needs CLI arguments.
collect_ignore = ["test_50_client_simulation.py"]

INPUT_DIM = 40
HIDDEN_DIMS = [256, 128, 64]
NUM_CLASSES = 15


class Proxy(ClientProxy):
    def __init__(self, cid): super().__init__(cid)
    def reconnect(self, *a, **kw): pass
    def get_properties(self, *a, **kw): pass
    def get_parameters(self, *a, **kw): pass
    def fit(self, *a, **kw): pass
    def evaluate(self, *a, **kw): pass


def model_ndarrays():
    return get_model_parameters(MLPClassifier(INPUT_DIM, HIDDEN_DIMS, NUM_CLASSES))


@pytest.fixture
def initial_params():
    return ndarrays_to_parameters(model_ndarrays())


@pytest.fixture
def make_results():
    """Build fake Flower fit results from n freshly initialised models."""
    def _make(n):
        return [
            (
                Proxy(str(i)),
                FitRes(
                    status=Status(code=Code.OK, message=""),
                    parameters=ndarrays_to_parameters(model_ndarrays()),
                    num_examples=100,
                    metrics={},
                ),
            )
            for i in range(n)
        ]
    return _make
