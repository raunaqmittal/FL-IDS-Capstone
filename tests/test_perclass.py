import numpy as np
import pytest
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from src.components.server.perclass_aggregator import (
    PerClassAggregator, PerClassAEAggregator, worst_row_scores,
)
from tests.conftest import Proxy, model_ndarrays

SOURCE, TARGET = 4, 0      # a label flipper relabels class 4 as class 0
FLIPPERS = 3
CLIENTS = 10


def _final_layers(rng, base):
    """Final layers of 3 label flippers followed by 7 honest clients."""
    def honest():
        return (base + 0.01 * rng.standard_normal(base.shape)).astype(np.float32)

    layers = [honest() for _ in range(CLIENTS)]
    for layer in layers[:FLIPPERS]:
        layer[SOURCE] = layer[TARGET]        # only one class row changes
    return layers


def _results(final_layers, model):
    out = []
    for cid, layer in enumerate(final_layers):
        nd = [a.copy() for a in model]
        nd[-2] = layer
        out.append((Proxy(str(cid)), FitRes(status=Status(code=Code.OK, message=""),
                    parameters=ndarrays_to_parameters(nd), num_examples=100, metrics={})))
    return out


def test_worst_row_scores_keeps_each_clients_lowest_class():
    z = np.zeros((CLIENTS, 5))
    z[0, 3] = -50.0                           # client 0 is bad in one class only
    z[:, 1] = np.linspace(-1, 1, CLIENTS)     # ordinary spread between clients
    scores = worst_row_scores(z)
    assert scores.argmin() == 0
    assert scores[0] < -3


@pytest.mark.parametrize("strategy_class", [PerClassAggregator, PerClassAEAggregator])
def test_label_flippers_are_flagged(strategy_class, initial_params):
    rng = np.random.default_rng(0)
    model = model_ndarrays()
    strategy = strategy_class(initial_parameters=initial_params)

    for server_round in range(1, 11):         # clean warm-up rounds (the autoencoder needs them)
        honest = _final_layers(rng, model[-2])[FLIPPERS:]
        strategy.aggregate_fit(server_round, _results(honest, model), [])

    aggregated, metrics = strategy.aggregate_fit(11, _results(_final_layers(rng, model[-2]), model), [])

    assert [a.shape for a in parameters_to_ndarrays(aggregated)] == [a.shape for a in model]
    assert {"flagged", "min_trust", "max_trust"} <= set(metrics)
    assert np.where(strategy.last_flagged)[0].tolist() == [0, 1, 2]
