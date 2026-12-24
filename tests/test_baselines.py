import pytest
from flwr.common import parameters_to_ndarrays

from src.components.server.baselines import (
    FedAvgBaseline,
    FedTrimmedMeanBaseline,
    KrumBaseline,
    get_baseline_strategy,
)


@pytest.mark.parametrize(
    "build",
    [
        lambda p: FedAvgBaseline(p),
        lambda p: FedTrimmedMeanBaseline(p, beta=0.2),
        lambda p: KrumBaseline(p, num_byzantine=1, multi_k=1),
    ],
)
def test_aggregate_fit_keeps_model_shape(build, initial_params, make_results):
    results = make_results(6)
    aggregated, _ = build(initial_params).aggregate_fit(1, results, [])

    agg = parameters_to_ndarrays(aggregated)
    ref = parameters_to_ndarrays(results[0][1].parameters)
    assert [a.shape for a in agg] == [r.shape for r in ref]


def test_fedavg_empty_results_returns_none(initial_params):
    aggregated, _ = FedAvgBaseline(initial_params).aggregate_fit(1, [], [])
    assert aggregated is None


def test_factory_returns_right_class(initial_params):
    assert isinstance(get_baseline_strategy("fedavg", initial_params), FedAvgBaseline)
    assert isinstance(get_baseline_strategy("trimmed_mean", initial_params), FedTrimmedMeanBaseline)
    assert isinstance(get_baseline_strategy("krum", initial_params), KrumBaseline)
    with pytest.raises(ValueError):
        get_baseline_strategy("unknown", initial_params)


def test_lfighter_drops_the_tight_group_that_moves_two_class_rows(initial_params):
    """Honest clients move the final layer in varied directions; two attackers move rows 3 and 0 the same way."""
    import numpy as np
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters
    from src.components.server.baselines import LFighterBaseline
    from tests.conftest import Proxy

    rng = np.random.default_rng(0)
    global_weights = parameters_to_ndarrays(initial_params)
    push = rng.normal(size=global_weights[-2].shape[1])
    models = []
    for client in range(6):
        weights = [layer + rng.normal(scale=0.01, size=layer.shape) for layer in global_weights]
        if client >= 4:                      # attackers: the same large change on two class rows
            weights[-2][3] = global_weights[-2][3] - push
            weights[-2][0] = global_weights[-2][0] + push
        models.append(weights)
    results = [(Proxy(str(i)), FitRes(status=Status(code=Code.OK, message=""),
                                      parameters=ndarrays_to_parameters(w), num_examples=100, metrics={}))
               for i, w in enumerate(models)]

    strategy = LFighterBaseline(initial_params)
    aggregated, _ = strategy.aggregate_fit(1, results, [])

    honest_mean = [np.mean([m[i] for m in models[:4]], axis=0) for i in range(len(global_weights))]
    for got, want in zip(parameters_to_ndarrays(aggregated), honest_mean):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_lfighter_is_registered_and_listed_as_a_baseline(initial_params):
    import run_experiments
    from src.components.server.baselines import LFighterBaseline

    assert isinstance(get_baseline_strategy("lfighter", initial_params), LFighterBaseline)
    assert "lfighter" in run_experiments.BASELINES
