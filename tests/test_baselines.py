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
