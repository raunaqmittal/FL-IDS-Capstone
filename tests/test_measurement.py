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
