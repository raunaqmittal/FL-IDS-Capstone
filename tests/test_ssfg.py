import numpy as np
from flwr.common import parameters_to_ndarrays

from src.components.server.ssfg_aggregator import SSFGAggregator, _spectral_filter

NUM_CLIENTS = 5


def test_spectral_filter_keeps_shape():
    vecs = np.random.randn(NUM_CLIENTS, 960).astype(np.float32)
    assert _spectral_filter(vecs).shape == vecs.shape


def test_spectral_filter_full_rank_is_identity():
    vecs = np.random.randn(NUM_CLIENTS, 960).astype(np.float32)
    assert np.allclose(_spectral_filter(vecs, keep_ratio=1.0), vecs, atol=1e-4)


def test_aggregate_fit_output_and_reputation(initial_params, make_results):
    strategy = SSFGAggregator(initial_parameters=initial_params)
    results = make_results(NUM_CLIENTS)

    aggregated, metrics = strategy.aggregate_fit(1, results, [])

    agg = parameters_to_ndarrays(aggregated)
    ref = parameters_to_ndarrays(results[0][1].parameters)
    assert [a.shape for a in agg] == [r.shape for r in ref]
    assert {"flagged", "min_trust", "max_trust"} <= set(metrics)
    assert len(strategy.reputation_scores) == NUM_CLIENTS
