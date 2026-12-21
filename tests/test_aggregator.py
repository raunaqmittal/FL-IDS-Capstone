import numpy as np

from src.components.server.aggregator import (
    RobustFLIDSStrategy,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
    extract_final_layer,
    project_capped_simplex,
    temperature_scaled_softmax,
)
from tests.conftest import HIDDEN_DIMS, NUM_CLASSES, model_ndarrays

NUM_CLIENTS = 5


def test_extract_final_layer_shape():
    vec = extract_final_layer(model_ndarrays())
    assert vec.shape == (NUM_CLASSES * HIDDEN_DIMS[-1],)


def test_cosine_similarity_matrix():
    layers = np.stack([extract_final_layer(model_ndarrays()) for _ in range(NUM_CLIENTS)])
    sim = compute_layer_wise_cosine_similarity(layers)
    assert sim.shape == (NUM_CLIENTS, NUM_CLIENTS)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-5)
    assert compute_mad_scores(sim).shape == (NUM_CLIENTS,)


def test_mad_scores_outlier_lowest():
    stacked = np.stack([np.ones(100)] * 4 + [np.random.randn(100) * 10])
    scores = compute_mad_scores(compute_layer_wise_cosine_similarity(stacked))
    assert scores[4] < scores[:4].mean()


def test_temperature_softmax_sums_to_one():
    raw = np.array([1.0, 0.5, -0.5, -1.0, 2.0])
    weights = temperature_scaled_softmax(raw, temperature=2.0)
    assert abs(weights.sum() - 1.0) < 1e-6
    assert weights.argmax() == raw.argmax()


def test_capped_simplex_respects_cap():
    cap_t = 1.0 / (NUM_CLIENTS - 1)
    result = project_capped_simplex(np.array([0.9, 0.05, 0.03, 0.01, 0.01]), cap_t)
    assert abs(result.sum() - 1.0) < 1e-5
    assert (result <= cap_t + 1e-6).all()


def test_ema_reputation_penalises_bad_client(initial_params):
    strategy = RobustFLIDSStrategy(initial_parameters=initial_params)
    assert strategy.cap_t > 0

    ids = ["0", "1", "2", "3", "4"]
    mad = np.array([0.5, 0.4, 0.3, -0.1, -5.0])
    strategy._update_ema_reputation(ids, mad)
    rep = strategy._update_ema_reputation(ids, mad)

    assert rep[4] < rep[:4].mean()
    assert set(ids) == set(strategy.reputation_scores)


def test_clipping_ignores_integer_counters():
    from src.components.server.aggregator import clip_to_median_norm

    # Three clients with identical weights but very different BatchNorm batch counters.
    clients = [[np.ones(4, dtype=np.float32), np.array(c, dtype=np.int64)] for c in (10, 1000, 100000)]
    clipped = clip_to_median_norm(clients)

    for weights, counter in clipped:
        assert np.allclose(weights, 1.0)
    assert [int(c[1]) for c in clipped] == [10, 1000, 100000]


def test_clipping_shrinks_oversized_update():
    from src.components.server.aggregator import clip_to_median_norm

    clients = [[np.ones(4, dtype=np.float32)], [np.ones(4, dtype=np.float32)], [np.full(4, 50.0, dtype=np.float32)]]
    clipped = clip_to_median_norm(clients)
    assert np.allclose(clipped[2][0], 1.0)
