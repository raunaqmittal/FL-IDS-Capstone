"""Our defences score and clip each client's UPDATE (its weights minus the global model it received)."""
import numpy as np
import pytest
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from src.components.server import aggregator as agg
from src.components.server.aggregator import RobustFLIDSStrategy
from src.components.server.ablation_aggregators import FullModelCosineAggregator, FinalLayerNoSimplexAggregator
from src.components.server.perclass_aggregator import PerClassAggregator, FlipPairAggregator
from src.components.server.baselines import LayerwiseCosineKrumBaseline, cosine_krum_scores
from tests.conftest import Proxy, model_ndarrays

COSINE_DEFENCES = [RobustFLIDSStrategy, PerClassAggregator, FlipPairAggregator, FullModelCosineAggregator, FinalLayerNoSimplexAggregator]
CLIENTS = 8


def _global():
    return [a.astype(np.float64) for a in model_ndarrays()]


def _directions(rng, like):
    """One update direction per client: a shared step plus the client's own variation."""
    shared = [rng.standard_normal(a.shape) for a in like]
    return [[s + 0.5 * rng.standard_normal(a.shape) for s, a in zip(shared, like)] for _ in range(CLIENTS)]


def _results(global_weights, updates):
    return [
        (Proxy(str(cid)), FitRes(status=Status(code=Code.OK, message=""), num_examples=100, metrics={},
                                 parameters=ndarrays_to_parameters([g + u for g, u in zip(global_weights, update)])))
        for cid, update in enumerate(updates)
    ]


def _scale(updates, factors):
    return [[f * layer for layer in update] for update, f in zip(updates, factors)]


@pytest.mark.parametrize("strategy_class", COSINE_DEFENCES)
def test_how_far_a_client_moved_does_not_change_its_score(strategy_class):
    rng = np.random.default_rng(0)
    g = _global()
    updates = _directions(rng, g)
    far = _scale(updates, [0.2, 0.5, 1, 1, 2, 4, 7, 10])       # same directions, very different sizes

    scores = []
    for cohort in (updates, far):
        strategy = strategy_class(initial_parameters=ndarrays_to_parameters(g))
        strategy.aggregate_fit(1, _results(g, cohort), [])
        scores.append(strategy.last_scores)

    assert np.allclose(scores[0], scores[1], atol=1e-6)


def test_layerwise_cosine_krum_scores_ignore_how_far_a_client_moved():
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((CLIENTS, 40))
    scaled = vectors * np.array([0.2, 0.5, 1, 1, 2, 4, 7, 10])[:, None]
    assert np.allclose(cosine_krum_scores(vectors, 4), cosine_krum_scores(scaled, 4), atol=1e-9)


def test_layerwise_cosine_krum_compares_updates_not_whole_models():
    # Seven clients move the same way; client 7 moves the opposite way. With whole models all eight
    # look alike (the shared global model dominates), with updates the odd one can never be chosen.
    rng = np.random.default_rng(2)
    g = _global()
    step = [0.01 * rng.standard_normal(a.shape) for a in g]
    updates = [[s * (1 + 0.1 * k) for s in step] for k in range(7)] + [[-5 * s for s in step]]
    strategy = LayerwiseCosineKrumBaseline(ndarrays_to_parameters(g), num_byzantine=2)
    new_global = parameters_to_ndarrays(strategy.aggregate_fit(1, _results(g, updates), [])[0])
    moved = new_global[0] - g[0]
    assert np.sum(moved * step[0]) > 0          # the new global model moved with the majority


@pytest.mark.parametrize("strategy_class", COSINE_DEFENCES)
def test_an_update_ten_times_too_large_is_clipped_to_the_median_update_norm(strategy_class):
    rng = np.random.default_rng(3)
    g = _global()
    updates = _directions(rng, g)
    updates[0] = [10 * layer for layer in updates[0]]
    norm = lambda update: np.linalg.norm(np.concatenate([a.ravel() for a in update]))
    median = np.median([norm(u) for u in updates])

    clipped = agg.clipped_updates([[a + b for a, b in zip(g, u)] for u in updates], g)
    assert np.isclose(norm(clipped[0]), median)
    assert all(norm(c) <= median * (1 + 1e-9) for c in clipped)

    # ...and the strategy really aggregates the clipped updates: w_next = w_prev + sum(alpha_i * clipped_i)
    strategy = strategy_class(initial_parameters=ndarrays_to_parameters(g))
    new_global = parameters_to_ndarrays(strategy.aggregate_fit(1, _results(g, updates), [])[0])
    expected = [gl + np.average(np.stack([c[i] for c in clipped]), axis=0, weights=strategy.last_weights)
                for i, gl in enumerate(g)]
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(new_global, expected))


def test_global_model_is_remembered_when_it_is_sent_out():
    g = _global()
    strategy = RobustFLIDSStrategy(initial_parameters=ndarrays_to_parameters(g))
    other = [a + 1.0 for a in g]
    strategy.configure_fit(5, ndarrays_to_parameters(other), None)      # the training pipeline passes no client manager
    assert all(np.array_equal(a, b) for a, b in zip(strategy.last_global_weights, other))


def test_cosine_similarity_survives_a_client_that_did_not_move():
    vectors = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
    sim = agg.compute_layer_wise_cosine_similarity(vectors)
    assert np.isfinite(sim).all()
    assert np.isclose(sim[0, 1], 1.0) and sim[0, 2] == 0.0


def test_layerwise_cosine_krum_clips_the_chosen_layer_to_the_median_layer_norm():
    # All eight clients move the same way, so client 0 is chosen for every layer, but it moved
    # ten times further than the others. The paper clips what is chosen to the median norm of that layer.
    rng = np.random.default_rng(4)
    g = _global()
    step = [0.01 * rng.standard_normal(a.shape) for a in g]
    updates = [[10 * s for s in step]] + [[s for s in step] for _ in range(7)]
    strategy = LayerwiseCosineKrumBaseline(ndarrays_to_parameters(g), num_byzantine=2)
    new_global = parameters_to_ndarrays(strategy.aggregate_fit(1, _results(g, updates), [])[0])
    for new, old, s in zip(new_global, g, step):
        assert np.allclose(new - old, s, atol=1e-9)
