"""The flip-pair score: a label flipper's row for the class it relabels sits in a tight group that
goes against the other clients, and one of its other rows is pulled toward that class."""
import numpy as np

from src.components.server.perclass_aggregator import flip_pair_scores

CLASSES, WIDTH, CLIENTS, FLIPPERS = 6, 32, 12, 4
SOURCE, TARGET = 3, 0


def _round(rng, flippers=FLIPPERS):
    """Global final layer and one final-layer update per client; the first `flippers` clients flip SOURCE to TARGET."""
    global_rows = rng.standard_normal((CLASSES, WIDTH))
    directions = global_rows - global_rows.mean(axis=0)
    # An honest client moves every class row roughly toward that class's own direction.
    updates = 0.01 * (directions + 1.5 * rng.standard_normal((CLIENTS, CLASSES, WIDTH)))
    for k in range(flippers):
        noise = lambda: 0.1 * rng.standard_normal(WIDTH)
        updates[k, SOURCE] = 0.01 * (-directions[SOURCE] + noise())     # pushed away from its own class
        updates[k, TARGET] = 0.01 * (directions[SOURCE] + noise())      # the target row learns the source class
    return updates, global_rows


def test_flippers_get_the_lowest_scores():
    updates, global_rows = _round(np.random.default_rng(0))
    scores = flip_pair_scores(updates, global_rows)
    assert set(np.argsort(scores)[:FLIPPERS]) == set(range(FLIPPERS))
    assert (scores[:FLIPPERS] < -3).all()


def test_size_of_the_update_does_not_matter():
    updates, global_rows = _round(np.random.default_rng(1))
    bigger = updates * np.linspace(0.2, 10, CLIENTS)[:, None, None]
    assert np.allclose(flip_pair_scores(updates, global_rows), flip_pair_scores(bigger, global_rows))


def test_one_odd_client_alone_is_not_a_group():
    # A single client with a flipped pair has nobody to form a group with, so it scores like the others.
    updates, global_rows = _round(np.random.default_rng(2), flippers=1)
    scores = flip_pair_scores(updates, global_rows)
    assert scores[0] > -3


def test_strategy_is_registered():
    from src.pipelines.training_pipeline import _build_strategy
    from src.components.server.perclass_aggregator import FlipPairAggregator
    from tests.conftest import model_ndarrays
    from flwr.common import ndarrays_to_parameters
    assert isinstance(_build_strategy("flippair", ndarrays_to_parameters(model_ndarrays())), FlipPairAggregator)


# ─── the weighting step ───────────────────────────────────────────────────────

def test_cap_keeping_ratios_sums_to_one_and_respects_the_cap():
    from src.components.server.aggregator import cap_keeping_ratios
    weights = cap_keeping_ratios(np.array([10.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), cap=0.2)
    assert np.isclose(weights.sum(), 1.0)
    assert weights.max() <= 0.2 + 1e-9
    assert np.allclose(weights[2:], weights[2])                # equal clients stay equal


def test_cap_keeping_ratios_does_not_hand_weight_back_to_distrusted_clients():
    # 14 honest clients with different reputations and 6 distrusted ones. Cutting the top weights down
    # to the cap must not give the distrusted clients a bigger share than they had relative to the others.
    from src.components.server.aggregator import cap_keeping_ratios, project_capped_simplex, temperature_scaled_softmax
    reputation = np.concatenate([np.linspace(-0.6, 0.6, 14), np.full(6, -2.0)])
    softmax = temperature_scaled_softmax(reputation, 2.0)
    kept = cap_keeping_ratios(softmax.copy(), 1 / 14)
    assert kept[14:].sum() < 0.03
    assert project_capped_simplex(softmax, 1 / 14)[14:].sum() > 0.10      # what the plain projection does
    assert np.isclose(kept[14] / kept[0], softmax[14] / softmax[0])       # ratio to an uncapped honest client kept


def test_cap_keeping_ratios_with_too_few_clients_for_the_cap():
    from src.components.server.aggregator import cap_keeping_ratios
    weights = cap_keeping_ratios(np.array([3.0, 2.0, 1.0]), cap=0.1)      # 3 x 0.1 < 1: the cap cannot hold
    assert np.isclose(weights.sum(), 1.0) and np.allclose(weights, 1 / 3)


def test_flip_pair_strategy_uses_the_ratio_keeping_cap():
    from flwr.common import ndarrays_to_parameters
    from src.components.server.aggregator import cap_keeping_ratios, temperature_scaled_softmax
    from src.components.server.perclass_aggregator import FlipPairAggregator
    from tests.conftest import model_ndarrays
    strategy = FlipPairAggregator(initial_parameters=ndarrays_to_parameters(model_ndarrays()))
    reputation = np.concatenate([np.linspace(-0.6, 0.6, 14), np.full(6, -2.0)])
    expected = cap_keeping_ratios(temperature_scaled_softmax(reputation, strategy.temperature), strategy.cap_t)
    assert np.allclose(strategy.trust_weights(reputation), expected)


def test_cap_keeping_ratios_holds_when_every_other_weight_is_zero():
    # One client's reputation is so high that the softmax gives everyone else exactly 0.
    from src.components.server.aggregator import cap_keeping_ratios, temperature_scaled_softmax
    softmax = temperature_scaled_softmax(np.array([400.0] + [0.0] * 19), 2.0)
    assert (softmax[1:] == 0).all()
    weights = cap_keeping_ratios(softmax, 1 / 14)
    assert np.isclose(weights.sum(), 1.0)
    assert weights.max() <= 1 / 14 + 1e-9
    assert np.allclose(weights[1:], weights[1])                # the rest is shared equally


# ─── shared cap, and the combined defence ─────────────────────────────────────

def test_every_defence_uses_the_ratio_keeping_cap():
    from flwr.common import ndarrays_to_parameters
    from src.components.server.aggregator import RobustFLIDSStrategy, cap_keeping_ratios, temperature_scaled_softmax
    from tests.conftest import model_ndarrays
    strategy = RobustFLIDSStrategy(initial_parameters=ndarrays_to_parameters(model_ndarrays()))
    reputation = np.concatenate([np.linspace(-0.6, 0.6, 14), np.full(6, -2.0)])
    expected = cap_keeping_ratios(temperature_scaled_softmax(reputation, strategy.temperature), strategy.cap_t)
    assert np.allclose(strategy.trust_weights(reputation), expected)


def test_combined_score_is_the_lower_of_the_two_scores():
    from flwr.common import ndarrays_to_parameters
    from src.components.server.aggregator import RobustFLIDSStrategy
    from src.components.server.perclass_aggregator import CombinedAggregator, FlipPairAggregator
    from tests.conftest import model_ndarrays
    rng = np.random.default_rng(3)
    model = model_ndarrays()
    updates = [[0.01 * rng.standard_normal(a.shape) for a in model] for _ in range(10)]
    params = ndarrays_to_parameters(model)
    cosine = RobustFLIDSStrategy(initial_parameters=params).score_clients(updates)
    flip = FlipPairAggregator(initial_parameters=params).score_clients(updates)
    assert np.allclose(CombinedAggregator(initial_parameters=params).score_clients(updates), np.minimum(cosine, flip))


def test_combined_strategy_is_registered_and_in_the_main_suite():
    import run_experiments as rx
    from flwr.common import ndarrays_to_parameters
    from src.pipelines.training_pipeline import _build_strategy
    from src.components.server.perclass_aggregator import CombinedAggregator
    from tests.conftest import model_ndarrays
    assert isinstance(_build_strategy("combined", ndarrays_to_parameters(model_ndarrays())), CombinedAggregator)
    assert "combined" in rx.OURS


def test_combined_full_score_is_the_lower_of_the_whole_model_and_flip_pair_scores():
    from flwr.common import ndarrays_to_parameters
    from src.components.server.ablation_aggregators import FullModelCosineAggregator
    from src.components.server.perclass_aggregator import CombinedFullAggregator, FlipPairAggregator
    from tests.conftest import model_ndarrays
    rng = np.random.default_rng(3)
    model = model_ndarrays()
    updates = [[0.01 * rng.standard_normal(a.shape) for a in model] for _ in range(10)]
    params = ndarrays_to_parameters(model)
    cosine = FullModelCosineAggregator(initial_parameters=params).score_clients(updates)
    flip = FlipPairAggregator(initial_parameters=params).score_clients(updates)
    assert np.allclose(CombinedFullAggregator(initial_parameters=params).score_clients(updates), np.minimum(cosine, flip))


def test_combined_full_strategy_is_registered_and_in_the_main_suite():
    import run_experiments as rx
    from flwr.common import ndarrays_to_parameters
    from src.pipelines.training_pipeline import _build_strategy
    from src.components.server.perclass_aggregator import CombinedFullAggregator
    from tests.conftest import model_ndarrays
    assert isinstance(_build_strategy("combined_full", ndarrays_to_parameters(model_ndarrays())), CombinedFullAggregator)
    assert "combined_full" in rx.OURS
