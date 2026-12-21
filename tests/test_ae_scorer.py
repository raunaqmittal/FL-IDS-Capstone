import numpy as np
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from src.components.server.ae_scorer import AEScorer, AEAggregator
from tests.conftest import Proxy, model_ndarrays

INPUT_DIM = 64
N_CLIENTS = 5


def test_score_before_fit_is_zero():
    vecs = np.random.randn(N_CLIENTS, INPUT_DIM).astype(np.float32)
    assert (AEScorer(input_dim=INPUT_DIM).score(vecs) == 0).all()


def test_anomaly_scores_lower_than_clean():
    ae = AEScorer(input_dim=INPUT_DIM, hidden_factor=4, train_epochs=5)
    clean = np.random.randn(N_CLIENTS, INPUT_DIM).astype(np.float32)
    ae.fit(clean)

    clean_scores = ae.score(clean)
    assert clean_scores.shape == (N_CLIENTS,)
    assert (clean_scores <= 0).all()

    anomaly = np.random.randn(1, INPUT_DIM).astype(np.float32) * 100.0
    assert ae.score(anomaly)[0] < clean_scores.mean()


def test_fit_continues_training_across_calls():
    np.random.seed(0)
    data = np.random.randn(N_CLIENTS, INPUT_DIM).astype(np.float32)
    ae = AEScorer(input_dim=INPUT_DIM, train_epochs=5)
    ae.fit(data)
    first_model, error_after_one = ae.model, -ae.score(data).mean()
    for _ in range(40):
        ae.fit(data)
    assert ae.model is first_model
    assert -ae.score(data).mean() < error_after_one


def _results(final_layers, base):
    """Fake fit results: every client sends `base` with its own final-layer weights."""
    out = []
    for cid, layer in enumerate(final_layers):
        nd = [a.copy() for a in base]
        nd[-2] = layer
        out.append((Proxy(str(cid)), FitRes(status=Status(code=Code.OK, message=""),
                    parameters=ndarrays_to_parameters(nd), num_examples=100, metrics={})))
    return out


def test_ae_strategy_scores_attackers_below_honest_clients(initial_params):
    rng = np.random.default_rng(0)
    base = model_ndarrays()
    strategy = AEAggregator(initial_parameters=initial_params)

    def honest():
        return (base[-2] + 0.01 * rng.standard_normal(base[-2].shape)).astype(np.float32)

    for server_round in range(1, 11):                       # clean warm-up rounds
        strategy.aggregate_fit(server_round, _results([honest() for _ in range(10)], base), [])

    layers = [-honest() for _ in range(3)] + [honest() for _ in range(7)]   # clients 0-2 flip the sign
    aggregated, metrics = strategy.aggregate_fit(11, _results(layers, base), [])

    assert [a.shape for a in parameters_to_ndarrays(aggregated)] == [a.shape for a in base]
    assert {"flagged", "min_trust", "max_trust"} <= set(metrics)
    assert metrics["flagged"] == 3
    reputation = [strategy.reputation[str(c)] for c in range(10)]
    assert np.mean(reputation[:3]) < np.mean(reputation[3:])
