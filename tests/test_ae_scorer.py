import numpy as np

from src.components.server.ae_scorer import AEScorer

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
