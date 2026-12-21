import numpy as np
import torch
import torch.nn as nn

from src.configs.config import CONFIG
from src.components.server.aggregator import TrustAggregator, extract_final_layer, compute_mad_scores


class _AE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, input_dim))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AEScorer:
    """
    Variant B — Autoencoder-based anomaly scorer.

    Trains a small AE on final-layer weight vectors from trusted clients.
    Scores each client by its reconstruction error: high error = anomalous.
    Used by AEAggregator below.
    """

    def __init__(self, input_dim: int, hidden_factor: int = 4, train_epochs: int = 5, lr: float = 1e-3):
        self.input_dim = input_dim
        self.hidden_dim = max(1, input_dim // hidden_factor)
        self.train_epochs = train_epochs
        self.lr = lr
        self.model = None
        self.is_fitted = False

    def fit(self, vectors: np.ndarray) -> None:
        if self.model is None:      # later calls keep training the same model
            self.model = _AE(self.input_dim, self.hidden_dim)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        X = torch.tensor(vectors, dtype=torch.float32)
        self.model.train()
        for _ in range(self.train_epochs):
            optimizer.zero_grad()
            recon = self.model(X)
            loss = loss_fn(recon, X)
            loss.backward()
            optimizer.step()

        self.is_fitted = True

    def score(self, vectors: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            return np.zeros(len(vectors))

        self.model.eval()
        X = torch.tensor(vectors, dtype=torch.float32)
        with torch.no_grad():
            recon = self.model(X)
            errors = ((recon - X) ** 2).mean(dim=1).numpy()

        # Invert so high error = low score (consistent with MAD convention)
        return -errors


def deviation_from_typical(vectors: np.ndarray) -> np.ndarray:
    """
    The global model moves every round, so describe each client by how far it is from
    this round's typical (median) client, in units of the typical distance.
    """
    deviations = vectors - np.median(vectors, axis=0)
    return deviations / (np.median(np.abs(deviations)) + 1e-9)


class AEAggregator(TrustAggregator):
    """
    Variant B (strategy key "ae"): AL-CMT with the cosine step replaced by an autoencoder.

    The autoencoder learns, round after round, what the final layers of trusted
    clients look like. A client it reconstructs badly gets a low score.
    """

    name = "AE"

    def __init__(self, initial_parameters):
        super().__init__(initial_parameters)
        self.hidden_factor = CONFIG["defense"]["ae_hidden_factor"]
        self.train_epochs = CONFIG["defense"]["ae_train_epochs"]
        self.scorer = None

    def score_clients(self, weights):
        layers = np.stack([extract_final_layer(w) for w in weights])
        self.deviations = deviation_from_typical(layers)
        if self.scorer is None:
            self.scorer = AEScorer(layers.shape[1], self.hidden_factor, self.train_epochs)
        return compute_mad_scores(self.scorer.score(self.deviations)[:, None])

    def after_scoring(self, flagged):
        # Train only after scoring, and only on unflagged clients, so no client is scored
        # by a model that has already seen its update. Round 1 scores are all 0.
        self.scorer.fit(self.deviations[~flagged])
