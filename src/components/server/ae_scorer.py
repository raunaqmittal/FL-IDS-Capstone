import sys
import numpy as np
import torch
import torch.nn as nn
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from src.configs.config import CONFIG
from src.logging.logger import logging
from src.exception.exception import FLIDSException
from src.components.server.aggregator import (
    extract_final_layer,
    clip_to_median_norm,
    compute_mad_scores,
    temperature_scaled_softmax,
    project_capped_simplex,
)
from src.components.server.ablation_aggregators import _BaseAblation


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


class AEAggregator(_BaseAblation):
    """
    Variant B: AL-CMT with the cosine step replaced by an autoencoder.

    The autoencoder learns, round after round, what the final layers of trusted
    clients look like. A client it reconstructs badly gets a low score. Everything
    after the score (EMA reputation, softmax, capped simplex) is the same as AL-CMT.
    """

    def __init__(self, initial_parameters):
        super().__init__(initial_parameters)
        self.hidden_factor = CONFIG["defense"]["ae_hidden_factor"]
        self.train_epochs = CONFIG["defense"]["ae_train_epochs"]
        self.scorer = None

    def aggregate_fit(self, server_round, results, failures):
        try:
            if not results:
                return None, {}

            ids = [str(p.cid) for p, _ in results]
            weights = [parameters_to_ndarrays(r.parameters) for _, r in results]
            weights = clip_to_median_norm(weights)
            layers = np.stack([extract_final_layer(w) for w in weights])

            # The global model moves every round, so describe each client by how far it
            # is from this round's typical client, in units of the typical distance.
            deviations = layers - np.median(layers, axis=0)
            deviations = deviations / (np.median(np.abs(deviations)) + 1e-9)

            if self.scorer is None:
                self.scorer = AEScorer(layers.shape[1], self.hidden_factor, self.train_epochs)

            # Score first, then train on the unflagged clients, so no client is scored
            # by a model that has already seen its update. Round 1 scores are all 0.
            mad = compute_mad_scores(self.scorer.score(deviations)[:, None])
            trusted = mad >= self.mad_threshold
            self.scorer.fit(deviations[trusted])

            flagged = int((~trusted).sum())
            logging.info(f"[AE] Round {server_round}: {flagged}/{len(ids)} flagged.")

            rep = self._ema(ids, mad)
            trust = temperature_scaled_softmax(rep, self.temperature)
            final = project_capped_simplex(trust, self.cap_t)
            self.last_flagged, self.last_weights = ~trusted, final

            agg = [
                np.average(np.stack([w[i] for w in weights]), axis=0, weights=final)
                for i in range(len(weights[0]))
            ]

            return ndarrays_to_parameters(agg), {
                "round": server_round,
                "flagged": flagged,
                "min_trust": float(final.min()),
                "max_trust": float(final.max()),
            }

        except Exception as e:
            raise FLIDSException(e, sys)
