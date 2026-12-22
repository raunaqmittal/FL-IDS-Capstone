# perclass_aggregator.py — the main contribution: score every class row of the final layer.
#
# The final layer has one row of weights per traffic class. A label flipper changes
# only the rows of the classes it relabels, so the change is hidden when the whole
# layer is flattened into one vector (AL-CMT). Here every class row is scored on its
# own and each client is judged by its worst row (the idea behind LFighter).

import numpy as np

from src.configs.config import CONFIG
from src.components.server.aggregator import (
    TrustAggregator,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
)
from src.components.server.ae_scorer import AEScorer, deviation_from_typical


def worst_row_scores(row_scores: np.ndarray) -> np.ndarray:
    """
    row_scores[k, c] is client k's score for class row c (low = unusual).
    Keep each client's worst row, then put the result back on the MAD scale:
    every honest client has some weak row, so only a client whose worst row is
    much worse than the other clients' worst rows ends up below the threshold.
    """
    return compute_mad_scores(row_scores.min(axis=1)[:, None])


class PerClassAggregator(TrustAggregator):
    """AL-CMT with the cosine + MAD score computed per class row (strategy key "perclass")."""

    name = "PerClass"

    def row_scores(self, rows: np.ndarray) -> np.ndarray:
        """rows[k, c] is client k's weight row for class c. Returns one score per client and class."""
        return np.column_stack([
            compute_mad_scores(compute_layer_wise_cosine_similarity(rows[:, c]))
            for c in range(rows.shape[1])
        ])

    def score_clients(self, updates):
        rows = np.stack([u[-2] for u in updates])          # clients x classes x hidden units
        return worst_row_scores(self.row_scores(rows))


class PerClassAEAggregator(PerClassAggregator):
    """
    Same pipeline, but each class row is scored by an autoencoder instead of cosine
    similarity (strategy key "perclass_ae"). One small autoencoder learns what the
    class rows of trusted clients look like; a row it reconstructs badly scores low.
    """

    name = "PerClassAE"

    def __init__(self, initial_parameters):
        super().__init__(initial_parameters)
        self.hidden_factor = CONFIG["defense"]["ae_hidden_factor"]
        self.train_epochs = CONFIG["defense"]["ae_train_epochs"]
        self.scorer = None

    def row_scores(self, rows: np.ndarray) -> np.ndarray:
        clients, classes, width = rows.shape
        self.deviations = deviation_from_typical(rows)
        if self.scorer is None:
            self.scorer = AEScorer(width, self.hidden_factor, self.train_epochs)
        errors = self.scorer.score(self.deviations.reshape(-1, width)).reshape(clients, classes)
        return np.column_stack([compute_mad_scores(errors[:, [c]]) for c in range(classes)])

    def after_scoring(self, flagged):
        # Train only after scoring, and only on the rows of unflagged clients.
        self.scorer.fit(self.deviations[~flagged].reshape(-1, self.deviations.shape[2]))
