# perclass_aggregator.py — the main contribution: score every class row of the final layer.
#
# The final layer has one row of weights per traffic class. A label flipper changes
# only the rows of the classes it relabels, so the change is hidden when the whole
# layer is flattened into one vector (AL-CMT). Here every class row is scored on its
# own and each client is judged by its worst row (the idea behind LFighter).

import sys
import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from src.configs.config import CONFIG
from src.logging.logger import logging
from src.exception.exception import FLIDSException
from src.components.server.aggregator import (
    clip_to_median_norm,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
    temperature_scaled_softmax,
    project_capped_simplex,
)
from src.components.server.ablation_aggregators import _BaseAblation
from src.components.server.ae_scorer import AEScorer


def worst_row_scores(row_scores: np.ndarray) -> np.ndarray:
    """
    row_scores[k, c] is client k's score for class row c (low = unusual).
    Keep each client's worst row, then put the result back on the MAD scale:
    every honest client has some weak row, so only a client whose worst row is
    much worse than the other clients' worst rows ends up below the threshold.
    """
    return compute_mad_scores(row_scores.min(axis=1)[:, None])


class PerClassAggregator(_BaseAblation):
    """AL-CMT with the cosine + MAD score computed per class row (strategy key "perclass")."""

    def row_scores(self, rows: np.ndarray) -> np.ndarray:
        """rows[k, c] is client k's weight row for class c. Returns one score per client and class."""
        return np.column_stack([
            compute_mad_scores(compute_layer_wise_cosine_similarity(rows[:, c]))
            for c in range(rows.shape[1])
        ])

    def after_scoring(self, trusted: np.ndarray) -> None:
        pass

    def aggregate_fit(self, server_round, results, failures):
        try:
            if not results:
                return None, {}

            ids = [str(p.cid) for p, _ in results]
            weights = [parameters_to_ndarrays(r.parameters) for _, r in results]
            weights = clip_to_median_norm(weights)

            rows = np.stack([w[-2] for w in weights])          # clients x classes x hidden units
            scores = worst_row_scores(self.row_scores(rows))
            trusted = scores >= self.mad_threshold
            self.after_scoring(trusted)

            flagged_ids = ",".join(c for c, ok in zip(ids, trusted) if not ok)
            logging.info(f"[PerClass] Round {server_round}: flagged clients [{flagged_ids}]")

            rep = self._ema(ids, scores)
            trust = temperature_scaled_softmax(rep, self.temperature)
            final = project_capped_simplex(trust, self.cap_t)
            self.last_flagged, self.last_weights = ~trusted, final

            agg = [
                np.average(np.stack([w[i] for w in weights]), axis=0, weights=final)
                for i in range(len(weights[0]))
            ]

            return ndarrays_to_parameters(agg), {
                "round": server_round,
                "flagged": int((~trusted).sum()),
                "flagged_ids": flagged_ids,
                "min_trust": float(final.min()),
                "max_trust": float(final.max()),
            }

        except Exception as e:
            raise FLIDSException(e, sys)


class PerClassAEAggregator(PerClassAggregator):
    """
    Same pipeline, but each class row is scored by an autoencoder instead of cosine
    similarity (strategy key "perclass_ae"). One small autoencoder learns what the
    class rows of trusted clients look like; a row it reconstructs badly scores low.
    """

    def __init__(self, initial_parameters):
        super().__init__(initial_parameters)
        self.hidden_factor = CONFIG["defense"]["ae_hidden_factor"]
        self.train_epochs = CONFIG["defense"]["ae_train_epochs"]
        self.scorer = None

    def row_scores(self, rows: np.ndarray) -> np.ndarray:
        clients, classes, width = rows.shape
        # The global model moves every round, so describe each row by how far it is
        # from this round's typical row, in units of the typical distance.
        deviations = rows - np.median(rows, axis=0)
        self.deviations = deviations / (np.median(np.abs(deviations)) + 1e-9)

        if self.scorer is None:
            self.scorer = AEScorer(width, self.hidden_factor, self.train_epochs)
        errors = self.scorer.score(self.deviations.reshape(-1, width)).reshape(clients, classes)
        return np.column_stack([compute_mad_scores(errors[:, [c]]) for c in range(classes)])

    def after_scoring(self, trusted: np.ndarray) -> None:
        # Train only after scoring, and only on the rows of unflagged clients.
        self.scorer.fit(self.deviations[trusted].reshape(-1, self.deviations.shape[2]))
