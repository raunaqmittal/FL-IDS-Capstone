# perclass_aggregator.py — the defences that score every class row of the final layer,
# ending with DuoTrust (the main contribution, at the bottom of the file).
#
# The final layer has one row of weights per traffic class. A label flipper changes
# only the rows of the classes it relabels, so the change is hidden when the whole
# layer is flattened into one vector (RepCos). Here every class row is scored on its
# own and each client is judged by its worst row (the idea behind LFighter).

import numpy as np

from src.configs.config import CONFIG
from src.components.server.aggregator import (
    TrustAggregator,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
    extract_final_layer,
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
    """RepCos with the cosine + MAD score computed per class row (strategy key "perclass")."""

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


def flip_pair_scores(rows: np.ndarray, global_rows: np.ndarray) -> np.ndarray:
    """
    rows[k, c] is client k's update of class row c; global_rows[c] is the global model's row c.
    A client that relabels class s as class t leaves two marks, both about class s:

      group: its row s is nearly identical to the other flippers' row s (they all push it the
             same way) and points against what most clients do with that row;
      pull:  another of its rows (row t) moves toward the direction of class s, because the
             relabelled samples teach row t to recognise class s.

    A client's score is the largest group x pull product over the classes s. Honest clients
    can show one of the two marks (a class they do not hold, two classes that look alike),
    but rarely both for the same class. Only directions are used, never update sizes.
    The server is not told which classes are flipped. A flipper acting alone forms no group.
    """
    rows = np.asarray(rows, dtype=np.float64)
    clients, classes, _ = rows.shape
    unit = rows / (np.linalg.norm(rows, axis=2, keepdims=True) + 1e-12)

    # group[k, s]: similarity to the second closest client, minus the median similarity to all others
    group = np.zeros((clients, classes))
    for s in range(classes):
        sim = unit[:, s] @ unit[:, s].T
        np.fill_diagonal(sim, np.nan)
        second_closest = np.sort(sim, axis=1)[:, clients - 3]        # NaN (the client itself) is sorted last
        group[:, s] = second_closest - np.nanmedian(sim, axis=1)

    # toward[k, t, s]: does row t of client k move toward class s? (class s's direction is its
    # global row minus the average row.) Taking away the round's median leaves what is unusual.
    directions = global_rows - global_rows.mean(axis=0)
    directions = directions / (np.linalg.norm(directions, axis=1, keepdims=True) + 1e-12)
    toward = np.einsum("ktd,sd->kts", unit, directions)
    toward = toward - np.median(toward, axis=0)
    toward[:, np.arange(classes), np.arange(classes)] = -np.inf      # a row moving toward its own class is normal
    pull = toward.max(axis=1)

    evidence = (np.maximum(group, 0.0) * np.maximum(pull, 0.0)).max(axis=1)
    return compute_mad_scores(-evidence[:, None])


class FlipPairAggregator(TrustAggregator):
    """RepCos with the flip-pair score in place of the flat cosine score (strategy key "flippair")."""

    name = "FlipPair"

    def score_clients(self, updates):
        rows = np.stack([u[-2] for u in updates])          # clients x classes x hidden units
        return flip_pair_scores(rows, self.last_global_weights[-2])


class CombinedAggregator(TrustAggregator):
    """
    The flat cosine score of RepCos and the flip-pair score, each client keeping the lower of
    the two (strategy key "combined"). The cosine score sees attacks that change the whole
    update (sign flip, Min-Max); the flip-pair score sees label flipping.
    """

    name = "Combined"

    def score_clients(self, updates):
        final_layers = np.stack([extract_final_layer(u) for u in updates])
        cosine = compute_mad_scores(compute_layer_wise_cosine_similarity(final_layers))
        rows = np.stack([u[-2] for u in updates])
        return np.minimum(cosine, flip_pair_scores(rows, self.last_global_weights[-2]))


class CombinedFullAggregator(TrustAggregator):
    """
    DuoTrust, the main defence (strategy key "combined_full"): like "combined", with the cosine
    taken over the whole update instead of the final layer. The hidden layers also show label
    flippers, so the two scores agree more often under label flip.
    """

    name = "DuoTrust"

    def score_clients(self, updates):
        whole_updates = np.stack([np.concatenate([a.flatten() for a in u]) for u in updates])
        cosine = compute_mad_scores(compute_layer_wise_cosine_similarity(whole_updates))
        rows = np.stack([u[-2] for u in updates])
        return np.minimum(cosine, flip_pair_scores(rows, self.last_global_weights[-2]))
