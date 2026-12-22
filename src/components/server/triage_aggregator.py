import numpy as np

from src.configs.config import CONFIG
from src.logging.logger import logging
from src.components.server.aggregator import (
    TrustAggregator,
    extract_final_layer,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
)


def triage_scores(layers: np.ndarray, mad: np.ndarray, soft_threshold: float, penalty: float):
    """
    Stage 2 of MSFT. Clients with a Stage-1 score below soft_threshold are "suspicious".
    Each one keeps its Stage-1 score and loses up to `penalty` more, depending on how
    strongly it lines up with the main direction of the suspicious group (top singular
    vector). A suspicious client can only lose score, never gain.

    Returns (scores, indices of suspicious clients).
    """
    scores = mad.copy()
    suspicious = np.where(mad < soft_threshold)[0]
    if len(suspicious) >= 2:
        U, _, _ = np.linalg.svd(layers[suspicious], full_matrices=False)
        projection = np.abs(U[:, 0])
        scores[suspicious] = mad[suspicious] - penalty * projection / (projection.max() + 1e-9)
    return scores, suspicious


class TriageAggregator(TrustAggregator):
    """
    MSFT, Multi-Stage Final-Layer Triage (strategy key "triage").

    Stage 1: the AL-CMT score (cosine + MAD on the final layer) for all clients.
    Stage 2: an extra SVD penalty for the suspicious clients only (score < soft threshold).
    """

    name = "MSFT"

    def __init__(self, initial_parameters):
        super().__init__(initial_parameters)
        self.soft_threshold = CONFIG["defense"]["triage_soft_threshold"]
        self.svd_penalty = CONFIG["defense"]["triage_svd_penalty"]

    def score_clients(self, updates):
        layers = np.stack([extract_final_layer(u) for u in updates])
        mad = compute_mad_scores(compute_layer_wise_cosine_similarity(layers))
        scores, suspicious = triage_scores(layers, mad, self.soft_threshold, self.svd_penalty)
        if len(suspicious) >= 2:
            logging.info(f"[MSFT] {len(suspicious)} clients sent to the SVD stage.")
        return scores
