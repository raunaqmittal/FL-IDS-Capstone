import numpy as np

from src.configs.config import CONFIG
from src.components.server.aggregator import (
    TrustAggregator,
    extract_final_layer,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
)


def _spectral_filter(vectors: np.ndarray, keep_ratio: float = 0.9) -> np.ndarray:
    """Rebuild the matrix from its largest singular values only (the smallest ones are dropped)."""
    U, S, Vt = np.linalg.svd(vectors, full_matrices=False)
    k = max(1, int(keep_ratio * len(S)))
    S_filtered = S.copy()
    S_filtered[k:] = 0.0
    return (U * S_filtered) @ Vt


class SSFGAggregator(TrustAggregator):
    """
    Variant C (strategy key "ssfg"): AL-CMT, but the stacked final layers of all
    clients go through an SVD filter before the cosine similarity is computed.
    """

    name = "SSFG"

    def __init__(self, initial_parameters):
        super().__init__(initial_parameters)
        self.svd_keep_ratio = CONFIG["defense"]["svd_keep_ratio"]

    def score_clients(self, updates):
        final_layers = np.stack([extract_final_layer(u) for u in updates])
        filtered = _spectral_filter(final_layers, self.svd_keep_ratio)
        return compute_mad_scores(compute_layer_wise_cosine_similarity(filtered))
