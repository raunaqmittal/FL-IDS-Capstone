# Ablations of RepCos: each one changes exactly one step, to show that step matters.

import numpy as np

from src.components.server.aggregator import (
    RobustFLIDSStrategy,
    TrustAggregator,
    compute_layer_wise_cosine_similarity,
    compute_mad_scores,
    temperature_scaled_softmax,
)


class FullModelCosineAggregator(TrustAggregator):
    """
    Ablation 1 (key "full_model_cosine"): cosine similarity on the whole flattened model
    update instead of the final layer only.
    """

    name = "FullModelCosine"

    def score_clients(self, updates):
        models = np.stack([np.concatenate([a.flatten() for a in u]) for u in updates])
        return compute_mad_scores(compute_layer_wise_cosine_similarity(models))


class FinalLayerNoSimplexAggregator(RobustFLIDSStrategy):
    """
    Ablation 2 (key "final_no_simplex"): RepCos without the capped simplex, so nothing
    limits the weight a single client can get.
    """

    name = "FinalLayerNoSimplex"

    def trust_weights(self, reputation):
        return temperature_scaled_softmax(reputation, self.temperature)
