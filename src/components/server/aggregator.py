# aggregator.py — the scoring helpers every defence shares, the base class that runs
# the common steps, and RepCos (strategy key "robust").

import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import flwr as fl
import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from src.configs.config import CONFIG
from src.exception.exception import FLIDSException
from src.logging.logger import logging


# ─── Shared helpers ───────────────────────────────────────────────────────────

def extract_final_layer(ndarrays: List[np.ndarray]) -> np.ndarray:
    """The weights of the last (classification) layer as one flat vector."""
    return ndarrays[-2].flatten()


def clip_to_median_norm(all_ndarrays: List[List[np.ndarray]]) -> List[List[np.ndarray]]:
    """
    Shrink every client vector whose L2 norm is above the cohort median down to the median
    (FLAME, USENIX Security 2022). Cosine similarity only looks at direction, so without
    this step an attacker could win by sending a very large update.
    """
    if not all_ndarrays:
        return all_ndarrays

    # Integer arrays are BatchNorm batch counters, not weights: leave them out.
    def is_weight(a):
        return np.issubdtype(a.dtype, np.floating)

    norms = np.array([
        np.linalg.norm(np.concatenate([a.flatten() for a in nd if is_weight(a)]))
        for nd in all_ndarrays
    ])
    median_norm = float(np.median(norms))
    if median_norm < 1e-9:
        return all_ndarrays
    clipped = []
    for nd, norm in zip(all_ndarrays, norms):
        if norm > median_norm:
            scale = median_norm / norm
            clipped.append([(a * scale).astype(a.dtype) if is_weight(a) else a for a in nd])
        else:
            clipped.append(nd)
    return clipped


def clipped_updates(all_weights: List[List[np.ndarray]], global_weights: List[np.ndarray]) -> List[List[np.ndarray]]:
    """
    Each client's update: its weights minus the global model it started the round from,
    clipped to the round's median update norm.

    Defences look at the update, not the whole model. The global model is the same for
    every client and much larger than the update, so whole models all look alike, and the
    small differences mostly show how far a client moved (clients with more data move
    further), not which way.
    """
    updates = [[w - g for w, g in zip(client, global_weights)] for client in all_weights]
    return clip_to_median_norm(updates)


def apply_updates(global_weights: List[np.ndarray], updates: List[List[np.ndarray]], alphas: np.ndarray) -> List[np.ndarray]:
    """The new global model: w_next = w_prev + sum_i alpha_i * update_i."""
    return [
        (g + np.average(np.stack([u[i] for u in updates]), axis=0, weights=alphas)).astype(g.dtype)
        for i, g in enumerate(global_weights)
    ]


def compute_layer_wise_cosine_similarity(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between every pair of clients (one row of `vectors` per client)."""
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    # The small constant avoids dividing by zero when a client sends no change at all;
    # such a client then counts as "not similar" to anyone.
    return (vectors @ vectors.T) / (np.outer(norms, norms) + 1e-12)


def compute_mad_scores(sim_matrix: np.ndarray) -> np.ndarray:
    """
    One robust z-score per client. A client's "consensus" is its median similarity to the
    others; the score says how far that is from the typical client, in MAD units.
    """
    consensus = np.median(sim_matrix, axis=1)
    median_consensus = np.median(consensus)
    mad = np.median(np.abs(consensus - median_consensus))
    return 0.6745 * (consensus - median_consensus) / (mad + 1e-9)


def temperature_scaled_softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    """Turn reputation scores into positive weights that sum to 1."""
    scaled = scores * temperature
    exp_values = np.exp(scaled - np.max(scaled))
    return exp_values / (exp_values.sum() + 1e-9)


def project_capped_simplex(values: np.ndarray, cap_t: float) -> np.ndarray:
    """Closest weights to `values` that sum to 1 with no single weight above cap_t."""

    def excess(gamma: float) -> float:
        return np.clip(values - gamma, 0.0, cap_t).sum() - 1.0

    lower, upper = values.min() - 1.0, values.max()
    for _ in range(64):                      # binary search for the shift gamma
        midpoint = (lower + upper) / 2.0
        if excess(midpoint) > 0:
            lower = midpoint
        else:
            upper = midpoint

    weights = np.clip(values - upper, 0.0, cap_t)
    total = weights.sum()
    if total > 1e-9:
        weights = weights / total
    return weights


def cap_keeping_ratios(values: np.ndarray, cap: float) -> np.ndarray:
    """
    Weights that sum to 1 with none above `cap`. What is cut off the largest weights is shared
    among the other clients in proportion to their own weight, so a client with a tiny weight
    stays tiny. (project_capped_simplex shares it out equally instead, which hands weight back
    to clients with a low reputation.)
    """
    if cap * len(values) <= 1.0:               # too few clients for the cap to hold: equal weights
        return np.full(len(values), 1.0 / len(values))
    weights = values / values.sum()
    for _ in range(len(weights)):
        capped = weights >= cap
        if not (weights > cap + 1e-12).any():
            break
        weights[capped] = cap
        left_over = 1.0 - capped.sum() * cap
        if weights[~capped].sum() < 1e-12:      # the others have no weight to scale up: share equally
            weights[~capped] = left_over / (~capped).sum()
        else:
            weights[~capped] *= left_over / weights[~capped].sum()
    return weights / weights.sum()


def update_ema(
    reputation: Dict[str, float],
    client_ids: List[str],
    scores: np.ndarray,
    momentum: float,
    initial: float,
    floor: float,
) -> np.ndarray:
    """
    Update each client's EMA reputation in place and return the new values.
    Scores below `floor` count as `floor`, so one extreme round cannot
    ruin a client's reputation forever.
    """
    for client_id, score in zip(client_ids, scores):
        previous = reputation.get(client_id, initial)
        reward = max(float(score), floor)
        reputation[client_id] = momentum * previous + (1.0 - momentum) * reward
    return np.array([reputation[c] for c in client_ids], dtype=np.float64)


# ─── Base class for all our defences ──────────────────────────────────────────

class TrustAggregator(fl.server.strategy.Strategy):
    """
    The steps all our defences share, in aggregate_fit():

        take each client's update (weights - global model) -> clip it to the median update norm
        -> score every client -> flag low scores -> EMA reputation -> trust weights (softmax, then a cap)
        -> new global model = old global model + weighted average of the clipped updates

    A defence is a subclass that says how clients are scored (score_clients).
    """

    name = "Defence"

    def __init__(
        self,
        initial_parameters,
        ema_momentum: Optional[float] = None,
        temperature: Optional[float] = None,
        mad_threshold: Optional[float] = None,
        max_byzantine_fraction: Optional[float] = None,
        clients_per_round: Optional[int] = None,
    ):
        super().__init__()
        self.initial_parameters = initial_parameters

        # Each setting comes from config.yaml unless the caller passes a value.
        def setting(value, section, key):
            return CONFIG[section][key] if value is None else value

        self.ema_momentum = float(setting(ema_momentum, "defense", "ema_momentum"))
        self.temperature = float(setting(temperature, "defense", "temperature"))
        self.mad_threshold = float(setting(mad_threshold, "defense", "mad_threshold"))
        self.max_byzantine_fraction = float(setting(max_byzantine_fraction, "defense", "max_byzantine_fraction"))
        self.clients_per_round = int(setting(clients_per_round, "federated", "clients_per_round"))
        self.initial_reputation = float(CONFIG["defense"]["initial_reputation"])

        # No client may get more weight than 1 / (number of clients assumed honest).
        assumed_malicious = int(self.max_byzantine_fraction * self.clients_per_round)
        self.cap_t = 1.0 / max(self.clients_per_round - assumed_malicious, 1)

        self.reputation: Dict[str, float] = {}
        # The global model the clients start the round from; refreshed in configure_fit().
        self.last_global_weights = parameters_to_ndarrays(initial_parameters)

    # ── the two things a defence can change ──

    def score_clients(self, updates: List[List[np.ndarray]]) -> np.ndarray:
        """
        One score per client from its clipped update, on the MAD scale:
        around 0 is normal, below mad_threshold is flagged.
        """
        raise NotImplementedError

    def after_scoring(self, flagged: np.ndarray) -> None:
        """Called once the flags are known (the autoencoder defences train here)."""

    def trust_weights(self, reputation: np.ndarray) -> np.ndarray:
        return cap_keeping_ratios(temperature_scaled_softmax(reputation, self.temperature), self.cap_t)

    # ── the shared pipeline ──

    def aggregate_fit(self, server_round, results, failures):
        try:
            if not results:
                return None, {}

            ids = [str(proxy.cid) for proxy, _ in results]
            updates = clipped_updates(
                [parameters_to_ndarrays(r.parameters) for _, r in results], self.last_global_weights,
            )

            scores = self.score_clients(updates)
            flagged = scores < self.mad_threshold
            self.after_scoring(flagged)

            reputation = update_ema(
                self.reputation, ids, scores,
                self.ema_momentum, self.initial_reputation, self.mad_threshold,
            )
            final = self.trust_weights(reputation)
            if not np.isfinite(final).all() or final.sum() <= 0:
                logging.warning(f"[{self.name}] Invalid trust weights: falling back to a plain average.")
                final = np.ones(len(ids), dtype=np.float64) / len(ids)

            aggregated = apply_updates(self.last_global_weights, updates, final)
            self.last_global_weights = aggregated

            # Kept for the detection log (who was flagged, and the weight each client got).
            self.last_scores, self.last_reputation = scores, reputation
            self.last_flagged, self.last_weights = flagged, final

            logging.info(
                f"[{self.name}] Round {server_round}: {int(flagged.sum())}/{len(ids)} flagged, "
                f"weights min={final.min():.4f} max={final.max():.4f}"
            )
            return ndarrays_to_parameters(aggregated), {
                "round": server_round,
                "flagged": int(flagged.sum()),
                "min_trust": float(final.min()),
                "max_trust": float(final.max()),
            }

        except Exception as e:
            raise FLIDSException(e, sys)

    # ── Flower methods the training pipeline does not use ──

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        # Remember the global model exactly as it is sent out, to compute the updates later.
        self.last_global_weights = parameters_to_ndarrays(parameters)
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


# ─── RepCos ───────────────────────────────────────────────────────────────────

class RobustFLIDSStrategy(TrustAggregator):
    """
    RepCos (strategy key "robust"): cosine similarity + MAD on the final layer.

    The extra arguments and Flower methods below are only used by the Ray runner
    (tests/test_50_client_simulation.py), which lets Flower sample the clients and
    writes one client_detection.csv per run folder.
    """

    name = "RepCos"

    def __init__(
        self,
        initial_parameters,
        evaluate_metrics_aggregation_fn=None,
        ema_momentum: Optional[float] = None,
        temperature: Optional[float] = None,
        mad_threshold: Optional[float] = None,
        max_byzantine_fraction: Optional[float] = None,
        local_epochs: Optional[int] = None,
        lr: Optional[float] = None,
        batch_size: Optional[int] = None,
        clients_per_round: Optional[int] = None,
        telemetry_dir: Optional[str] = None,
    ):
        super().__init__(
            initial_parameters, ema_momentum, temperature, mad_threshold,
            max_byzantine_fraction, clients_per_round,
        )
        self.evaluate_metrics_aggregation_fn = evaluate_metrics_aggregation_fn

        federated = CONFIG["federated"]
        self.local_epochs = int(federated["local_epochs"] if local_epochs is None else local_epochs)
        self.lr = float(federated["learning_rate"] if lr is None else lr)
        self.batch_size = int(federated["batch_size"] if batch_size is None else batch_size)

        self.telemetry_file = None
        if telemetry_dir:
            Path(telemetry_dir).mkdir(parents=True, exist_ok=True)
            self.telemetry_file = Path(telemetry_dir) / "client_detection.csv"
            if not self.telemetry_file.exists():
                with self.telemetry_file.open("w", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerow([
                        "round", "client_id", "is_malicious", "flagged",
                        "mad_score", "ema_reputation", "softmax_weight", "aggregation_weight",
                    ])

    def score_clients(self, updates):
        final_layers = np.stack([extract_final_layer(u) for u in updates])
        return compute_mad_scores(compute_layer_wise_cosine_similarity(final_layers))

    def aggregate_fit(self, server_round, results, failures):
        start = time.perf_counter()
        aggregated, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return aggregated, metrics

        # Compare the flags with the truth each client reports about itself.
        malicious = np.array([bool(float(r.metrics.get("is_poisoned", 0.0))) for _, r in results])
        flagged = self.last_flagged
        metrics.update({
            "clients": len(results),
            "detection_tp": int((malicious & flagged).sum()),
            "detection_fp": int((~malicious & flagged).sum()),
            "detection_fn": int((malicious & ~flagged).sum()),
            "detection_tn": int((~malicious & ~flagged).sum()),
        })

        if self.telemetry_file is not None:
            softmax = temperature_scaled_softmax(self.last_reputation, self.temperature)
            with self.telemetry_file.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                for i, (proxy, _) in enumerate(results):
                    writer.writerow([
                        server_round, str(proxy.cid), int(malicious[i]), int(flagged[i]),
                        float(self.last_scores[i]), float(self.last_reputation[i]),
                        float(softmax[i]), float(self.last_weights[i]),
                    ])

        metrics["aggregation_time_seconds"] = float(time.perf_counter() - start)
        return aggregated, metrics

    # ── used only when Flower itself drives the rounds (Ray runner) ──

    def initialize_parameters(self, client_manager):
        parameters, self.initial_parameters = self.initial_parameters, None   # hand them over once
        return parameters

    def configure_fit(self, server_round, parameters, client_manager):
        super().configure_fit(server_round, parameters, client_manager)     # remembers the global model
        if client_manager is None:          # the training pipeline samples the clients itself
            return []
        config = {
            "server_round": server_round,
            "local_epochs": self.local_epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
        }
        clients = client_manager.sample(
            num_clients=self.clients_per_round, min_num_clients=self.clients_per_round,
        )
        return [(client, fl.common.FitIns(parameters, config)) for client in clients]

    def configure_evaluate(self, server_round, parameters, client_manager):
        clients = client_manager.sample(
            num_clients=self.clients_per_round, min_num_clients=self.clients_per_round,
        )
        instructions = fl.common.EvaluateIns(parameters, {"server_round": server_round})
        return [(client, instructions) for client in clients]

    def aggregate_evaluate(self, server_round, results, failures):
        total_examples = sum(r.num_examples for _, r in results)
        if total_examples <= 0:
            return None, {}

        weighted_loss = sum(r.loss * r.num_examples for _, r in results) / total_examples
        metrics = {"round": server_round}
        if self.evaluate_metrics_aggregation_fn is not None:
            metrics.update(
                self.evaluate_metrics_aggregation_fn([(r.num_examples, r.metrics) for _, r in results])
            )
        return float(weighted_loss), metrics
