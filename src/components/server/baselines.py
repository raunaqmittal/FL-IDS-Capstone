import numpy as np
import flwr as fl
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from typing import List, Tuple

from src.configs.config import CONFIG


class FedAvgBaseline(fl.server.strategy.Strategy):
    def __init__(self, initial_parameters: Parameters, uniform: bool = False):
        super().__init__()
        self.initial_parameters = initial_parameters
        # uniform=True gives every client the same weight, like our defences do.
        # It is the fair no-defence comparison for them.
        self.uniform = uniform

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_fit(self, server_round, results: List[Tuple], failures):
        if not results:
            return None, {}

        all_params = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        num_examples = [1 if self.uniform else fit_res.num_examples for _, fit_res in results]
        total = sum(num_examples)

        aggregated = [
            sum(p[i] * n for p, n in zip(all_params, num_examples)) / total
            for i in range(len(all_params[0]))
        ]
        return ndarrays_to_parameters(aggregated), {}

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


class FedTrimmedMeanBaseline(fl.server.strategy.Strategy):
    def __init__(self, initial_parameters: Parameters, beta: float = 0.2):
        super().__init__()
        self.initial_parameters = initial_parameters
        self.beta = beta

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_fit(self, server_round, results: List[Tuple], failures):
        if not results:
            return None, {}

        all_params = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        K = len(all_params)
        trim = max(1, int(self.beta * K))

        aggregated = []
        for i in range(len(all_params[0])):
            stacked = np.stack([p[i].flatten() for p in all_params], axis=0)
            stacked = np.sort(stacked, axis=0)
            trimmed = stacked[trim: K - trim]
            mean = trimmed.mean(axis=0)
            aggregated.append(mean.reshape(all_params[0][i].shape))

        return ndarrays_to_parameters(aggregated), {}

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


class KrumBaseline(fl.server.strategy.Strategy):
    def __init__(self, initial_parameters: Parameters, num_byzantine: int, multi_k: int = 1):
        super().__init__()
        self.initial_parameters = initial_parameters
        self.num_byzantine = num_byzantine
        self.multi_k = multi_k

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_fit(self, server_round, results: List[Tuple], failures):
        if not results:
            return None, {}

        all_params = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        K = len(all_params)
        n_select = K - self.num_byzantine - 2

        flat = [np.concatenate([p.flatten() for p in params]) for params in all_params]

        scores = np.zeros(K)
        for i in range(K):
            dists = sorted(np.sum((flat[i] - flat[j]) ** 2) for j in range(K) if j != i)
            scores[i] = sum(dists[:n_select])

        top_k = np.argsort(scores)[: self.multi_k]
        selected = [all_params[i] for i in top_k]

        aggregated = [
            np.mean([p[i] for p in selected], axis=0)
            for i in range(len(selected[0]))
        ]
        return ndarrays_to_parameters(aggregated), {}

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


def get_baseline_strategy(name: str, initial_parameters=None) -> fl.server.strategy.Strategy:
    if initial_parameters is None:
        from src.components.server.server import get_initial_parameters
        initial_parameters = get_initial_parameters()
    fed_cfg = CONFIG["federated"]
    defense_cfg = CONFIG["defense"]

    if name == "fedavg":
        return FedAvgBaseline(initial_parameters)
    elif name == "fedavg_uniform":
        return FedAvgBaseline(initial_parameters, uniform=True)
    elif name == "trimmed_mean":
        # Trim as many clients per side as the defences assume can be malicious.
        return FedTrimmedMeanBaseline(initial_parameters, beta=defense_cfg["max_byzantine_fraction"])
    elif name == "krum":
        num_byzantine = int(defense_cfg["max_byzantine_fraction"] * fed_cfg["clients_per_round"])
        return KrumBaseline(initial_parameters, num_byzantine=num_byzantine, multi_k=1)
    elif name == "geomed":
        return GeoMedianBaseline(initial_parameters)
    elif name == "hra":
        from src.components.server.hra_aggregator import HRABaseline
        return HRABaseline(initial_parameters)
    elif name == "lfighter":
        return LFighterBaseline(initial_parameters)
    elif name == "layerwise_cosine_krum":
        num_byzantine = int(defense_cfg["max_byzantine_fraction"] * fed_cfg["clients_per_round"])
        return LayerwiseCosineKrumBaseline(initial_parameters, num_byzantine=num_byzantine)
    else:
        raise ValueError(f"Unknown baseline: {name}")


def _geometric_median(points: np.ndarray, max_iter: int = 100, tol: float = 1e-5) -> np.ndarray:
    if len(points) == 0:
        raise ValueError("_geometric_median requires at least 1 point")
    if len(points) == 1:
        return points[0].copy()
    median = points.mean(axis=0)
    for _ in range(max_iter):
        dists = np.linalg.norm(points - median, axis=1, keepdims=True)
        dists = np.maximum(dists, 1e-9)
        weights = 1.0 / dists
        new_median = (points * weights).sum(axis=0) / weights.sum()
        if np.linalg.norm(new_median - median) < tol:
            break
        median = new_median
    return median


class GeoMedianBaseline(fl.server.strategy.Strategy):
    """
    Geometric Median aggregation (Weiszfeld algorithm).

    Foundation of HRA (2026) and KBS (2025). All client updates are scored
    by their distance to the geometric median; the median itself serves as
    the aggregated model. This is the strongest classical robust aggregator —
    a necessary baseline to show MSFT improvement over.
    """

    def __init__(self, initial_parameters: Parameters):
        super().__init__()
        self.initial_parameters = initial_parameters

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        all_params = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        flat = np.stack([np.concatenate([p.flatten() for p in params]) for params in all_params])
        gm_flat = _geometric_median(flat)

        shapes = [p.shape for p in all_params[0]]
        agg = []
        idx = 0
        for shape in shapes:
            size = int(np.prod(shape))
            agg.append(gm_flat[idx: idx + size].reshape(shape))
            idx += size

        return ndarrays_to_parameters(agg), {}

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None


def cosine_krum_scores(vectors: np.ndarray, n_select: int) -> np.ndarray:
    """Krum score per client with cosine distance: the sum of its n_select smallest distances to others."""
    from src.components.server.aggregator import compute_layer_wise_cosine_similarity
    distances = np.sort(1.0 - compute_layer_wise_cosine_similarity(vectors), axis=1)
    return distances[:, 1: n_select + 1].sum(axis=1)       # column 0 is the client's distance to itself


class LayerwiseCosineKrumBaseline(fl.server.strategy.Strategy):
    """
    Layerwise Cosine Krum (KBS 2025).

    Garcia-Marquez et al., arXiv 2503.21244. For each layer (each parameter array) on its own:
    Krum with cosine distance picks one client's update, which is then clipped to the median
    norm of that layer's updates. Checked against the authors' code
    (github.com/ari-dasci/S-layerwise_cosine_aggregation, aggregators.py).
    """

    def __init__(self, initial_parameters: Parameters, num_byzantine: int):
        super().__init__()
        self.initial_parameters = initial_parameters
        self.num_byzantine = num_byzantine
        # The global model the clients start the round from; refreshed in configure_fit().
        self.last_global_weights = parameters_to_ndarrays(initial_parameters)

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        self.last_global_weights = parameters_to_ndarrays(parameters)
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        all_params = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        n_select = max(1, len(all_params) - self.num_byzantine - 2)
        agg = []

        for layer_idx, global_layer in enumerate(self.last_global_weights):
            # Cosine distance between the clients' UPDATES of this layer (weights - global model),
            # the same thing our defences compare. Whole layers would all look alike.
            updates = np.stack([(p[layer_idx] - global_layer).flatten() for p in all_params])
            best = int(np.argmin(cosine_krum_scores(updates, n_select)))
            # Cosine distance ignores size, so the chosen update can be a very large one. Like the
            # authors' code (clip_by_norm), shrink it to the median norm of this layer's updates.
            norms = np.linalg.norm(updates, axis=1)
            scale = min(1.0, np.median(norms) / (norms[best] + 1e-12))
            chosen = (all_params[best][layer_idx] - global_layer) * scale
            agg.append((global_layer + chosen).astype(global_layer.dtype))

        self.last_global_weights = agg
        return ndarrays_to_parameters(agg), {}

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}


    def evaluate(self, server_round, parameters):
        return None


def cluster_dissimilarity(cluster: np.ndarray, num_clients: int) -> float:
    """LFighter's cluster score: how unlike each other its members are, times the cluster's share of clients."""
    from src.components.server.aggregator import compute_layer_wise_cosine_similarity
    similarity = compute_layer_wise_cosine_similarity(cluster) - np.eye(len(cluster))
    return len(cluster) / num_clients * (1 - similarity.min(axis=1).mean())


class LFighterBaseline(fl.server.strategy.Strategy):
    """
    LFighter (Jebreel et al., Neural Networks 2024), a defence built for label flipping.
    Follows the authors' code (github.com/NajeebJebreel/LFighter, src/aggregation.py):
    1. take each client's update of the final layer;
    2. pick the two class rows that changed most, summed over clients (the likely flipped pair);
    3. split the clients into two groups with k-means on those two rows;
    4. keep the group whose members differ more from each other (attackers send near-identical
       updates) and average its models with equal weights. The other group is dropped.
    """

    def __init__(self, initial_parameters: Parameters):
        super().__init__()
        self.initial_parameters = initial_parameters
        # The global model the clients start the round from; refreshed in configure_fit().
        self.last_global_weights = parameters_to_ndarrays(initial_parameters)

    def initialize_parameters(self, client_manager):
        return self.initial_parameters

    def configure_fit(self, server_round, parameters, client_manager):
        self.last_global_weights = parameters_to_ndarrays(parameters)
        return []

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        from sklearn.cluster import KMeans

        all_params = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        rows = np.stack([p[-2] - self.last_global_weights[-2] for p in all_params])     # clients x classes x 64
        bias = np.stack([p[-1] - self.last_global_weights[-1] for p in all_params])     # clients x classes
        change = np.linalg.norm(rows, axis=-1).sum(axis=0) + np.abs(bias).sum(axis=0)   # one value per class
        pair = np.argsort(change)[-2:]
        data = rows[:, pair].reshape(len(all_params), -1)

        labels = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data).labels_
        scores = [cluster_dissimilarity(data[labels == c], len(data)) for c in (0, 1)]
        good = 1 if scores[0] < scores[1] else 0
        kept = [p for p, label in zip(all_params, labels) if label == good]

        aggregated = [np.mean([p[i] for p in kept], axis=0) for i in range(len(kept[0]))]
        return ndarrays_to_parameters(aggregated), {}

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None
