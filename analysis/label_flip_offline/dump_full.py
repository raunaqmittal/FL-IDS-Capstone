"""Run full_model_cosine under label flip and save every round's clipped update of every layer."""
import sys
import numpy as np
out, seed = sys.argv[1], int(sys.argv[2])
from src.configs.config import CONFIG
from src.pipelines.training_pipeline import run_experiment
from src.components.server.aggregator import TrustAggregator
from src.components.server.ablation_aggregators import FullModelCosineAggregator
CONFIG["attack"].update(attack_type="label_flip", attacker_ratio=0.3)
rounds = []
orig_fit, orig_score = TrustAggregator.aggregate_fit, FullModelCosineAggregator.score_clients
def fit(self, server_round, results, failures):
    self._ids = [int(p.cid) for p, _ in results]
    self._mal = [float(r.metrics.get("is_poisoned", 0.0)) for _, r in results]
    self._round = server_round
    return orig_fit(self, server_round, results, failures)
def score(self, updates):
    r = dict(round=self._round, ids=np.array(self._ids), mal=np.array(self._mal))
    for k in range(len(updates[0])):
        r[f"L{k}"] = np.stack([u[k].reshape(-1) for u in updates]).astype(np.float32)
    rounds.append(r)
    return orig_score(self, updates)
TrustAggregator.aggregate_fit = fit
FullModelCosineAggregator.score_clients = score
run_experiment(results_suffix="_tmpdumpfull", strategy_name="full_model_cosine", seed=seed)
np.savez_compressed(out, **{k: np.stack([r[k] for r in rounds]) for k in rounds[0]})
