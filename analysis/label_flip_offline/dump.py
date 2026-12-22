"""Run robust under an attack and save every round's final-layer updates for offline scoring tests."""
import sys, os
import numpy as np
out, attack, ratio = sys.argv[1], sys.argv[2], float(sys.argv[3])
from src.configs.config import CONFIG
from src.pipelines.training_pipeline import run_experiment
from src.components.server.aggregator import TrustAggregator, RobustFLIDSStrategy
CONFIG["attack"].update(attack_type=attack, attacker_ratio=ratio)
rounds = []
orig_fit = TrustAggregator.aggregate_fit
orig_score = RobustFLIDSStrategy.score_clients
def fit(self, server_round, results, failures):
    self._ids = [int(p.cid) for p, _ in results]
    self._n = [r.num_examples for _, r in results]
    self._mal = [float(r.metrics.get("is_poisoned", 0.0)) for _, r in results]
    self._round = server_round
    return orig_fit(self, server_round, results, failures)
def score(self, updates):
    rounds.append(dict(
        round=self._round, ids=np.array(self._ids), n=np.array(self._n), mal=np.array(self._mal),
        dW=np.stack([u[-2] for u in updates]), db=np.stack([u[-1] for u in updates]),
        gW=self.last_global_weights[-2].copy(), gb=self.last_global_weights[-1].copy(),
        norm=np.array([np.sqrt(sum((a.astype(np.float64) ** 2).sum() for a in u)) for u in updates]),
    ))
    return orig_score(self, updates)
TrustAggregator.aggregate_fit = fit
RobustFLIDSStrategy.score_clients = score
run_experiment(results_suffix="_tmpdump_" + attack, strategy_name="robust", seed=int(sys.argv[4]) if len(sys.argv) > 4 else 42)
np.savez_compressed(out, **{k: np.stack([r[k] for r in rounds]) for k in rounds[0]})
