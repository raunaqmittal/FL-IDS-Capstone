"""Run full_model_cosine under one attack; save per round what the whole-model and flip-pair scores need."""
import sys
import numpy as np
out, attack, ratio, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
from src.configs.config import CONFIG
from src.pipelines.training_pipeline import run_experiment
from src.components.server.aggregator import TrustAggregator, compute_layer_wise_cosine_similarity as cos
from src.components.server.ablation_aggregators import FullModelCosineAggregator
CONFIG["attack"].update(attack_type=attack, attacker_ratio=ratio)
rounds = []
orig_fit, orig_score = TrustAggregator.aggregate_fit, FullModelCosineAggregator.score_clients
def fit(self, server_round, results, failures):
    self._ids = [int(p.cid) for p, _ in results]
    self._mal = [float(r.metrics.get("is_poisoned", 0.0)) for _, r in results]
    self._round = server_round
    return orig_fit(self, server_round, results, failures)
def score(self, updates):
    flat = lambda parts: np.stack([np.concatenate([a.flatten() for a in parts(u)]) for u in updates])
    rounds.append(dict(round=self._round, ids=np.array(self._ids), mal=np.array(self._mal),
                       sim_full=cos(flat(lambda u: u)), sim_hidden=cos(flat(lambda u: u[:-2])),
                       dW=np.stack([u[-2] for u in updates]), gW=self.last_global_weights[-2].copy()))
    return orig_score(self, updates)
TrustAggregator.aggregate_fit = fit
FullModelCosineAggregator.score_clients = score
run_experiment(results_suffix="_tmpdumppair_" + attack + str(int(ratio * 100)), strategy_name="full_model_cosine", seed=seed)
np.savez_compressed(out, **{k: np.stack([r[k] for r in rounds]) for k in rounds[0]})
