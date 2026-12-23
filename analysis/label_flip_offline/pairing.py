"""Would the whole-model cosine be a better partner for the flip-pair score than the final-layer cosine (robust)?"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, ".")
from analyse import auc
from src.components.server.aggregator import (compute_layer_wise_cosine_similarity as cos, compute_mad_scores as mad,
                                              update_ema, temperature_scaled_softmax, cap_keeping_ratios)
from src.components.server.perclass_aggregator import flip_pair_scores
S = sys.argv[1]

z_rob = lambda r: mad(cos(r["dW"].reshape(len(r["dW"]), -1)))
z_full = lambda r: mad(r["sim_full"])
z_hid = lambda r: mad(r["sim_hidden"])
z_fp = lambda r: flip_pair_scores(r["dW"], r["gW"])
SCORES = {"robust (final layer)": z_rob, "whole model": z_full, "hidden layers only": z_hid, "flippair": z_fp,
          "min(robust, flippair) = combined": lambda r: np.minimum(z_rob(r), z_fp(r)),
          "min(whole model, flippair)": lambda r: np.minimum(z_full(r), z_fp(r)),
          "min(hidden layers, flippair)": lambda r: np.minimum(z_hid(r), z_fp(r))}

def run(R, fn):
    rep, share, aucs, fa, fh, na, nh = {}, [], [], 0, 0, 0, 0
    for r in R:
        z = fn(r); m = r["mal"] == 1
        w = cap_keeping_ratios(temperature_scaled_softmax(update_ema(rep, [str(i) for i in r["ids"]], z, 0.9, 0.0, -3.0), 2.0), 1 / 14)
        if r["round"] >= 11:
            if m.any(): share.append(w[m].sum()); aucs.append(auc(z, r["mal"]))
            fa += (z[m] < -3).sum(); na += m.sum(); fh += (z[~m] < -3).sum(); nh += (~m).sum()
    return (np.mean(share) if share else np.nan, np.nanmean(aucs) if aucs else np.nan, fa / max(na, 1), fh / nh)

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    print(f"\n=== {d} ===  (attackers are 0.31 of the clients; weight share simulated with the real EMA, softmax and cap)")
    print(f"{'score':34s} | " + " | ".join(f"{a:>26s}" for a in ["label flip", "sign flip", "min-max"]) + " | clean")
    print(f"{'':34s} | " + " | ".join(["share   AUC  att-fl hon-fl"] * 3) + " | hon-fl")
    data = {a: np.load(f"{S}/{d}_{a}_pair.npz") for a in ("flip", "sign_flip", "min_max", "clean")}
    R = {a: [{k: z[k][i] for k in z.files} for i in range(50)] for a, z in data.items()}
    for name, fn in SCORES.items():
        cells = []
        for a in ("flip", "sign_flip", "min_max"):
            s = run(R[a], fn); cells.append(f"{s[0]:.3f} {s[1]:.3f} {s[2]:6.1%} {s[3]:5.1%}")
        print(f"{name:34s} | " + " | ".join(cells) + f" | {run(R['clean'], fn)[3]:5.1%}")
